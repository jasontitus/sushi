// Local JSONL evaluation session. No answer text or weights cross a socket.
// One immutable model, bounded prompt bank, one adapter per request.
const std = @import("std");
const model = @import("dsv41_model.zig");
const lora = @import("dsv41_lora.zig");
const borrow = @import("dsv41_borrow.zig");
const mlx = @import("../mlx.zig");
const gen = @import("../spec_types.zig");
const snap = @import("dsv41_snapshot.zig");
const store = @import("dsv41_store.zig");
const weights = @import("dsv41_weights.zig");
const Transformer = @import("../trunk.zig").Trunk;
const Clock = @import("../expert_stream/metrics.zig").Clock;
const Mode = enum { record, verify, fresh };
const Request = struct {
    mode: Mode,
    slot: usize = 0,
    prompt: []const u32,
    limit: usize,
    adapter: ?[]const u8 = null,
    sha256: ?[]const u8 = null,
};

const interval = 32;
const Checkpoint = [80]store.Slot;
const Cache = struct {
    points: std.ArrayList(Checkpoint) = .empty,
    prompt: []u32 = &.{},
    frames: std.ArrayList(model.Boundary) = .empty,
    tokens: std.ArrayList(u32) = .empty,
    comp: ?store.Rows = null,

    fn clear(c: *Cache, g: std.mem.Allocator) void {
        for (c.points.items) |*slots| for (slots) |*sl| snap.freeSlot(sl);
        c.points.deinit(g);
        g.free(c.prompt);
        for (c.frames.items) |f| f.deinit();
        c.frames.deinit(g);
        c.tokens.deinit(g);
        if (c.comp) |*r| r.deinit();
        c.* = .{};
    }
};

fn step(t: *Transformer, ids: []const u32, mode: Mode, c: *Cache, i: usize) !u32 {
    const m = t.arch_state.dsv41.model.?;
    const e = t.expert_stream.?;
    const st = try model.ensureState(m);
    try borrow.beforeForward(e, &t.config, &m.cfg, ids.len, st.n + ids.len, 0, .{});
    e.beginForward();
    const logits = switch (mode) {
        .fresh => try model.extend(m, ids, .last),
        .record => blk: {
            try c.frames.ensureUnusedCapacity(m.gpa, 1);
            var f: model.Boundary = undefined;
            const out = try model.recordBoundary(m, ids, &f);
            c.frames.appendAssumeCapacity(f);
            break :blk out;
        },
        .verify => try model.replayBoundary(m, ids, c.frames.items[i]),
    };
    defer _ = mlx.mlx_array_free(logits);
    e.finishForward(ids.len);
    var view = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(view);
    try mlx.check(mlx.mlx_reshape(&view, logits, &[_]c_int{ 1, 1, @intCast(m.cfg.vocab) }, 3, m.s));
    var picked = try gen.verifyArgmax(view, t.suppress_mask, m.s);
    defer picked.deinit();
    try mlx.check(mlx.mlx_array_eval(picked.lazy()));
    return @intCast((try picked.result(1, m.cfg.vocab))[0]);
}

fn request(t: *Transformer, c: *Cache, r: Request) !void {
    var clock = Clock.init();
    const m = t.arch_state.dsv41.model.?;
    const g = m.gpa;
    if (r.prompt.len < 2 or r.prompt.len > 2048 or r.limit == 0 or r.limit > 1536 or r.prompt.len + r.limit > 3072 or model.imageRows(m, r.prompt) != 0) return error.InvalidReplayRequest;
    for (r.prompt) |id| if (id >= m.cfg.vocab) return error.InvalidToken;
    if (r.mode == .record) {
        c.clear(g);
        c.prompt = try g.dupe(u32, r.prompt);
    }
    if (r.mode == .verify and (c.comp == null or !std.mem.eql(u32, c.prompt, r.prompt))) return error.ReplayPromptMismatch;

    var bound: [1]weights.LayerLora = undefined;
    const original = m.layers[39].lora;
    const mark = m.owned.items.len;
    defer {
        model.resetState(m);
        m.layers[39].lora = original;
        while (m.owned.items.len > mark) _ = mlx.mlx_array_free(m.owned.pop().?);
    }
    if (r.adapter) |dir| {
        var ad = try lora.load(g, std.Io.Threaded.global_single_threaded.io(), dir, .of(&m.cfg));
        defer ad.deinit();
        if (ad.layers.len != 1 or ad.layers[0].index != 39) return error.UnsupportedReplayLayer;
        const sha = std.fmt.bytesToHex(ad.sha256, .lower);
        if (!std.mem.eql(u8, &sha, r.sha256 orelse return error.MissingDigest)) return error.LoraChanged;
        try model.attachReplayAdapter(m, &ad, &bound);
    } else if (r.sha256 != null) return error.MissingAdapter;

    model.resetState(m);
    if (r.mode == .verify) {
        const st = try model.ensureState(m);
        st.layers[20].comp = model.copyFrozenRows(c.comp.?);
    }
    var output: [1536]u32 = undefined;
    var n: usize = 0;
    var accepted: usize = 0;
    var fallback = false;
    var window = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(window);
    var rebuilt: usize = 0;
    var stopped = false;
    while (n < r.limit) {
        const ids: []const u32 = if (n == 0) r.prompt else output[n - 1 .. n];
        if (r.mode == .verify and !fallback and (n >= c.tokens.items.len or accepted < n)) {
            // The first mismatching prediction is already valid. Its input and
            // every earlier input are identical. Restore only the frozen state
            // and splice in the *current adapter's* window at that same point.
            fallback = true;
            const index = (n - 1) / interval;
            const pos = r.prompt.len + index * interval;
            var slots = c.points.items[index];
            slots[78][0] = window;
            var history: [3072]u32 = undefined;
            @memcpy(history[0..r.prompt.len], r.prompt);
            @memcpy(history[r.prompt.len..pos], output[0 .. pos - r.prompt.len]);
            // Detach the shared frozen KV before restore can reuse its storage.
            model.resetState(m);
            try snap.restoreState(m, &slots, pos, history[0..pos]);
            for (index * interval + 1..n) |k| {
                const got = try step(t, output[k - 1 .. k], .fresh, c, k);
                if (got != output[k]) return error.ReplayDiverged;
                rebuilt += 1;
            }
        }
        const token = try step(t, ids, if (fallback) .fresh else r.mode, c, n);
        if (r.mode == .record) try c.tokens.append(g, token);
        if (r.mode == .verify and !fallback and token == c.tokens.items[n]) accepted += 1;
        if (n % interval == 0 and !fallback) {
            if (r.mode == .record) {
                var slots: Checkpoint = @splat(store.nil_slot);
                try c.points.ensureUnusedCapacity(g, 1);
                try snap.captureState(m, &slots);
                // Never keep an adapter-dependent KV checkpoint for later use.
                snap.freeSlot(&slots[78]);
                c.points.appendAssumeCapacity(slots);
            } else if (r.mode == .verify) {
                const copied = try store.copyOf((try model.ensureState(m)).layers[39].win.buf.array, m.s) orelse return error.MissingWindow;
                defer _ = mlx.mlx_array_free(copied);
                try mlx.check(mlx.mlx_array_set(&window, copied));
            }
        }
        output[n] = token;
        n += 1;
        if (std.mem.indexOfScalar(u32, t.config.eosTokenSlice(), token) != null) {
            stopped = true;
            break;
        }
    }
    if (r.mode == .record) c.comp = model.copyFrozenRows((try model.ensureState(m)).layers[20].comp.?);
    const msg = try std.json.Stringify.valueAlloc(g, .{ .mode = r.mode, .ids = output[0..n], .stop = stopped, .accepted = accepted, .fallback = fallback, .rebuilt = rebuilt, .ns = clock.lap() }, .{});
    defer g.free(msg);
    try send(msg);
    try send("\n");
}

fn send(bytes: []const u8) !void {
    var offset: usize = 0;
    while (offset < bytes.len) {
        const n = std.c.write(1, bytes.ptr + offset, bytes.len - offset);
        if (n <= 0) return error.WriteFailed;
        offset += @intCast(n);
    }
}

/// The opt-in diagnostic owns the load thread and never returns to HTTP service.
pub fn prepare(_: *const @import("../model.zig").ModelConfig, t: *Transformer) void {
    if (!@import("../io_util.zig").diagEnvOn("SUSHI_DSV41_REPLAY_STDIN")) return;
    run(t) catch |err| {
        @import("../log.zig").err("Replay failed {s}\n", .{@errorName(err)});
        std.process.exit(1);
    };
    std.process.exit(0);
}

fn run(t: *Transformer) !void {
    const m = t.arch_state.dsv41.model orelse return error.RequiresDeepSeek;
    if (@import("../expert_plan.zig").pick_tolerance != 0 or m.kv_offload != null or m.loop != null or t.expert_stream == null or snap.slotCount(m) != 80 or m.dspark != null or m.cfg.layers != 40 or m.ced_split != 20 or m.cfg.latest(39, modelConfig.isKvSource) != 20 or m.layers[39].idx != null or m.layers[39].comp != null or m.cfg.engram.layerAt(39) != null) return error.UnsupportedReplayModel;
    const own = model.lendOwn(m);
    defer own.end();
    const was = if (m.onEngine()) model.ownBegin(m) else m.s;
    defer if (m.onEngine()) model.ownEnd(m, was);
    m.route_spec = false;
    var bank: [8]Cache = @splat(.{});
    defer for (&bank) |*cache| cache.clear(m.gpa);
    try send("{\"ready\":true}\n");
    var buf: [32768]u8 = undefined;
    var used: usize = 0;
    while (true) {
        const n = std.c.read(0, buf[used..].ptr, buf.len - used);
        if (n < 0) return error.ReadFailed;
        if (n == 0) return if (used == 0) {} else error.Unterminated;
        used += @intCast(n);
        while (std.mem.indexOfScalar(u8, buf[0..used], '\n')) |end| {
            const parsed = try std.json.parseFromSlice(Request, m.gpa, buf[0..end], .{});
            defer parsed.deinit();
            const r = parsed.value;
            if (r.slot >= bank.len) return error.InvalidReplaySlot;
            if (r.mode == .record) {
                if (r.limit > 1536) return error.InvalidReplayRequest;
                var total = r.limit;
                for (&bank, 0..) |*cache, i| {
                    if (i != r.slot) total += cache.tokens.items.len;
                }
                if (total > 3072) return error.ReplayBankFull;
            }
            try request(t, &bank[r.slot], r);
            std.mem.copyForwards(u8, buf[0 .. used - end - 1], buf[end + 1 .. used]);
            used -= end + 1;
        }
        if (used == buf.len) return error.RequestTooLong;
    }
}
const modelConfig = @import("dsv41_config.zig").Config;
