#!/usr/bin/env python3
# sushi-test: tier=tool
"""Opt-in DeepSeek 1017 replay integration test against a local, trusted adapter."""

import argparse
import hashlib
import json
import os
import socket
import subprocess
from pathlib import Path


# Chat-template prompt for a Python function returning the cubes of odd integers below n.
PROMPT = [
    0, 128803, 21750, 260, 3107, 15255, 2019, 396, 10340, 270, 57886, 294, 12601,
    3737, 29851, 4167, 313, 16, 24800, 1353, 4181, 16, 128804, 128822,
]


def smoke(binary, pack, adapter, memory, length, legacy):
    with (adapter / "adapter.safetensors").open("rb") as f:
        identity = hashlib.file_digest(f, "sha256").hexdigest()
    tuned = {"adapter": str(adapter.resolve()), "sha256": identity}
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    cmd = [
        str(binary.resolve()), "--serve", "--no-vision", "--prefix-cache-disk", "off",
        "--no-update-check", "--model", str(pack.resolve()), "--host", "127.0.0.1",
        "--port", str(port), "--ctx-size", "3072", "--max-concurrent", "1", "--no-mtp",
        "--no-loop", "--memory-budget-gb", str(memory),
    ]
    if legacy:
        cmd.append("--ds41-mlx-engine")
    queries = [
        ("record", length, {}, 0),
        ("verify", length, {}, 0),
        ("fresh", length + 4, tuned, 0),
        ("verify", length + 4, tuned, 0),
        ("record", length + 4, tuned, 1),
        ("verify", length + 4, tuned, 1),
        ("verify", length + 4, tuned, 0),
        ("fresh", length, {}, 0),
    ]
    wire = "".join(
        json.dumps(dict(mode=mode, limit=limit, prompt=PROMPT, slot=slot, **weights)) + "\n"
        for mode, limit, weights, slot in queries
    )
    proc = subprocess.run(
        cmd, input=wire, capture_output=True, text=True, timeout=1200,
        env=dict(os.environ, SUSHI_DSV41_REPLAY_STDIN="1"),
    )
    if proc.returncode:
        raise RuntimeError(f"Replay exited {proc.returncode}\n{proc.stderr[-2500:]}")
    welcome, *rows = map(json.loads, proc.stdout.splitlines())
    assert welcome == {"ready": True}
    assert len(rows) == len(queries)
    for item, (mode, limit, _, _) in zip(rows, queries):
        assert item["mode"] == mode
        assert len(item["ids"]) == limit or item["stop"]
        assert item["rebuilt"] < 32

    def check(idx, reference):
        assert rows[idx]["ids"] == rows[reference]["ids"], (idx, reference)
        assert rows[idx]["stop"] == rows[reference]["stop"]

    check(0, 7)
    check(1, 7)
    for idx in (3, 4, 5, 6):
        check(idx, 2)
    for idx, source in ((1, 0), (3, 0), (5, 4), (6, 0)):
        other = rows[source]["ids"]
        current = rows[idx]["ids"]
        common = next(
            (i for i, (a, b) in enumerate(zip(current, other)) if a != b),
            min(len(current), len(other)),
        )
        assert rows[idx]["accepted"] == common
        if len(current) > len(other):
            assert rows[idx]["fallback"]
    assert rows[1]["accepted"] == len(rows[0]["ids"])
    assert rows[5]["accepted"] == len(rows[4]["ids"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--binary", type=Path, default=Path("zig-out/bin/sushi"))
    cli.add_argument("--pack", type=Path, required=True)
    cli.add_argument("--adapter", type=Path, required=True)
    cli.add_argument("--memory", type=int, default=24)
    cli.add_argument("--length", type=int, default=8, choices=range(1, 129), metavar="1..128")
    cli.add_argument("--legacy", action="store_true")
    smoke(**vars(cli.parse_args()))
