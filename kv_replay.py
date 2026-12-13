"""Replay paged KV-cache ownership for branching inference, without model weights."""

import argparse
import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

EVENT_FIELDS = {
    "start": {"op", "id", "tokens"},
    "fork": {"op", "id", "parent"},
    "append": {"op", "id", "tokens"},
    "finish": {"op", "id"},
}


@dataclass(slots=True)
class Block:
    owners: int = 1


@dataclass
class Sequence:
    tokens: int
    blocks: list[Block]


class Cache:
    """Count physical blocks alongside a baseline with private blocks per sequence."""

    def __init__(self, block_size: int):
        if block_size <= 0:
            raise ValueError("block size must be positive")
        self.block_size = block_size
        self.active: dict[str, Sequence] = {}
        self.physical = 0
        self.private = 0
        self.copies = 0
        self.peak_physical = 0
        self.peak_private = 0

    def _extend(self, seq: Sequence, tokens: int):
        if seq.tokens % self.block_size and seq.blocks[-1].owners > 1:
            # Only the shared tail can be overwritten. Full blocks are immutable.
            seq.blocks[-1].owners -= 1
            seq.blocks[-1] = Block()
            self.physical += 1
            self.copies += 1

        seq.tokens += tokens
        required = (seq.tokens + self.block_size - 1) // self.block_size
        added = required - len(seq.blocks)
        seq.blocks.extend(Block() for _ in range(added))
        self.physical += added
        self.private += added

    def apply(self, event: dict):
        op = event["op"]
        name = event["id"]
        if not isinstance(name, str) or not name.strip():
            raise ValueError("id must be a nonempty string")
        if not isinstance(op, str) or op not in EVENT_FIELDS:
            raise ValueError(f"unknown operation {op!r}")
        unexpected = event.keys() - EVENT_FIELDS[op]
        if unexpected:
            raise ValueError(f"unexpected fields for {op}: {sorted(unexpected)}")
        if op in ("start", "fork") and name in self.active:
            raise ValueError(f"{name!r} is already active")
        if op in ("append", "finish") and name not in self.active:
            raise ValueError(f"{name!r} is not active")

        if op in ("start", "append"):
            tokens = event["tokens"]
            if type(tokens) is not int or tokens <= 0:
                raise ValueError("tokens must be a positive integer")
            if op == "start":
                self.active[name] = Sequence(0, [])
            self._extend(self.active[name], tokens)
        elif op == "fork":
            parent = event["parent"]
            if not isinstance(parent, str) or parent not in self.active:
                raise ValueError(f"parent {parent!r} is not active")
            source = self.active[parent]
            self.active[name] = Sequence(source.tokens, source.blocks.copy())
            for block in source.blocks:
                block.owners += 1
            self.private += len(source.blocks)
        else:
            seq = self.active.pop(name)
            for block in seq.blocks:
                block.owners -= 1
                if block.owners == 0:
                    self.physical -= 1
            self.private -= len(seq.blocks)

        self.peak_physical = max(self.peak_physical, self.physical)
        self.peak_private = max(self.peak_private, self.private)

    def report(self, bytes_per_token: int) -> dict:
        block_bytes = self.block_size * bytes_per_token
        return {
            "block_size": self.block_size,
            "private_peak_bytes": self.peak_private * block_bytes,
            "shared_peak_bytes": self.peak_physical * block_bytes,
            "cow_copies": self.copies,
            "copied_bytes": self.copies * block_bytes,
            "live_sequences": len(self.active),
        }


def replay(lines: Iterable[str], block_sizes: list[int], bytes_per_token: int) -> list[dict]:
    if not block_sizes:
        raise ValueError("specify at least one block size")
    if bytes_per_token <= 0:
        raise ValueError("bytes per token must be positive")
    caches = [Cache(size) for size in block_sizes]
    seen_event = False
    for line_number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            event = json.loads(line)
            if not isinstance(event, dict):
                raise ValueError("expected a JSON object")
            for cache in caches:
                cache.apply(event)
        except KeyError as exc:
            raise ValueError(f"line {line_number}: missing field {exc}") from exc
        except ValueError as exc:
            raise ValueError(f"line {line_number}: {exc}") from exc
        seen_event = True
    if not seen_event:
        raise ValueError("empty trace")
    return [cache.report(bytes_per_token) for cache in caches]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path, help="one JSON event per line")
    parser.add_argument("--block-size", nargs="+", type=int, default=[8, 16, 32],
                        help="tokens per block, one or more values")
    parser.add_argument("--bytes-per-token", type=int, default=131072,
                        help="K + V bytes across all layers (default: 131072)")
    parser.add_argument("--json", action="store_true", help="emit exact byte counts")
    args = parser.parse_args()
    try:
        with args.trace.open(encoding="utf-8") as stream:
            rows = replay(stream, args.block_size, args.bytes_per_token)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    if args.json:
        print(json.dumps(rows, indent=2))
        return
    print("Block   Private MiB   Shared MiB   Peak saved   Copies   Copied MiB   Live")
    for row in rows:
        private = row["private_peak_bytes"]
        shared = row["shared_peak_bytes"]
        mib = 1024**2
        print(f"{row['block_size']:5} {private / mib:13.2f} {shared / mib:12.2f}"
              f" {1 - shared / private:11.1%} {row['cow_copies']:8}"
              f" {row['copied_bytes'] / mib:12.2f} {row['live_sequences']:6}")


if __name__ == "__main__":
    main()
