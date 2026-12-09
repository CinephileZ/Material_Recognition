#!/usr/bin/env python3
"""Extract examples whose rm_reward score is zero from a log file."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Iterable, TextIO


SEPARATOR = "-" * 72
SCORE_RE = re.compile(r"\brm_reward\s+score\s*[:=]\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+))\b", re.IGNORECASE)
IMAGE_RE = re.compile(r"^(?P<path>.*\.(?:png|jpg|jpeg|webp|bmp))$", re.IGNORECASE)
KEY_VALUE_RE = re.compile(r"^(?P<key>predict_str|ground_truth):\s*(?P<value>.*)$")
RAW_RESPONSE_RE = re.compile(r"^\[rm_reward\]\s+raw response_text:\s*(?P<value>.*)$")


def iter_blocks(lines: Iterable[str]) -> Iterable[list[str]]:
    block: list[str] = []
    for line in lines:
        stripped = line.rstrip("\n")
        if stripped == SEPARATOR:
            if block:
                yield block
                block = []
            continue
        block.append(stripped)
    if block:
        yield block


def parse_block(block: list[str]) -> dict[str, object]:
    item: dict[str, object] = {
        "image": None,
        "predict_str": None,
        "ground_truth": None,
        "score": None,
        "raw_response_text": None,
        "block": "\n".join(block),
    }

    for line in block:
        score_match = SCORE_RE.search(line)
        if score_match:
            item["score"] = float(score_match.group(1))

        kv_match = KEY_VALUE_RE.match(line)
        if kv_match:
            item[kv_match.group("key")] = kv_match.group("value")
            continue

        raw_match = RAW_RESPONSE_RE.match(line)
        if raw_match:
            item["raw_response_text"] = raw_match.group("value")
            continue

        if item["image"] is None and IMAGE_RE.match(line):
            item["image"] = line

    return item


def is_target_score(item: dict[str, object], target: float, eps: float) -> bool:
    score = item.get("score")
    return isinstance(score, float) and abs(score - target) <= eps


def write_text(items: list[dict[str, object]], out: TextIO) -> None:
    for index, item in enumerate(items):
        if index:
            out.write(f"{SEPARATOR}\n")
        out.write(str(item["block"]).rstrip())
        out.write("\n")


def write_jsonl(items: list[dict[str, object]], out: TextIO) -> None:
    for item in items:
        out.write(json.dumps(item, ensure_ascii=False))
        out.write("\n")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Extract die.log examples whose rm_reward score matches the target score.",
    )
    parser.add_argument(
        "log_file",
        nargs="?",
        default="die.log",
        help="Input log file. Defaults to die.log.",
    )
    parser.add_argument(
        "-o",
        "--output",
        help="Output file. Defaults to stdout.",
    )
    parser.add_argument(
        "--score",
        type=float,
        default=0.0,
        help="Target rm_reward score. Defaults to 0.0.",
    )
    parser.add_argument(
        "--eps",
        type=float,
        default=1e-12,
        help="Float comparison tolerance. Defaults to 1e-12.",
    )
    parser.add_argument(
        "--format",
        choices=("text", "jsonl"),
        default="text",
        help="Output format. Defaults to text.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    log_path = Path(args.log_file)

    with log_path.open("r", encoding="utf-8", errors="replace") as f:
        items = [
            item
            for item in (parse_block(block) for block in iter_blocks(f))
            if is_target_score(item, args.score, args.eps)
        ]

    if args.output:
        with Path(args.output).open("w", encoding="utf-8") as out:
            write_jsonl(items, out) if args.format == "jsonl" else write_text(items, out)
    else:
        write_jsonl(items, sys.stdout) if args.format == "jsonl" else write_text(items, sys.stdout)

    print(f"matched {len(items)} examples with rm_reward score={args.score}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
