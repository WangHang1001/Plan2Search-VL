#!/usr/bin/env python3
"""Stratified random sampling for Plan-Action trajectory data.

The sampler preserves the subset distribution in the source data as closely as
possible, using largest-remainder allocation after proportional scaling.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List


def infer_subset(item: Dict[str, Any]) -> str:
    for key in ("_subset", "subset", "data_source", "source", "category"):
        value = item.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()

    images = item.get("images")
    if isinstance(images, list) and images:
        first = images[0]
        if isinstance(first, str) and first.strip():
            parts = Path(first).parts
            for part in parts:
                if part in {"new_fvqa", "palace", "WebQA", "new_livevqa", "wikiart", "wiki_en", "wiki_zh"}:
                    return part

    raise ValueError("cannot infer subset; expected _subset/subset/data_source/source/category")


def allocate_counts(group_sizes: Dict[str, int], target_total: int) -> Dict[str, int]:
    source_total = sum(group_sizes.values())
    if target_total <= 0:
        raise ValueError("--target-total must be positive")
    if target_total > source_total:
        raise ValueError(f"target_total={target_total} exceeds source_total={source_total}")

    raw = {
        subset: target_total * size / source_total
        for subset, size in group_sizes.items()
    }
    allocated = {subset: int(value) for subset, value in raw.items()}
    remaining = target_total - sum(allocated.values())

    remainders = sorted(
        raw,
        key=lambda subset: (raw[subset] - allocated[subset], group_sizes[subset], subset),
        reverse=True,
    )
    for subset in remainders[:remaining]:
        allocated[subset] += 1

    for subset, count in allocated.items():
        if count > group_sizes[subset]:
            raise ValueError(f"allocated {count} samples for {subset}, but only {group_sizes[subset]} available")
    return allocated


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("SFT/plan_action_10k_sample/plan_action_10k_balanced_seed20260626.json"),
        help="Input 10k trajectories with plan/actions fields.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("SFT/plan_action_5k_sample/plan_action_5k_balanced_seed20260701.json"),
        help="Output sampled trajectory JSON.",
    )
    parser.add_argument(
        "--meta-output",
        type=Path,
        default=Path("SFT/plan_action_5k_sample/plan_action_5k_balanced_seed20260701.meta.json"),
        help="Output sampling metadata JSON.",
    )
    parser.add_argument("--target-total", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20260701)
    parser.add_argument(
        "--require-plan-actions",
        action="store_true",
        help="Only sample items that contain non-empty plan and actions lists.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    items = json.loads(args.input.read_text(encoding="utf-8"))
    if not isinstance(items, list):
        raise ValueError(f"input must be a JSON list: {args.input}")

    groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    skipped = []
    for index, item in enumerate(items):
        if not isinstance(item, dict):
            skipped.append({"index": index, "reason": "not an object"})
            continue
        if args.require_plan_actions:
            if not isinstance(item.get("plan"), list) or not item.get("plan"):
                skipped.append({"index": index, "reason": "missing plan"})
                continue
            if not isinstance(item.get("actions"), list) or not item.get("actions"):
                skipped.append({"index": index, "reason": "missing actions"})
                continue
        try:
            subset = infer_subset(item)
        except ValueError as exc:
            skipped.append({"index": index, "reason": str(exc)})
            continue
        item = dict(item)
        item.setdefault("_subset", subset)
        item.setdefault("_source_index", index)
        groups[subset].append(item)

    source_counts = {subset: len(values) for subset, values in sorted(groups.items())}
    allocation = allocate_counts(source_counts, args.target_total)

    rng = random.Random(args.seed)
    sampled: List[Dict[str, Any]] = []
    sampled_source_counts = Counter()
    for subset in sorted(groups):
        chosen = rng.sample(groups[subset], allocation[subset])
        sampled.extend(chosen)
        sampled_source_counts[subset] = len(chosen)
    rng.shuffle(sampled)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(sampled, ensure_ascii=False, indent=2), encoding="utf-8")

    meta = {
        "input": str(args.input),
        "output": str(args.output),
        "target_total": args.target_total,
        "seed": args.seed,
        "source_total": sum(source_counts.values()),
        "sampled_total": len(sampled),
        "source_counts": source_counts,
        "sampled_counts": dict(sorted(sampled_source_counts.items())),
        "skipped_count": len(skipped),
        "skipped_preview": skipped[:20],
    }
    args.meta_output.parent.mkdir(parents=True, exist_ok=True)
    args.meta_output.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
