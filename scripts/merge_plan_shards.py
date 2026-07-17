#!/usr/bin/env python3
"""Merge non-overlapping grounded-plan shards into complete SFT JSON files.

Each generation shard is expected to write full JSON arrays under:

    <shards_root>/shard_<k>/<subset-relative-json-path>

Only sample indices where ``index % shard_count == k`` are read from shard k.
This prevents duplicate/overlapping writes and makes it safe for shards to run
asynchronously.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any, Dict, List

from generate_grounded_plans import DEFAULT_SUBSETS, validate_plan_object


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def dump_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def has_valid_plan(sample: Dict[str, Any]) -> bool:
    actions = sample.get("actions")
    plan = sample.get("plan")
    if not isinstance(actions, list) or not isinstance(plan, list):
        return False
    try:
        validate_plan_object({"plan": plan}, actions)
        return True
    except ValueError:
        return False


def merge_subset(
    *,
    subset: str,
    rel_path: str,
    input_root: Path,
    shards_root: Path,
    output_root: Path,
    shard_count: int,
    require_complete: bool,
) -> Dict[str, Any]:
    input_path = input_root / rel_path
    output_path = output_root / rel_path
    data = load_json(input_path)
    if not isinstance(data, list):
        raise ValueError(f"{input_path} top-level JSON is not a list")

    shard_data: List[List[Any]] = []
    missing_shard_files: List[str] = []
    for shard_index in range(shard_count):
        shard_path = shards_root / f"shard_{shard_index}" / rel_path
        if not shard_path.exists():
            missing_shard_files.append(str(shard_path))
            shard_data.append([])
            continue
        shard_json = load_json(shard_path)
        if not isinstance(shard_json, list):
            raise ValueError(f"{shard_path} top-level JSON is not a list")
        if len(shard_json) != len(data):
            raise ValueError(
                f"{shard_path} length mismatch: shard={len(shard_json)} input={len(data)}"
            )
        shard_data.append(shard_json)

    copied = 0
    missing_plan = 0
    invalid_plan = 0
    no_actions = 0
    for index, sample in enumerate(data):
        if not isinstance(sample, dict):
            continue
        actions = sample.get("actions")
        if not isinstance(actions, list) or not actions:
            no_actions += 1
            continue

        shard_index = index % shard_count
        if not shard_data[shard_index]:
            missing_plan += 1
            continue
        shard_sample = shard_data[shard_index][index]
        if not isinstance(shard_sample, dict) or "plan" not in shard_sample:
            missing_plan += 1
            continue
        sample["plan"] = shard_sample["plan"]
        if has_valid_plan(sample):
            copied += 1
        else:
            sample.pop("plan", None)
            invalid_plan += 1

    if require_complete and (missing_shard_files or missing_plan or invalid_plan):
        raise RuntimeError(
            f"{subset} incomplete: missing_shard_files={len(missing_shard_files)} "
            f"missing_plan={missing_plan} invalid_plan={invalid_plan}"
        )

    dump_json(output_path, data)
    return {
        "subset": subset,
        "input": str(input_path),
        "output": str(output_path),
        "total": len(data),
        "copied_plans": copied,
        "missing_plan": missing_plan,
        "invalid_plan": invalid_plan,
        "no_actions": no_actions,
        "missing_shard_files": missing_shard_files,
    }


def copy_dataset_info(input_root: Path, output_root: Path) -> None:
    src = input_root / "dataset_info.json"
    if src.exists():
        dst = output_root / "dataset_info.json"
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", default="SFT/data_with_actions")
    parser.add_argument("--shards-root", default="SFT/data_with_plans_vllm_shards")
    parser.add_argument("--output-root", default="SFT/data_with_plans_vllm_merged")
    parser.add_argument("--shard-count", type=int, default=8)
    parser.add_argument("--subsets", nargs="*", default=list(DEFAULT_SUBSETS))
    parser.add_argument(
        "--require-complete",
        action="store_true",
        help="Fail if any selected action sample is missing a valid plan.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.shard_count < 1:
        raise SystemExit("--shard-count must be >= 1")
    unknown = [name for name in args.subsets if name not in DEFAULT_SUBSETS]
    if unknown:
        raise SystemExit(f"Unknown subset(s): {', '.join(unknown)}")

    input_root = Path(args.input_root)
    shards_root = Path(args.shards_root)
    output_root = Path(args.output_root)
    copy_dataset_info(input_root, output_root)

    summaries = []
    for subset in args.subsets:
        summaries.append(
            merge_subset(
                subset=subset,
                rel_path=DEFAULT_SUBSETS[subset],
                input_root=input_root,
                shards_root=shards_root,
                output_root=output_root,
                shard_count=args.shard_count,
                require_complete=args.require_complete,
            )
        )
        print(json.dumps(summaries[-1], ensure_ascii=False, indent=2))

    totals = {
        "subsets": len(summaries),
        "total": sum(x["total"] for x in summaries),
        "copied_plans": sum(x["copied_plans"] for x in summaries),
        "missing_plan": sum(x["missing_plan"] for x in summaries),
        "invalid_plan": sum(x["invalid_plan"] for x in summaries),
        "no_actions": sum(x["no_actions"] for x in summaries),
        "output_root": str(output_root),
    }
    print(json.dumps(totals, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
