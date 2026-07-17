#!/usr/bin/env python3
"""Build an original-trajectory SFT baseline aligned with a plan-action sample.

The preferred input is the sampled meta JSON that still contains the original
multi-turn ReAct `conversations` plus `actions` and `plan`. The baseline strips
`actions` and `plan` while preserving the original ShareGPT trajectory.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from copy import deepcopy
from pathlib import Path
from typing import Any


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def dump_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")


def normalize_images(images: Any, subset: Any) -> Any:
    """Make original SFT/data-relative image paths valid from the output dir."""
    if not isinstance(images, list):
        return images

    relative_prefix = f"../data/{subset}" if isinstance(subset, str) and subset else "../data"
    normalized = []
    for image in images:
        if (
            isinstance(image, str)
            and image
            and not Path(image).is_absolute()
            and not image.startswith("../")
            and not image.startswith(("http://", "https://"))
        ):
            normalized.append(f"{relative_prefix}/{image}")
        else:
            normalized.append(image)
    return normalized


def build_dataset(args: argparse.Namespace) -> None:
    project_root = args.project_root.resolve()
    sft_dir = project_root / "SFT"
    sample_path = (project_root / args.sample_json).resolve()
    plan_action_train_path = (project_root / args.plan_action_train_json).resolve()
    output_dir = (sft_dir / args.output_dir).resolve()
    output_json = output_dir / args.output_json
    dataset_info_path = output_dir / "dataset_info.json"

    sampled_items = load_json(sample_path)
    plan_action_train_items = load_json(plan_action_train_path) if plan_action_train_path.exists() else None
    if plan_action_train_items is not None and len(plan_action_train_items) != len(sampled_items):
        raise ValueError(
            f"Length mismatch: {sample_path} has {len(sampled_items)} items, "
            f"{plan_action_train_path} has {len(plan_action_train_items)} items."
        )
    baseline: list[dict[str, Any]] = []
    counts: Counter[str] = Counter()

    for sample_pos, sample in enumerate(sampled_items):
        subset = sample.get("_subset")
        if not subset:
            raise ValueError(f"Missing _subset at sample {sample_pos}")
        conversations = sample.get("conversations")
        if not isinstance(conversations, list) or not conversations:
            raise ValueError(f"Missing conversations at sample {sample_pos}")
        if conversations[0].get("from") != "human" or conversations[-1].get("from") != "gpt":
            raise ValueError(f"Invalid conversation endpoints at sample {sample_pos}")

        item = deepcopy(sample)
        item.pop("actions", None)
        item.pop("plan", None)
        item["images"] = normalize_images(item.get("images"), subset)

        image_token_count = sum(message.get("value", "").count("<image>") for message in conversations)
        if not isinstance(item["images"], list) or len(item["images"]) != image_token_count:
            raise ValueError(
                f"Image/token mismatch at sample {sample_pos}: "
                f"{len(item['images']) if isinstance(item['images'], list) else 'invalid'} images vs "
                f"{image_token_count} <image> tokens"
            )

        if plan_action_train_items is not None:
            train_item = plan_action_train_items[sample_pos]
            for identity_key in ("_subset", "_source_index"):
                if sample.get(identity_key) != train_item.get(identity_key):
                    raise ValueError(
                        f"{identity_key} mismatch between meta and train JSON at sample {sample_pos}: "
                        f"{sample.get(identity_key)!r} != {train_item.get(identity_key)!r}"
                    )
            item_question = item.get("conversations", [{}])[0].get("value")
            train_question = train_item.get("conversations", [{}])[0].get("value")
            if item_question != train_question:
                if str(item_question).strip() != str(train_question).strip():
                    raise ValueError(f"Question mismatch between meta and train JSON at sample {sample_pos}")
                item["conversations"][0]["value"] = train_question
            train_images = train_item.get("images")
            human_image_count = str(train_question).count("<image>")
            if not isinstance(train_images, list) or item["images"][:human_image_count] != train_images:
                raise ValueError(f"Initial image mismatch between meta and train JSON at sample {sample_pos}")
        baseline.append(item)
        counts[subset] += 1

    dataset_info = {
        args.dataset_name: {
            "file_name": args.output_json,
            "formatting": "sharegpt",
            "columns": {
                "messages": "conversations",
                "images": "images",
                "system": "system",
                "tools": "tools",
            },
            "tags": {
                "role_tag": "from",
                "content_tag": "value",
                "user_tag": "human",
                "assistant_tag": "gpt",
                "observation_tag": "observation",
            },
        }
    }

    dump_json(output_json, baseline)
    dump_json(dataset_info_path, dataset_info)

    print(f"Wrote {len(baseline)} samples to {output_json}")
    print(f"Wrote dataset_info to {dataset_info_path}")
    print("Subset counts:")
    for subset, count in sorted(counts.items()):
        print(f"  {subset}: {count}")

    if len(baseline) != len(sampled_items):
        raise RuntimeError("Output length mismatch.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument(
        "--sample-json",
        default="SFT/plan_action_10k_sample/plan_action_10k_balanced_seed20260626.json",
        help="Sampled 10k meta JSON containing original conversations plus actions/plan.",
    )
    parser.add_argument(
        "--plan-action-train-json",
        default="SFT/data_plan_action/plan_action_10k_balanced_seed20260626.json",
        help="Plan-action training JSON used to reuse normalized image paths.",
    )
    parser.add_argument("--output-dir", default="data_original_10k", help="Output dataset dir under SFT/.")
    parser.add_argument("--output-json", default="original_sft_10k_aligned_with_plan_action.json")
    parser.add_argument("--dataset-name", default="original_10k_sft")
    return parser.parse_args()


if __name__ == "__main__":
    build_dataset(parse_args())
