#!/usr/bin/env python3
"""Build Plan-Action SFT data from sampled OpenSearch-VL trajectories.

The output keeps the multimodal ShareGPT schema expected by the local
LLaMA-Factory SFT pipeline:

[
  {
    "conversations": [
      {"from": "human", "value": "<image>..."},
      {"from": "gpt", "value": "<plan>...</plan>\n\n<execution>...</execution>"}
    ],
    "images": [...],
    "system": "...",
    "tools": "..."
  }
]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


FIELD_TAGS = (
    ("think", "think"),
    ("tool_call", "tool_call"),
    ("observation", "observation"),
    ("response", "response"),
)


def as_text(value: Any) -> str:
    """Return a stable text representation; empty/None values become ""."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).strip()


def numeric_id(value: Any, field_name: str) -> int:
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid {field_name}: {value!r}") from exc


def first_human_value(item: dict[str, Any]) -> str:
    conversations = item.get("conversations")
    if not isinstance(conversations, list):
        raise ValueError("missing conversations list")

    for message in conversations:
        if isinstance(message, dict) and message.get("from") == "human":
            value = as_text(message.get("value"))
            if value:
                return value
            raise ValueError("empty first human value")
    raise ValueError("missing human conversation")


def build_action_lookup(item: dict[str, Any]) -> dict[int, dict[str, Any]]:
    actions = item.get("actions")
    if not isinstance(actions, list):
        raise ValueError("missing actions list")

    lookup: dict[int, dict[str, Any]] = {}
    for action in actions:
        if not isinstance(action, dict):
            raise ValueError("action is not an object")
        action_id = numeric_id(action.get("action_id"), "action_id")
        if action_id in lookup:
            raise ValueError(f"duplicate action_id: {action_id}")
        lookup[action_id] = action
    return lookup


def build_plan_block(plan: list[dict[str, Any]]) -> str:
    lines = ["<plan>"]
    for step in plan:
        step_id = numeric_id(step.get("step_id"), "step_id")
        step_text = as_text(step.get("step"))
        if not step_text:
            raise ValueError(f"empty plan step text for step_id={step_id}")
        lines.append(f"Step {step_id}: {step_text}")
    lines.append("</plan>")
    return "\n".join(lines)


def render_action(action: dict[str, Any]) -> list[str]:
    chunks: list[str] = []
    for field_name, tag_name in FIELD_TAGS:
        value = as_text(action.get(field_name))
        if value:
            chunks.append(f"<{tag_name}>{value}</{tag_name}>")
    if not chunks:
        action_id = action.get("action_id")
        raise ValueError(f"action_id={action_id} has no renderable fields")
    return chunks


def build_execution_block(
    plan: list[dict[str, Any]], action_lookup: dict[int, dict[str, Any]]
) -> str:
    lines = ["<execution>"]
    for step_index, step in enumerate(plan):
        step_id = numeric_id(step.get("step_id"), "step_id")
        action_ids_raw = step.get("action_ids")
        if not isinstance(action_ids_raw, list) or not action_ids_raw:
            raise ValueError(f"empty action_ids for step_id={step_id}")

        action_ids = sorted(numeric_id(action_id, "action_ids") for action_id in action_ids_raw)
        lines.append(f"<step_{step_id}>")
        for action_id in action_ids:
            action = action_lookup.get(action_id)
            if action is None:
                raise ValueError(f"missing action_id={action_id} referenced by step_id={step_id}")
            lines.extend(render_action(action))
        lines.append(f"</step_{step_id}>")
        if step_index != len(plan) - 1:
            lines.append("")
    lines.append("</execution>")
    return "\n".join(lines)


def build_target(item: dict[str, Any]) -> str:
    plan_raw = item.get("plan")
    if not isinstance(plan_raw, list) or not plan_raw:
        raise ValueError("missing plan list")

    plan = sorted(
        (step for step in plan_raw if isinstance(step, dict)),
        key=lambda step: numeric_id(step.get("step_id"), "step_id"),
    )
    if len(plan) != len(plan_raw):
        raise ValueError("plan contains non-object step")

    action_lookup = build_action_lookup(item)
    return f"{build_plan_block(plan)}\n\n{build_execution_block(plan, action_lookup)}"


def build_sample(item: dict[str, Any]) -> dict[str, Any]:
    human_value = first_human_value(item)
    target = build_target(item)

    sample: dict[str, Any] = {
        "conversations": [
            {"from": "human", "value": human_value},
            {"from": "gpt", "value": target},
        ],
    }

    if "images" in item:
        images = normalize_images(item["images"], item.get("_subset"))
        if isinstance(images, list):
            image_token_count = human_value.count("<image>")
            if image_token_count > 0:
                images = images[:image_token_count]
        sample["images"] = images

    for key in ("system", "tools"):
        if key in item:
            sample[key] = item[key]

    for key in ("_subset", "_source_index"):
        if key in item:
            sample[key] = item[key]

    return sample


def normalize_images(images: Any, subset: Any) -> Any:
    """Make original SFT/data-relative image paths valid from data_plan_action."""
    if not isinstance(images, list):
        return images

    if isinstance(subset, str) and subset:
        relative_prefix = f"../data/{subset}"
    else:
        relative_prefix = "../data"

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


def write_dataset_info(dataset_info_path: Path, output_path: Path, dataset_name: str) -> None:
    dataset_info = {
        dataset_name: {
            "file_name": output_path.name,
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
    dataset_info_path.parent.mkdir(parents=True, exist_ok=True)
    dataset_info_path.write_text(json.dumps(dataset_info, ensure_ascii=False, indent=2), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("SFT/plan_action_10k_sample/plan_action_10k_balanced_seed20260626.json"),
        help="Input sampled trajectories with actions and plan fields.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("SFT/data_plan_action/plan_action_10k_balanced_seed20260626.json"),
        help="Output ShareGPT Plan-Action SFT data.",
    )
    parser.add_argument(
        "--dataset-info",
        type=Path,
        default=Path("SFT/data_plan_action/dataset_info.json"),
        help="dataset_info.json written next to the output data.",
    )
    parser.add_argument(
        "--dataset-name",
        default="plan_action_10k_sft",
        help="Dataset key used by LLaMA-Factory.",
    )
    parser.add_argument(
        "--errors",
        type=Path,
        default=Path("SFT/data_plan_action/plan_action_10k_errors.jsonl"),
        help="JSONL report for skipped invalid samples.",
    )
    parser.add_argument("--limit", type=int, default=None, help="Only process the first N samples.")
    parser.add_argument("--preview-count", type=int, default=0, help="Print the first N converted targets.")
    parser.add_argument("--strict", action="store_true", help="Fail if any sample is skipped.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    items = json.loads(args.input.read_text(encoding="utf-8"))
    if not isinstance(items, list):
        raise ValueError(f"input must be a list: {args.input}")
    if args.limit is not None:
        items = items[: args.limit]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.errors.parent.mkdir(parents=True, exist_ok=True)

    converted: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []

    for index, item in enumerate(items):
        try:
            if not isinstance(item, dict):
                raise ValueError("sample is not an object")
            sample = build_sample(item)
            converted.append(sample)
            if len(converted) <= args.preview_count:
                print(f"\n===== preview {len(converted)} source_index={index} =====")
                print(sample["conversations"][0]["value"])
                print(sample["conversations"][1]["value"][:4000])
        except Exception as exc:  # noqa: BLE001 - report bad data without stopping batch conversion.
            skipped.append({"index": index, "error": str(exc)})

    if skipped and args.strict:
        raise RuntimeError(f"{len(skipped)} samples failed conversion; see {args.errors}")

    args.output.write_text(json.dumps(converted, ensure_ascii=False, indent=2), encoding="utf-8")
    with args.errors.open("w", encoding="utf-8") as error_file:
        for row in skipped:
            error_file.write(json.dumps(row, ensure_ascii=False) + "\n")
    write_dataset_info(args.dataset_info, args.output, args.dataset_name)

    print(
        json.dumps(
            {
                "input": str(args.input),
                "output": str(args.output),
                "dataset_info": str(args.dataset_info),
                "errors": str(args.errors),
                "total_seen": len(items),
                "converted": len(converted),
                "skipped": len(skipped),
                "dataset_name": args.dataset_name,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
