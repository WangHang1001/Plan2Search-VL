#!/usr/bin/env python3
"""Build structured ReAct actions from SearchVL-SFT conversations."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


DEFAULT_SUBSETS = {
    "new_fvqa": "new_fvqa/fvqa_llama_factory_clean.json",
    "palace": "palace/palace_llama_factory_filtered.json",
    "WebQA": "WebQA/webqa_llama_factory_filtered.json",
    "new_livevqa": "new_livevqa/livevqa_llama_factory_filtered.json",
    "wikiart": "wikiart/wikiart_llama_factory_filtered.json",
    "wiki_en": "wiki_en/wiki_en_llama_factory_filtered.json",
    "wiki_zh": "wiki_zh/wiki_zh_llama_factory_filtered.json",
}

TAG_PATTERNS = {
    tag: re.compile(rf"<{tag}>\s*(.*?)\s*</{tag}>", re.IGNORECASE | re.DOTALL)
    for tag in ("think", "tool_call", "observation", "response")
}
OPEN_CLOSE_PATTERNS = {
    tag: (re.compile(rf"<{tag}>", re.IGNORECASE), re.compile(rf"</{tag}>", re.IGNORECASE))
    for tag in ("think", "tool_call", "observation", "response")
}


@dataclass
class ParseResult:
    actions: Optional[List[Dict[str, Any]]]
    reason: Optional[str] = None


def _tag_counts(text: str, tag: str) -> Tuple[int, int]:
    open_pat, close_pat = OPEN_CLOSE_PATTERNS[tag]
    return len(open_pat.findall(text)), len(close_pat.findall(text))


def _extract_single_tag(text: str, tag: str, *, required: bool = True) -> Tuple[Optional[str], Optional[str]]:
    opens, closes = _tag_counts(text, tag)
    if opens == 0 and closes == 0:
        if required:
            return None, f"missing_{tag}"
        return None, None
    if opens != closes:
        return None, f"unbalanced_{tag}:open={opens},close={closes}"

    matches = TAG_PATTERNS[tag].findall(text)
    if len(matches) != 1:
        return None, f"expected_one_{tag}_pair_found_{len(matches)}"
    return matches[0].strip(), None


def _has_complete_tag(text: str, tag: str) -> bool:
    return bool(TAG_PATTERNS[tag].search(text))


def parse_conversations(conversations: Any) -> ParseResult:
    """Parse one sample into action units.

    Expected trajectory:
      human -> (gpt[think+tool_call] -> observation)+ -> gpt[think+response]
    """
    if not isinstance(conversations, list) or not conversations:
        return ParseResult(None, "conversations_not_nonempty_list")

    actions: List[Dict[str, Any]] = []
    i = 0
    seen_final_response = False

    while i < len(conversations):
        msg = conversations[i]
        if not isinstance(msg, dict):
            return ParseResult(None, f"message_{i}_not_dict")

        role = msg.get("from")
        value = msg.get("value")
        if not isinstance(value, str):
            return ParseResult(None, f"message_{i}_value_not_string")

        if role == "human":
            if actions:
                return ParseResult(None, f"unexpected_human_after_actions_at_{i}")
            i += 1
            continue

        if role == "observation":
            return ParseResult(None, f"unexpected_observation_at_{i}")

        if role != "gpt":
            return ParseResult(None, f"unexpected_role_{role}_at_{i}")

        think, err = _extract_single_tag(value, "think", required=True)
        if err:
            return ParseResult(None, f"gpt_{i}_{err}")

        if _has_complete_tag(value, "response"):
            response, err = _extract_single_tag(value, "response", required=True)
            if err:
                return ParseResult(None, f"gpt_{i}_{err}")
            tool_call, err = _extract_single_tag(value, "tool_call", required=False)
            if err:
                return ParseResult(None, f"gpt_{i}_{err}")
            if tool_call:
                return ParseResult(None, f"gpt_{i}_has_both_tool_call_and_response")
            if i != len(conversations) - 1:
                return ParseResult(None, f"final_response_not_last_message_at_{i}")
            actions.append({
                "action_id": len(actions) + 1,
                "think": think or "",
                "tool_call": "",
                "observation": "",
                "response": response or "",
            })
            seen_final_response = True
            i += 1
            continue

        response_opens, response_closes = _tag_counts(value, "response")
        if response_opens or response_closes:
            return ParseResult(None, f"gpt_{i}_malformed_response_tag:open={response_opens},close={response_closes}")

        tool_call, err = _extract_single_tag(value, "tool_call", required=True)
        if err:
            return ParseResult(None, f"gpt_{i}_{err}")

        obs_idx = i + 1
        if obs_idx >= len(conversations):
            return ParseResult(None, f"gpt_{i}_missing_following_observation")
        obs_msg = conversations[obs_idx]
        if not isinstance(obs_msg, dict) or obs_msg.get("from") != "observation":
            return ParseResult(None, f"gpt_{i}_next_message_not_observation")
        obs_value = obs_msg.get("value")
        if not isinstance(obs_value, str):
            return ParseResult(None, f"observation_{obs_idx}_value_not_string")
        observation, err = _extract_single_tag(obs_value, "observation", required=True)
        if err:
            return ParseResult(None, f"observation_{obs_idx}_{err}")

        actions.append({
            "action_id": len(actions) + 1,
            "think": think or "",
            "tool_call": tool_call or "",
            "observation": observation or "",
            "response": "",
        })
        i += 2

    if not seen_final_response:
        return ParseResult(None, "missing_final_response")
    if not actions:
        return ParseResult(None, "no_actions_built")
    return ParseResult(actions, None)


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def dump_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, separators=(",", ":"))
    tmp.replace(path)


def output_path_for(input_path: Path, data_root: Path, args: argparse.Namespace) -> Path:
    if args.in_place:
        return input_path
    if args.output_root:
        rel = input_path.relative_to(data_root)
        return Path(args.output_root) / rel
    return input_path.with_name(f"{input_path.stem}{args.output_suffix}{input_path.suffix}")


def process_file(
    subset: str,
    input_path: Path,
    output_path: Path,
    *,
    limit: Optional[int],
    dry_run: bool,
    invalid_handle: Optional[Any],
) -> Dict[str, Any]:
    raw = load_json(input_path)
    if not isinstance(raw, list):
        raise ValueError(f"{input_path} top-level JSON is not a list")

    rows = raw[:limit] if limit else raw
    valid: List[Dict[str, Any]] = []
    reasons: Counter[str] = Counter()
    action_lens: Counter[int] = Counter()

    for idx, sample in enumerate(rows):
        if not isinstance(sample, dict):
            reasons["sample_not_dict"] += 1
            if invalid_handle:
                invalid_handle.write(json.dumps({"subset": subset, "index": idx, "reason": "sample_not_dict"}) + "\n")
            continue

        result = parse_conversations(sample.get("conversations"))
        if result.actions is None:
            reason = result.reason or "unknown_parse_error"
            reasons[reason] += 1
            if invalid_handle:
                invalid_handle.write(json.dumps({"subset": subset, "index": idx, "reason": reason}, ensure_ascii=False) + "\n")
            continue

        enriched = dict(sample)
        enriched["actions"] = result.actions
        valid.append(enriched)
        action_lens[len(result.actions)] += 1

    if not dry_run:
        if output_path == input_path:
            backup = input_path.with_suffix(input_path.suffix + ".bak")
            if not backup.exists():
                backup.write_bytes(input_path.read_bytes())
        dump_json(output_path, valid)

    return {
        "subset": subset,
        "input": str(input_path),
        "output": str(output_path),
        "total": len(rows),
        "valid": len(valid),
        "filtered": len(rows) - len(valid),
        "top_filter_reasons": reasons.most_common(20),
        "action_len_distribution": sorted(action_lens.items()),
        "dry_run": dry_run,
    }


def run_self_test() -> None:
    valid = [
        {"from": "human", "value": "<image>question"},
        {"from": "gpt", "value": "<think>t1</think><tool_call>{\"name\":\"image_search\"}</tool_call>"},
        {"from": "observation", "value": "<observation>obs1</observation>"},
        {"from": "gpt", "value": "<think>t2</think><response>answer</response>"},
    ]
    parsed = parse_conversations(valid)
    assert parsed.actions is not None
    assert len(parsed.actions) == 2
    assert parsed.actions[0]["tool_call"] == '{"name":"image_search"}'
    assert parsed.actions[0]["observation"] == "obs1"
    assert parsed.actions[1]["response"] == "answer"

    bad_open_response = [
        {"from": "human", "value": "q"},
        {"from": "gpt", "value": "<think>t</think><response>answer"},
    ]
    assert parse_conversations(bad_open_response).actions is None

    missing_observation = [
        {"from": "human", "value": "q"},
        {"from": "gpt", "value": "<think>t</think><tool_call>{}</tool_call>"},
        {"from": "gpt", "value": "<think>t</think><response>a</response>"},
    ]
    assert parse_conversations(missing_observation).actions is None

    no_response = [
        {"from": "human", "value": "q"},
        {"from": "gpt", "value": "<think>t</think><tool_call>{}</tool_call>"},
        {"from": "observation", "value": "<observation>o</observation>"},
    ]
    assert parse_conversations(no_response).actions is None
    print("self-test passed")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="SFT/data", help="Root directory containing SearchVL-SFT subset folders.")
    parser.add_argument("--subsets", nargs="*", default=list(DEFAULT_SUBSETS), help="Subset names to process.")
    parser.add_argument("--output-root", default=None, help="Mirror processed JSONs under this root.")
    parser.add_argument("--output-suffix", default="_with_actions_filtered", help="Suffix for side-by-side output JSONs.")
    parser.add_argument("--invalid-report", default=None, help="JSONL report for filtered samples.")
    parser.add_argument("--limit", type=int, default=None, help="Only process the first N rows of each selected subset.")
    parser.add_argument("--dry-run", action="store_true", help="Parse and report only; do not write processed JSONs.")
    parser.add_argument("--in-place", action="store_true", help="Overwrite input JSONs after creating a .bak backup.")
    parser.add_argument("--self-test", action="store_true", help="Run built-in parser tests and exit.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.self_test:
        run_self_test()
        return 0

    data_root = Path(args.data_root)
    unknown = [name for name in args.subsets if name not in DEFAULT_SUBSETS]
    if unknown:
        raise SystemExit(f"Unknown subset(s): {', '.join(unknown)}")

    invalid_report = Path(args.invalid_report) if args.invalid_report else data_root / "actions_parse_invalid.jsonl"
    invalid_handle = None if args.dry_run else invalid_report.open("w", encoding="utf-8")
    summaries: List[Dict[str, Any]] = []
    try:
        for subset in args.subsets:
            input_path = data_root / DEFAULT_SUBSETS[subset]
            output_path = output_path_for(input_path, data_root, args)
            summary = process_file(
                subset,
                input_path,
                output_path,
                limit=args.limit,
                dry_run=args.dry_run,
                invalid_handle=invalid_handle,
            )
            summaries.append(summary)
            print(json.dumps(summary, ensure_ascii=False, indent=2))
    finally:
        if invalid_handle:
            invalid_handle.close()

    total = sum(s["total"] for s in summaries)
    valid = sum(s["valid"] for s in summaries)
    filtered = sum(s["filtered"] for s in summaries)
    print(json.dumps({"total": total, "valid": valid, "filtered": filtered}, ensure_ascii=False, indent=2))
    if not args.dry_run:
        print(f"invalid_report={invalid_report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


