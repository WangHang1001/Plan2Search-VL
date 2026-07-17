#!/usr/bin/env python3
"""Generate grounded high-level plans from SearchVL-SFT action trajectories.

The script reads JSON files that already contain an ``actions`` field, prompts a
teacher model to convert each successful ReAct trajectory into a grounded plan,
validates the returned JSON, and writes the plan back to each sample.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence


DEFAULT_SUBSETS = {
    "new_fvqa": "new_fvqa/fvqa_llama_factory_clean.json",
    "palace": "palace/palace_llama_factory_filtered.json",
    "WebQA": "WebQA/webqa_llama_factory_filtered.json",
    "new_livevqa": "new_livevqa/livevqa_llama_factory_filtered.json",
    "wikiart": "wikiart/wikiart_llama_factory_filtered.json",
    "wiki_en": "wiki_en/wiki_en_llama_factory_filtered.json",
    "wiki_zh": "wiki_zh/wiki_zh_llama_factory_filtered.json",
}


SYSTEM_PROMPT = """You are a trajectory-to-plan annotator for multimodal search agents.

Your task is to convert a verified successful ReAct-style multimodal tool-use trajectory into a grounded high-level plan. The plan must explain how the successful trajectory solves the question, and each plan step must be aligned with the original action ids.

You will be given:

1. A user question.
2. A successful trajectory with deterministic action ids. Each action may contain a think block, a tool call, an observation, or a final response.

Your tasks:

1. Infer a concise high-level global plan from the given question and trajectory.
2. Group consecutive original actions into logical high-level plan steps.
3. Assign each plan step the action ids that it covers.
4. Preserve the original action order.
5. Each original action id must appear in exactly one plan step. Do not repeat, overlap, skip, or reorder action ids.
6. Do not create, delete, rewrite, or modify any action, observation, tool result, entity, evidence, or final response.

Planning guidelines:

* Use 2 to 5 plan steps unless the trajectory is unusually long or structurally complex.
* Each step should describe a high-level subgoal, not a low-level tool call.
* A step may cover multiple tool calls if they serve the same subgoal.
* The action_ids of different steps must be disjoint.
* Across the full plan, concatenating all action_ids must exactly equal the original action id sequence.
* Avoid vague steps such as "analyze the image" or "search information".
* Avoid overly low-level steps such as "call crop", "call OCR", or "call text_search".
* The step should be specific enough to guide future execution.
* Group related actions that serve the same evidence-acquisition or reasoning purpose.
* Common plan steps may include visual grounding, visual enhancement, OCR or text extraction, entity identification, external evidence retrieval, multi-hop bridge resolution, evidence verification, and final answering.

Anti-leakage rules:

* Do not reveal entities, names, dates, attributes, or final answers in an early plan step unless they are already available before the actions covered by that step.
* If an entity is discovered only after ImageSearch, OCR, or TextSearch, earlier steps should refer to it generically, such as "identify the visual entity", "extract textual clues", or "obtain searchable evidence".
* Do not invent visual details, factual evidence, or tool results that are not present in the trajectory.

Return valid JSON only. Do not include any explanation outside the JSON.

The output must follow this format:
{
"plan": [
{
"step_id": 1,
"reasoning": "...",
"step": "...",
"action_ids": [1, 2]
},
{
"step_id": 2,
"reasoning": "...",
"step": "...",
"action_ids": [3, 4]
},
{
"step_id": 3,
"reasoning": "...",
"step": "...",
"action_ids": [5]
}
]
}"""


@dataclass
class PlanResult:
    plan: Optional[List[Dict[str, Any]]]
    raw_text: str
    error: Optional[str] = None


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def dump_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, separators=(",", ":"))
    tmp.replace(path)


def extract_question(sample: Dict[str, Any]) -> Optional[str]:
    conversations = sample.get("conversations")
    if not isinstance(conversations, list):
        return None
    for message in conversations:
        if not isinstance(message, dict):
            continue
        if message.get("from") == "human" and isinstance(message.get("value"), str):
            return message["value"].strip()
    return None


def format_trajectory(actions: Sequence[Dict[str, Any]]) -> str:
    blocks: List[str] = []
    for pos, action in enumerate(actions, start=1):
        action_id = action.get("action_id", pos)
        block = [f"Action {action_id}"]
        block.append("Think:")
        block.append(str(action.get("think", "")).strip())
        tool_call = str(action.get("tool_call", "") or "").strip()
        observation = str(action.get("observation", "") or "").strip()
        response = str(action.get("response", "") or "").strip()
        if tool_call:
            block.append("Tool Call:")
            block.append(tool_call)
        if observation:
            block.append("Observation:")
            block.append(observation)
        if response:
            block.append("Response:")
            block.append(response)
        blocks.append("\n".join(block))
    return "\n\n".join(blocks)


def build_user_prompt(question: str, actions: Sequence[Dict[str, Any]]) -> str:
    return (
        f"Question:\n{question}\n\n"
        f"Trajectory:\n{format_trajectory(actions)}\n\n"
        "Return only the required JSON object now. The first character of your response must be `{` "
        "and the last character must be `}`."
    )


def strip_code_fence(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*", "", stripped, flags=re.IGNORECASE)
        stripped = re.sub(r"\s*```$", "", stripped)
    return stripped.strip()


def extract_first_json_object(text: str) -> Dict[str, Any]:
    """Extract the first balanced JSON object from model output."""
    text = strip_code_fence(text)
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    start = text.find("{")
    if start < 0:
        raise ValueError("no_json_object_start")

    depth = 0
    in_string = False
    escape = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                parsed = json.loads(text[start : i + 1])
                if not isinstance(parsed, dict):
                    raise ValueError("json_root_not_object")
                return parsed
    raise ValueError("no_balanced_json_object")


def expected_action_ids(actions: Sequence[Dict[str, Any]]) -> List[int]:
    ids: List[int] = []
    for pos, action in enumerate(actions, start=1):
        raw_id = action.get("action_id", pos)
        try:
            ids.append(int(raw_id))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid_action_id_at_position_{pos}:{raw_id}") from exc
    return ids


def validate_plan_object(obj: Dict[str, Any], actions: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    plan = obj.get("plan")
    if not isinstance(plan, list) or not plan:
        raise ValueError("plan_missing_or_empty")

    valid_ids = expected_action_ids(actions)
    flattened: List[int] = []
    normalized: List[Dict[str, Any]] = []

    for i, step in enumerate(plan, start=1):
        if not isinstance(step, dict):
            raise ValueError(f"step_{i}_not_object")
        if step.get("step_id") != i:
            raise ValueError(f"step_{i}_bad_step_id:{step.get('step_id')}")
        reasoning = step.get("reasoning")
        text = step.get("step")
        action_ids = step.get("action_ids")
        if not isinstance(reasoning, str) or not reasoning.strip():
            raise ValueError(f"step_{i}_missing_reasoning")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"step_{i}_missing_step")
        if not isinstance(action_ids, list) or not action_ids:
            raise ValueError(f"step_{i}_missing_action_ids")
        try:
            ids = [int(x) for x in action_ids]
        except (TypeError, ValueError) as exc:
            raise ValueError(f"step_{i}_non_integer_action_id") from exc
        if ids != sorted(ids):
            raise ValueError(f"step_{i}_action_ids_not_sorted")
        if any(x not in valid_ids for x in ids):
            raise ValueError(f"step_{i}_action_id_out_of_range:{ids}")
        flattened.extend(ids)
        normalized.append(
            {
                "step_id": i,
                "reasoning": reasoning.strip(),
                "step": text.strip(),
                "action_ids": ids,
            }
        )

    if flattened != valid_ids:
        raise ValueError(f"plan_must_cover_actions_once:expected={valid_ids},got={flattened}")
    return normalized


def parse_and_validate_plan(raw_text: str, actions: Sequence[Dict[str, Any]]) -> PlanResult:
    try:
        obj = extract_first_json_object(raw_text)
        plan = validate_plan_object(obj, actions)
        return PlanResult(plan=plan, raw_text=raw_text)
    except Exception as exc:  # noqa: BLE001 - keep the raw model output for audit.
        return PlanResult(plan=None, raw_text=raw_text, error=str(exc))


class TeacherBackend:
    def generate(self, system_prompt: str, user_prompt: str) -> str:
        raise NotImplementedError


class MockTeacherBackend(TeacherBackend):
    """Deterministic backend for prompt, parser, and pipeline tests."""

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        ids = [int(x) for x in re.findall(r"^Action\s+(\d+)\s*$", user_prompt, flags=re.MULTILINE)]
        if not ids:
            ids = [1]
        if len(ids) == 1:
            groups = [ids]
        elif len(ids) == 2:
            groups = [[ids[0]], [ids[1]]]
        else:
            groups = [[ids[0]], ids[1:-1], [ids[-1]]]
        return json.dumps(
            {
                "plan": [
                    {
                        "step_id": i,
                        "reasoning": "Mock reasoning aligned with the covered action ids.",
                        "step": "Mock high-level grounded subgoal.",
                        "action_ids": group,
                    }
                    for i, group in enumerate(groups, start=1)
                ]
            },
            ensure_ascii=False,
        )


class TransformersTeacherBackend(TeacherBackend):
    def __init__(
        self,
        model_path: str,
        *,
        max_new_tokens: int,
        dtype: str,
        device_map: str,
        attn_implementation: Optional[str],
        enable_thinking: bool,
    ) -> None:
        import torch
        from transformers import AutoProcessor

        try:
            from transformers import AutoModelForImageTextToText as AutoModel
        except ImportError:
            from transformers import AutoModelForCausalLM as AutoModel

        torch_dtype = getattr(torch, dtype) if dtype != "auto" else "auto"
        kwargs: Dict[str, Any] = {
            "torch_dtype": torch_dtype,
            "device_map": device_map,
            "trust_remote_code": True,
        }
        if attn_implementation:
            kwargs["attn_implementation"] = attn_implementation

        self.processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
        self.model = AutoModel.from_pretrained(model_path, **kwargs)
        self.max_new_tokens = max_new_tokens
        self.enable_thinking = enable_thinking

    def _input_device(self) -> Any:
        hf_device_map = getattr(self.model, "hf_device_map", None)
        if isinstance(hf_device_map, dict):
            for device in hf_device_map.values():
                if device not in ("cpu", "disk"):
                    return device
        return getattr(self.model, "device", "cpu")

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        try:
            prompt = self.processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=self.enable_thinking,
            )
        except TypeError:
            prompt = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[prompt], return_tensors="pt")
        inputs = inputs.to(self._input_device())

        generated = self.model.generate(
            **inputs,
            max_new_tokens=self.max_new_tokens,
            do_sample=False,
            temperature=None,
            top_p=None,
        )
        new_tokens = generated[:, inputs["input_ids"].shape[1] :]
        return self.processor.batch_decode(new_tokens, skip_special_tokens=True)[0].strip()


class OpenAICompatibleTeacherBackend(TeacherBackend):
    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model_name: str,
        max_new_tokens: int,
        timeout: float,
    ) -> None:
        import httpx

        self.httpx = httpx
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model_name = model_name
        self.max_new_tokens = max_new_tokens
        self.timeout = timeout

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        max_tokens = self.max_new_tokens
        for _ in range(2):
            payload = {
                "model": self.model_name,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "max_tokens": max_tokens,
                "temperature": 0,
                "chat_template_kwargs": {"enable_thinking": False},
                "response_format": {"type": "json_object"},
            }
            response = self.httpx.post(
                f"{self.base_url}/chat/completions",
                headers={"Authorization": f"Bearer {self.api_key}"},
                json=payload,
                timeout=self.timeout,
            )
            if response.status_code < 400:
                data = response.json()
                return data["choices"][0]["message"].get("content") or ""

            body = response.text
            remaining = None
            match = re.search(r"(\d+)\s*>\s*(\d+)\s*-\s*(\d+)", body)
            if match:
                remaining = int(match.group(2)) - int(match.group(3))
            if remaining is not None and 128 <= remaining < max_tokens:
                max_tokens = max(128, remaining - 16)
                continue
            response.raise_for_status()
        response.raise_for_status()
        data = response.json()
        return data["choices"][0]["message"].get("content") or ""


def build_backend(args: argparse.Namespace) -> TeacherBackend:
    if args.backend == "mock":
        return MockTeacherBackend()
    if args.backend == "transformers":
        return TransformersTeacherBackend(
            args.model_path,
            max_new_tokens=args.max_new_tokens,
            dtype=args.dtype,
            device_map=args.device_map,
            attn_implementation=args.attn_implementation,
            enable_thinking=args.enable_thinking,
        )
    if args.backend in ("openai-compatible", "vllm"):
        api_key = args.api_key or os.environ.get("OPENAI_API_KEY") or "EMPTY"
        return OpenAICompatibleTeacherBackend(
            base_url=args.api_base,
            api_key=api_key,
            model_name=args.model_name,
            max_new_tokens=args.max_new_tokens,
            timeout=args.timeout,
        )
    raise ValueError(f"unknown backend: {args.backend}")


def retry_generate_plan(
    backend: TeacherBackend,
    question: str,
    actions: Sequence[Dict[str, Any]],
    *,
    retries: int,
    retry_sleep: float,
) -> PlanResult:
    base_user_prompt = build_user_prompt(question, actions)
    last_result = PlanResult(plan=None, raw_text="", error="not_attempted")
    for attempt in range(1, retries + 2):
        user_prompt = base_user_prompt
        if last_result.error and last_result.error != "not_attempted":
            user_prompt += (
                "\n\nPrevious output was invalid and must be corrected.\n"
                f"Validation error: {last_result.error}\n"
                "Return a new valid JSON object only. Ensure that action_ids are disjoint, "
                "ordered, and concatenate to exactly the original action id sequence. "
                "Do not repeat, skip, split, or reorder any action id."
            )
        raw = backend.generate(SYSTEM_PROMPT, user_prompt)
        result = parse_and_validate_plan(raw, actions)
        if result.plan is not None:
            return result
        last_result = result
        if attempt <= retries and retry_sleep > 0:
            time.sleep(retry_sleep)
    return last_result


def should_process_index(index: int, args: argparse.Namespace) -> bool:
    if index < args.start:
        return False
    if args.limit is not None and index >= args.start + args.limit:
        return False
    if args.shard_count > 1 and index % args.shard_count != args.shard_index:
        return False
    return True


def has_valid_existing_plan(sample: Dict[str, Any]) -> bool:
    actions = sample.get("actions")
    plan = sample.get("plan")
    if not isinstance(actions, list) or not isinstance(plan, list):
        return False
    try:
        validate_plan_object({"plan": plan}, actions)
        return True
    except ValueError:
        return False


def output_path_for(input_path: Path, input_root: Path, output_root: Path) -> Path:
    return output_root / input_path.relative_to(input_root)


def write_generation_error(
    error_handle: Optional[Any],
    *,
    subset: str,
    index: int,
    error: Optional[str],
    raw_text: str,
) -> None:
    if not error_handle:
        return
    error_handle.write(
        json.dumps(
            {
                "subset": subset,
                "index": index,
                "error": error,
                "raw_text": raw_text,
            },
            ensure_ascii=False,
        )
        + "\n"
    )
    error_handle.flush()


def generate_for_sample(
    backend: TeacherBackend,
    sample: Dict[str, Any],
    *,
    retries: int,
    retry_sleep: float,
) -> PlanResult:
    actions = sample.get("actions")
    question = extract_question(sample)
    if not isinstance(actions, list) or not actions:
        return PlanResult(plan=None, raw_text="", error="missing_actions")
    if not question:
        return PlanResult(plan=None, raw_text="", error="missing_question")
    return retry_generate_plan(
        backend,
        question,
        actions,
        retries=retries,
        retry_sleep=retry_sleep,
    )


def process_file(
    subset: str,
    input_path: Path,
    output_path: Path,
    backend: TeacherBackend,
    args: argparse.Namespace,
    error_handle: Optional[Any],
) -> Dict[str, Any]:
    if args.resume and output_path.exists():
        data = load_json(output_path)
        source = str(output_path)
    else:
        data = load_json(input_path)
        source = str(input_path)
    if not isinstance(data, list):
        raise ValueError(f"{source} top-level JSON is not a list")

    stats = {
        "subset": subset,
        "input": str(input_path),
        "output": str(output_path),
        "source": source,
        "total": len(data),
        "selected": 0,
        "generated": 0,
        "resume_skipped": 0,
        "missing_actions_skipped": 0,
        "missing_question_skipped": 0,
        "failed": 0,
    }

    def candidate_indices() -> List[int]:
        indices: List[int] = []
        for index, sample in enumerate(data):
            if not should_process_index(index, args):
                continue
            stats["selected"] += 1
            if not isinstance(sample, dict):
                stats["failed"] += 1
                continue
            if args.resume and has_valid_existing_plan(sample):
                stats["resume_skipped"] += 1
                continue
            actions = sample.get("actions")
            if not isinstance(actions, list) or not actions:
                stats["missing_actions_skipped"] += 1
                continue
            question = extract_question(sample)
            if not question:
                stats["missing_question_skipped"] += 1
                continue
            indices.append(index)
        return indices

    indices = candidate_indices()
    since_checkpoint = 0

    def handle_result(index: int, result: PlanResult) -> None:
        nonlocal since_checkpoint
        sample = data[index]
        if result.plan is None:
            stats["failed"] += 1
            write_generation_error(
                error_handle,
                subset=subset,
                index=index,
                error=result.error,
                raw_text=result.raw_text,
            )
            return

        sample["plan"] = result.plan
        stats["generated"] += 1
        since_checkpoint += 1
        if args.checkpoint_every and since_checkpoint >= args.checkpoint_every:
            if not args.dry_run:
                dump_json(output_path, data)
            since_checkpoint = 0
            print(json.dumps({**stats, "checkpoint": True}, ensure_ascii=False))

    if args.workers <= 1:
        for index in indices:
            sample = data[index]
            result = generate_for_sample(
                backend,
                sample,
                retries=args.retries,
                retry_sleep=args.retry_sleep,
            )
            handle_result(index, result)
    else:
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = {
                executor.submit(
                    generate_for_sample,
                    backend,
                    data[index],
                    retries=args.retries,
                    retry_sleep=args.retry_sleep,
                ): index
                for index in indices
            }
            for future in as_completed(futures):
                index = futures[future]
                try:
                    result = future.result()
                except Exception as exc:  # noqa: BLE001 - report failed requests and keep the shard moving.
                    result = PlanResult(plan=None, raw_text="", error=f"worker_exception:{type(exc).__name__}:{exc}")
                handle_result(index, result)

    if not args.dry_run:
        dump_json(output_path, data)
    return stats

def copy_dataset_info(input_root: Path, output_root: Path) -> None:
    src = input_root / "dataset_info.json"
    if src.exists():
        dst = output_root / "dataset_info.json"
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")


def run_self_test() -> None:
    actions = [
        {"action_id": 1, "think": "Need identify the image.", "tool_call": "{}", "observation": "entity clue", "response": ""},
        {"action_id": 2, "think": "Need verify the fact.", "tool_call": "{}", "observation": "verified evidence", "response": ""},
        {"action_id": 3, "think": "Now answer.", "tool_call": "", "observation": "", "response": "final answer"},
    ]
    question = "<image>What is the answer?"
    prompt = build_user_prompt(question, actions)
    assert "Question:" in prompt
    assert "Action 3" in prompt
    backend = MockTeacherBackend()
    raw = backend.generate(SYSTEM_PROMPT, prompt)
    result = parse_and_validate_plan(raw, actions)
    assert result.plan is not None
    assert result.plan[-1]["action_ids"] == [3]
    bad = '{"plan":[{"step_id":1,"reasoning":"x","step":"x","action_ids":[1,3]}]}'
    assert parse_and_validate_plan(bad, actions).plan is None
    print("self-test passed")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", default="SFT/data_with_actions", help="Root directory containing action-annotated SFT JSONs.")
    parser.add_argument("--output-root", default="SFT/data_with_plans", help="Root directory for JSONs with generated plan fields.")
    parser.add_argument("--subsets", nargs="*", default=list(DEFAULT_SUBSETS), help="Subset names to process.")
    parser.add_argument("--backend", choices=["transformers", "openai-compatible", "vllm", "mock"], default="transformers")
    parser.add_argument("--model-path", default=os.environ.get("QWEN3VL_32B_PATH", "model/Qwen3-VL-32B-Thinking"))
    parser.add_argument("--dtype", default="bfloat16", help="Torch dtype name for transformers backend, or auto.")
    parser.add_argument("--device-map", default="auto", help="Transformers device_map.")
    parser.add_argument("--attn-implementation", default=None, help="Optional transformers attention implementation.")
    parser.add_argument("--enable-thinking", action="store_true", help="Enable Qwen thinking mode for transformers chat template. Disabled by default for strict JSON output.")
    parser.add_argument("--api-base", default=os.environ.get("QWEN_API_BASE", "http://localhost:8000/v1"))
    parser.add_argument("--api-key", default=os.environ.get("QWEN_API_KEY"))
    parser.add_argument("--model-name", default=os.environ.get("QWEN_MODEL_NAME", "Qwen/Qwen3-VL-32B-Thinking"))
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--workers", type=int, default=1, help="Concurrent samples to process. Use >1 with vLLM/openai-compatible; transformers backend is single-worker.")
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--retry-sleep", type=float, default=1.0)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--checkpoint-every", type=int, default=20)
    parser.add_argument("--resume", action="store_true", help="Reuse existing output file and skip rows with valid plans.")
    parser.add_argument("--dry-run", action="store_true", help="Run generation and validation without writing output JSON files.")
    parser.add_argument("--error-report", default=None, help="JSONL report for failed model outputs.")
    parser.add_argument("--self-test", action="store_true", help="Run parser and prompt tests and exit.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.self_test:
        run_self_test()
        return 0
    if args.shard_count < 1:
        raise SystemExit("--shard-count must be >= 1")
    if not 0 <= args.shard_index < args.shard_count:
        raise SystemExit("--shard-index must satisfy 0 <= shard-index < shard-count")
    if args.workers < 1:
        raise SystemExit("--workers must be >= 1")
    if args.backend == "transformers" and args.workers != 1:
        raise SystemExit("--workers > 1 is only supported with --backend vllm/openai-compatible/mock")

    input_root = Path(args.input_root)
    output_root = Path(args.output_root)
    unknown = [name for name in args.subsets if name not in DEFAULT_SUBSETS]
    if unknown:
        raise SystemExit(f"Unknown subset(s): {', '.join(unknown)}")

    backend = build_backend(args)
    error_path = Path(args.error_report) if args.error_report else output_root / "plan_generation_errors.jsonl"
    if not args.dry_run:
        error_path.parent.mkdir(parents=True, exist_ok=True)
    error_handle = None if args.dry_run else error_path.open("a", encoding="utf-8")
    summaries: List[Dict[str, Any]] = []
    try:
        if not args.dry_run:
            copy_dataset_info(input_root, output_root)
        for subset in args.subsets:
            input_path = input_root / DEFAULT_SUBSETS[subset]
            output_path = output_path_for(input_path, input_root, output_root)
            if not input_path.exists() and not (args.resume and output_path.exists()):
                raise FileNotFoundError(input_path)
            summary = process_file(subset, input_path, output_path, backend, args, error_handle)
            summaries.append(summary)
            print(json.dumps(summary, ensure_ascii=False, indent=2))
    finally:
        if error_handle:
            error_handle.close()

    totals = {
        "total": sum(x["total"] for x in summaries),
        "selected": sum(x["selected"] for x in summaries),
        "generated": sum(x["generated"] for x in summaries),
        "resume_skipped": sum(x["resume_skipped"] for x in summaries),
        "missing_actions_skipped": sum(x["missing_actions_skipped"] for x in summaries),
        "missing_question_skipped": sum(x["missing_question_skipped"] for x in summaries),
        "failed": sum(x["failed"] for x in summaries),
        "output_root": str(output_root),
        "error_report": str(error_path),
    }
    print(json.dumps(totals, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
