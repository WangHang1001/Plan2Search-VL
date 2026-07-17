#!/usr/bin/env python3
"""Evaluate trajectories with an OpenAI-compatible Qwen judge.

This wrapper reuses the benchmark loading, answer extraction, concurrency and
reporting logic from ``eval_with_gpt4o.py``. Only the judge call is swapped to
``/v1/chat/completions`` so a local vLLM service can be used as LLM-as-judge.
"""

from __future__ import annotations

import argparse
import json
import os

import requests

import eval_with_gpt4o as base


QWEN_JUDGE_API_BASE = os.environ.get(
    "QWEN_JUDGE_API_BASE", os.environ.get("QWEN_API_BASE", "http://127.0.0.1:8000/v1")
)
QWEN_JUDGE_MODEL_NAME = os.environ.get(
    "QWEN_JUDGE_MODEL_NAME", os.environ.get("QWEN_MODEL_NAME", "Qwen/Qwen3-32B")
)
QWEN_JUDGE_TIMEOUT = int(os.environ.get("QWEN_JUDGE_TIMEOUT", "120"))
QWEN_JUDGE_API_KEY = os.environ.get(
    "QWEN_JUDGE_API_KEY",
    os.environ.get("QWEN_API_KEY", os.environ.get("OPENROUTER_API_KEY", "")),
).strip()
QWEN_JUDGE_HTTP_REFERER = os.environ.get(
    "QWEN_JUDGE_HTTP_REFERER", os.environ.get("QWEN_HTTP_REFERER", "")
).strip()
QWEN_JUDGE_APP_TITLE = os.environ.get(
    "QWEN_JUDGE_APP_TITLE",
    os.environ.get("QWEN_APP_TITLE", os.environ.get("OPENROUTER_APP_TITLE", "OpenSearch-VL")),
).strip()
QWEN_JUDGE_EXTRA_BODY_ENABLED = os.environ.get(
    "QWEN_JUDGE_EXTRA_BODY_ENABLED",
    "false" if "openrouter.ai" in QWEN_JUDGE_API_BASE.lower() else "true",
).lower() in {"1", "true", "yes", "on"}


def _headers() -> dict:
    headers = {"Content-Type": "application/json"}
    if QWEN_JUDGE_API_KEY:
        headers["Authorization"] = f"Bearer {QWEN_JUDGE_API_KEY}"
    if QWEN_JUDGE_HTTP_REFERER:
        headers["HTTP-Referer"] = QWEN_JUDGE_HTTP_REFERER
    if QWEN_JUDGE_APP_TITLE:
        headers["X-Title"] = QWEN_JUDGE_APP_TITLE
    return headers


def call_qwen_judge(prompt: str, max_retries: int = 5, timeout: int = QWEN_JUDGE_TIMEOUT) -> str:
    endpoint = f"{QWEN_JUDGE_API_BASE.rstrip('/')}/chat/completions"
    payload = {
        "model": QWEN_JUDGE_MODEL_NAME,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 512,
        "temperature": 0.0,
        "top_p": 1.0,
    }
    if QWEN_JUDGE_EXTRA_BODY_ENABLED:
        payload["extra_body"] = {
            "chat_template_kwargs": {"enable_thinking": False},
        }
    last_error = ""
    for _ in range(max_retries):
        try:
            response = requests.post(endpoint, headers=_headers(), json=payload, timeout=timeout)
            if response.status_code == 200:
                data = response.json()
                choices = data.get("choices", [])
                if choices:
                    return choices[0].get("message", {}).get("content", "")
                return json.dumps(data, ensure_ascii=False)
            last_error = f"HTTP {response.status_code}: {response.text[:200]}"
        except Exception as exc:
            last_error = repr(exc)
    print(f"  [Qwen judge failed] {last_error}")
    return ""


def _patch_report_model(output_path: str, benchmark: str, traj_dir: str) -> None:
    report_path = output_path or os.path.join(traj_dir, f"eval_report_{benchmark}.json")
    if not os.path.exists(report_path):
        return
    with open(report_path, "r", encoding="utf-8") as fh:
        report = json.load(fh)
    report["judge_model"] = QWEN_JUDGE_MODEL_NAME
    report["judge_backend"] = "qwen_openai_compatible"
    with open(report_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)


def main() -> None:
    base.call_gpt4o = call_qwen_judge

    parser = argparse.ArgumentParser(description="Evaluate trajectories with Qwen judge")
    parser.add_argument("--traj_dir", type=str, required=True)
    parser.add_argument("--benchmark", type=str, required=True, choices=["hle", "bc_vl", "vdr"])
    parser.add_argument("--max_workers", type=int, default=8)
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--sample_fraction", "--sample-fraction", type=float, default=1.0)
    parser.add_argument("--sample_seed", "--sample-seed", type=int, default=20260706)
    parser.add_argument("--answer_file", type=str, default=None)
    args = parser.parse_args()

    base.run_eval(
        traj_dir=args.traj_dir,
        benchmark=args.benchmark,
        max_workers=args.max_workers,
        output_path=args.output,
        limit=args.limit,
        sample_fraction=args.sample_fraction,
        sample_seed=args.sample_seed,
        answer_file=args.answer_file,
    )
    _patch_report_model(args.output, args.benchmark, args.traj_dir)


if __name__ == "__main__":
    main()
