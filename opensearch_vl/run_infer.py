#!/usr/bin/env python3
"""Unified entrypoint for OpenSearch-VL inference.

Usage examples
--------------

Run the dense 8B model on the FVQA training split using two GPUs::

    python run_infer.py --model 8b --gpus 0,1 \
        --data-path /data/fvqa_train.parquet \
        --output-dir ./outputs/fvqa_train_8b

Use Claude Opus 4.5 (no local GPUs needed; requires CLAUDE_API_* env vars)::

    python run_infer.py --model claude \
        --data-path /data/fvqa_test.parquet \
        --output-dir ./outputs/fvqa_test_claude

Switch to the MoE 30B-A3B variant::

    python run_infer.py --model 30b-a3b --gpus 0,1,2,3 \
        --checkpoint /models/Qwen3-VL-30B-A3B-Instruct \
        --data-path /data/fvqa_train.parquet \
        --output-dir ./outputs/fvqa_train_30b_a3b

The model registry is defined in ``opensearch_infer/config.py``. All
default values pull from environment variables so the codebase is safe
to open-source.
"""

from __future__ import annotations

import argparse
import logging
import os
import random
import sys
import traceback
from typing import Optional

import pandas as pd

from opensearch_infer import brightdata_lens, config, pipeline
from opensearch_infer.runners import InferenceConfig, build_runner


def _case_id_for_output(row, idx: int) -> str:
    if hasattr(row, "get"):
        return str(row.get("data_id", f"case_{idx}"))
    return f"case_{idx}"


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "OpenSearch-VL Visual Investigation Agent. Supported tools: "
            "web_search, text_search, image_search, crop, layout_parsing, "
            "perspective_correct, super_resolution, sharpen."
        )
    )
    parser.add_argument(
        "--model",
        choices=sorted(config.MODEL_REGISTRY.keys()),
        default="8b",
        help="Model variant to run.",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help=(
            "Override the checkpoint path or HuggingFace id. Defaults to "
            "the per-model env variable, then the registry default."
        ),
    )
    parser.add_argument(
        "--gpus",
        type=str,
        default="0",
        help=(
            "Comma-separated CUDA device ids for Qwen3-VL. Single id uses "
            "single-GPU placement; multiple ids enable model parallelism "
            'via device_map="auto".'
        ),
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="bfloat16",
        choices=["bfloat16", "float16", "float32"],
        help="Floating point dtype for Qwen3-VL weights.",
    )
    parser.add_argument(
        "--data-path",
        type=str,
        required=True,
        help="Parquet file with FVQA-style rows.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        required=True,
        help="Directory where per-case trajectories and artifacts are written.",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="train",
        choices=["train", "test"],
        help="Tag stored in trajectories; controls intermediate filename prefix.",
    )
    parser.add_argument(
        "--start", type=int, default=0, help="First row index (inclusive)."
    )
    parser.add_argument(
        "--end",
        type=int,
        default=None,
        help="Last row index (exclusive). Defaults to len(df).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Process at most N rows starting from --start.",
    )
    parser.add_argument(
        "--category",
        type=str,
        default=None,
        help="Restrict to rows whose 'category' column equals this value.",
    )
    parser.add_argument(
        "--sample-fraction",
        type=float,
        default=float(os.environ.get("INFER_SAMPLE_FRACTION", "1.0")),
        help=(
            "Randomly evaluate this fraction of rows after category filtering "
            "(default: 1.0 = all rows)."
        ),
    )
    parser.add_argument(
        "--sample-seed",
        type=int,
        default=int(os.environ.get("INFER_SAMPLE_SEED", "20260706")),
        help="Random seed used when --sample-fraction is less than 1.",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=int(os.environ.get("INFER_MAX_TOKENS", "32768")),
        help="Per-turn generation cap.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=float(os.environ.get("INFER_TEMPERATURE", "0.0")),
        help="Sampling temperature (0 disables sampling).",
    )
    parser.add_argument(
        "--stop-after-action",
        action="store_true",
        default=os.environ.get("INFER_STOP_AFTER_ACTION", "false").lower()
        in {"1", "true", "yes", "on"},
        help=(
            "Stop local generation once </tool_call> or </response> appears. "
            "Use this for online tool-interaction evaluation."
        ),
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Root logger level.",
    )
    return parser


def _configure_logging(level: str) -> None:
    logging.basicConfig(
        format="[%(asctime)s][%(levelname)5s][%(name)s] %(message)s",
        level=getattr(logging, level),
    )


def main(argv: Optional[list[str]] = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    _configure_logging(args.log_level)
    logger = logging.getLogger("run_infer")

    runner = build_runner(
        model_name=args.model,
        checkpoint=args.checkpoint,
        gpus=args.gpus,
        dtype=args.dtype,
    )
    logger.info("Model: %s", runner.display_name)

    try:
        runner.load()
    except Exception as exc:
        logger.error("Failed to initialize runner: %s", exc, exc_info=True)
        return 1

    if not os.path.exists(args.data_path):
        logger.error("Data file not found: %s", args.data_path)
        return 1

    df = pd.read_parquet(args.data_path)
    logger.info("Loaded %d rows from %s", len(df), args.data_path)

    if args.category:
        df = df[df["category"] == args.category]
        logger.info("Filtered to category=%s: %d rows", args.category, len(df))

    sample_fraction = float(args.sample_fraction)
    if not (0 < sample_fraction <= 1):
        logger.error("--sample-fraction must be in (0, 1], got %s", sample_fraction)
        return 1
    if sample_fraction < 1.0:
        original_len = len(df)
        sample_n = max(1, int(round(original_len * sample_fraction)))
        rng = random.Random(int(args.sample_seed))
        selected = sorted(rng.sample(range(original_len), sample_n))
        df = df.iloc[selected].reset_index(drop=True)
        logger.info(
            "Randomly sampled %d/%d rows (fraction=%.4f, seed=%d)",
            len(df),
            original_len,
            sample_fraction,
            int(args.sample_seed),
        )
    else:
        df = df.reset_index(drop=True)

    start = max(0, int(args.start))
    if args.end is not None:
        end = min(int(args.end), len(df))
    elif args.limit is not None:
        end = min(start + int(args.limit), len(df))
    else:
        end = len(df)

    os.makedirs(args.output_dir, exist_ok=True)
    logger.info("Processing rows [%d, %d) -> %s", start, end, args.output_dir)

    inference_cfg = InferenceConfig(
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        stop_sequences=("</tool_call>", "</response>")
        if args.stop_after_action
        else (),
    )
    visual_lookup = brightdata_lens.visual_lookup_from_env()
    if visual_lookup is None:
        logger.info(
            "No visual lookup backend configured; image_search will return "
            "a recoverable tool error if invoked."
        )

    success, failure = 0, 0
    for idx in range(start, end):
        try:
            row = df.iloc[idx]
            case_id = _case_id_for_output(row, idx)
            out_path = os.path.join(args.output_dir, f"{case_id}_trajectory.json")
            if os.path.exists(out_path):
                logger.info("Skipping existing trajectory for case %d: %s", idx, out_path)
                success += 1
                continue
            pipeline.process_single_case(
                row=row,
                runner=runner,
                output_dir=args.output_dir,
                case_idx=idx,
                dataset_type=args.dataset,
                inference_cfg=inference_cfg,
                visual_lookup=visual_lookup,
            )
            success += 1
        except Exception as exc:
            failure += 1
            logger.error("Case %d failed: %s", idx, exc)
            traceback.print_exc()

    logger.info("Done. success=%d failure=%d output=%s", success, failure, args.output_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
