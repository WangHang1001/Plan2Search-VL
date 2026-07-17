#!/usr/bin/env python3
"""Prepare downloaded evaluation benchmarks for opensearch_vl/run_infer.py.

The inference entrypoint expects a parquet with FVQA-style columns:
data_id/category/data_source/prompt/images plus answer fields for judging.
This script converts the public raw files we can download into that shape.
"""

from __future__ import annotations

import argparse
import ast
import base64
from pathlib import Path
from typing import Any

import pandas as pd


def _answers(value: Any, fallback: Any = "") -> list[str]:
    if isinstance(value, list):
        return [str(x) for x in value]
    if isinstance(value, str):
        try:
            parsed = ast.literal_eval(value)
            if isinstance(parsed, list):
                return [str(x) for x in parsed]
        except Exception:
            pass
        return [value] if value else ([str(fallback)] if fallback else [])
    return [str(value)] if value else ([str(fallback)] if fallback else [])


def _image_bytes_from_b64(value: Any) -> bytes | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        return base64.b64decode(value.split("base64,", 1)[-1])
    except Exception:
        return None


def _prompt(question: Any) -> list[dict[str, str]]:
    return [{"role": "user", "content": str(question or "")}]


def convert_bc_vl(root: Path) -> None:
    src = root / "bc_vl" / "BrowseComp-VL.tsv"
    if not src.exists():
        print(f"[skip] BC-VL source missing: {src}")
        return

    df = pd.read_csv(src, sep="\t")
    if df.columns[0].startswith("\ufeff"):
        df = df.rename(columns={df.columns[0]: df.columns[0].lstrip("\ufeff")})

    print(f"[bc_vl] raw rows={len(df)} columns={list(df.columns)}")
    for level, suffix in (("level_1", "level1"), ("level_2", "level2")):
        rows = []
        part = df[df["category"] == level].copy()
        for _, row in part.iterrows():
            ans = _answers(row.get("answers"), row.get("answer", ""))
            img = _image_bytes_from_b64(row.get("image"))
            idx = int(row.get("index", len(rows)))
            rows.append(
                {
                    "data_id": f"bc_vl_{level}_{idx}",
                    "id": f"bc_vl_{level}_{idx}",
                    "category": level,
                    "data_source": "BrowseComp-VL",
                    "question": str(row.get("question", "")),
                    "answers": ans,
                    "answer": ans[0] if ans else "",
                    "domain": str(row.get("domain", "")),
                    "image_path": str(row.get("image_path", "")),
                    "prompt": _prompt(row.get("question", "")),
                    "images": [{"bytes": img}] if img else [],
                }
            )

        out = root / "bc_vl" / f"bc_vl_{suffix}_opensearch.parquet"
        pd.DataFrame(rows).to_parquet(out, index=False)
        print(f"[write] {out} rows={len(rows)} bytes={out.stat().st_size}")


def convert_vdr(root: Path) -> None:
    src = root / "vdr" / "vdr_testmini.parquet"
    if not src.exists():
        print(f"[skip] VDR source missing: {src}")
        return

    df = pd.read_parquet(src)
    print(f"[vdr] raw rows={len(df)} columns={list(df.columns)}")
    rows = []
    for _, row in df.iterrows():
        ans = str(row.get("answer", ""))
        image = row.get("image")
        rows.append(
            {
                "data_id": str(row.get("id", f"vdr_{len(rows)}")),
                "id": str(row.get("id", f"vdr_{len(rows)}")),
                "category": "vdr",
                "data_source": "VDR-Bench-testmini",
                "question": str(row.get("question", "")),
                "answer": ans,
                "answers": [ans] if ans else [],
                "prompt": _prompt(row.get("question", "")),
                "images": [{"bytes": image}] if isinstance(image, (bytes, bytearray)) else [],
            }
        )

    out = root / "vdr" / "vdr_testmini_opensearch.parquet"
    pd.DataFrame(rows).to_parquet(out, index=False)
    print(f"[write] {out} rows={len(rows)} bytes={out.stat().st_size}")


def validate_optional_full_vdr(root: Path) -> None:
    full = root / "vdr" / "vdr_full.parquet"
    if not full.exists():
        return
    try:
        pd.read_parquet(full, columns=["id"])
    except Exception as exc:
        print(f"[remove] corrupted optional VDR full file: {full} ({exc})")
        full.unlink()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("opensearch_vl/benchmarks"),
        help="Benchmark root directory inside the project.",
    )
    args = parser.parse_args()

    args.root.mkdir(parents=True, exist_ok=True)
    validate_optional_full_vdr(args.root)
    convert_bc_vl(args.root)
    convert_vdr(args.root)


if __name__ == "__main__":
    main()
