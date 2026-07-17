#!/usr/bin/env python3
"""Self-hosted PP-StructureV3-compatible layout parsing server.

OpenSearch-VL's runtime expects a small HTTP API that accepts a base64
image and returns ``result.layoutParsingResults[0].prunedResult`` with a
``parsing_res_list``. This wrapper uses PaddleOCR/PPStructureV3 locally and
emits that shape, so ``LAYOUT_PARSING_API_URL`` can point at this service.
"""

from __future__ import annotations

import base64
import json
import logging
import os
import tempfile
from pathlib import Path
from threading import Lock
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field


LOGGER = logging.getLogger("layout_parsing_server")
logging.basicConfig(
    level=os.environ.get("LAYOUT_SERVER_LOG_LEVEL", "INFO"),
    format="[%(asctime)s][%(levelname)s] %(message)s",
)

BACKEND = os.environ.get("LAYOUT_BACKEND", "ppstructure").lower()
AUTH_TOKEN = os.environ.get("LAYOUT_PARSING_TOKEN", "").strip()
ENGINE_LOCK = Lock()
ENGINE: Any = None
FALLBACK_ENGINE: Any = None


class LayoutRequest(BaseModel):
    file: str = Field(..., description="Base64-encoded image payload.")
    fileType: int = 1
    useChartRecognition: bool = False
    useDocOrientationClassify: bool = False
    useDocUnwarping: bool = False


app = FastAPI(title="OpenSearch-VL Layout Parsing Server")


def _check_auth(authorization: Optional[str]) -> None:
    if not AUTH_TOKEN:
        return
    expected = f"token {AUTH_TOKEN}"
    if authorization != expected:
        raise HTTPException(status_code=401, detail="invalid layout parsing token")


def _decode_image(payload: str) -> bytes:
    raw = payload.split("base64,", 1)[-1]
    try:
        return base64.b64decode(raw)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"invalid base64 image: {exc}") from exc


def _to_builtin(obj: Any) -> Any:
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    if isinstance(obj, bytes):
        return f"<bytes:{len(obj)}>"
    if isinstance(obj, (list, tuple)):
        return [_to_builtin(item) for item in obj]
    if isinstance(obj, dict):
        return {str(k): _to_builtin(v) for k, v in obj.items()}
    if hasattr(obj, "to_dict"):
        try:
            return _to_builtin(obj.to_dict())
        except Exception:
            pass
    if hasattr(obj, "json"):
        try:
            value = obj.json
            if isinstance(value, str):
                return json.loads(value)
            return _to_builtin(value)
        except Exception:
            pass
    if hasattr(obj, "__dict__"):
        return _to_builtin(vars(obj))
    return str(obj)


def _normalise_text(text: Any) -> str:
    if text is None:
        return ""
    if isinstance(text, list):
        return "\n".join(_normalise_text(item) for item in text if _normalise_text(item))
    if isinstance(text, dict):
        for key in ("text", "rec_text", "content", "block_content", "markdown"):
            if key in text:
                return _normalise_text(text[key])
        return json.dumps(text, ensure_ascii=False)
    return str(text).strip()


def _block(label: str, content: Any, **extra: Any) -> Optional[Dict[str, Any]]:
    text = _normalise_text(content)
    if not text:
        return None
    out = {"block_label": label or "text", "block_content": text}
    out.update({k: v for k, v in extra.items() if v is not None})
    return out


def _extract_blocks_from_ppstructure(result: Any) -> List[Dict[str, Any]]:
    payload = _to_builtin(result)
    blocks: List[Dict[str, Any]] = []

    def visit(obj: Any) -> None:
        if isinstance(obj, list):
            for item in obj:
                visit(item)
            return
        if not isinstance(obj, dict):
            return

        parsing = obj.get("parsing_res_list")
        if isinstance(parsing, list):
            for item in parsing:
                if isinstance(item, dict):
                    candidate = _block(
                        str(item.get("block_label") or item.get("label") or "text"),
                        item.get("block_content")
                        or item.get("content")
                        or item.get("text")
                        or item.get("markdown"),
                        bbox=item.get("block_bbox") or item.get("bbox"),
                        score=item.get("score"),
                    )
                    if candidate:
                        blocks.append(candidate)

        for text_key in (
            "markdown",
            "formatted_text",
            "rec_text",
            "text",
            "content",
            "html",
        ):
            if text_key in obj:
                candidate = _block("text", obj.get(text_key))
                if candidate:
                    blocks.append(candidate)

        for child_key in ("res", "result", "data", "page_res_list", "layout_parsing_result"):
            if child_key in obj:
                visit(obj[child_key])

    visit(payload)

    deduped: List[Dict[str, Any]] = []
    seen = set()
    for item in blocks:
        key = item["block_content"]
        if key not in seen:
            seen.add(key)
            deduped.append(item)
    return deduped


def _extract_blocks_from_ocr(result: Any) -> List[Dict[str, Any]]:
    payload = _to_builtin(result)
    blocks: List[Dict[str, Any]] = []

    def visit(obj: Any) -> None:
        if isinstance(obj, dict):
            for key in ("rec_texts", "rec_text", "text", "content"):
                if key in obj:
                    candidate = _block("text", obj[key])
                    if candidate:
                        blocks.append(candidate)
            for value in obj.values():
                visit(value)
        elif isinstance(obj, list):
            if len(obj) >= 2 and isinstance(obj[1], (list, tuple)) and obj[1]:
                text = obj[1][0]
                score = obj[1][1] if len(obj[1]) > 1 else None
                candidate = _block("text", text, bbox=obj[0], score=score)
                if candidate:
                    blocks.append(candidate)
                    return
            for item in obj:
                visit(item)

    visit(payload)
    deduped: List[Dict[str, Any]] = []
    seen = set()
    for item in blocks:
        key = item["block_content"]
        if key not in seen:
            seen.add(key)
            deduped.append(item)
    return deduped


def _get_engine() -> Any:
    global ENGINE
    with ENGINE_LOCK:
        if ENGINE is not None:
            return ENGINE
        if BACKEND == "ocr":
            from paddleocr import PaddleOCR

            LOGGER.info("Loading PaddleOCR backend")
            ENGINE = PaddleOCR(
                use_doc_orientation_classify=False,
                use_doc_unwarping=False,
                use_textline_orientation=False,
                lang=os.environ.get("LAYOUT_OCR_LANG", "en"),
            )
        else:
            from paddleocr import PPStructureV3

            LOGGER.info("Loading PPStructureV3 backend")
            ENGINE = PPStructureV3(
                use_doc_orientation_classify=False,
                use_doc_unwarping=False,
                use_textline_orientation=False,
                use_table_recognition=False,
                use_formula_recognition=False,
                use_seal_recognition=False,
                use_chart_recognition=False,
                lang=os.environ.get("LAYOUT_OCR_LANG", "en"),
            )
        return ENGINE


def _get_fallback_engine() -> Any:
    global FALLBACK_ENGINE
    with ENGINE_LOCK:
        if FALLBACK_ENGINE is None:
            from paddleocr import PaddleOCR

            LOGGER.info("Loading PaddleOCR fallback backend")
            FALLBACK_ENGINE = PaddleOCR(
                use_doc_orientation_classify=False,
                use_doc_unwarping=False,
                use_textline_orientation=False,
                lang=os.environ.get("LAYOUT_OCR_LANG", "en"),
            )
        return FALLBACK_ENGINE


def _run_prediction(path: Path, req: LayoutRequest) -> List[Dict[str, Any]]:
    try:
        engine = _get_engine()
        if BACKEND == "ocr":
            result = engine.predict(str(path))
            blocks = _extract_blocks_from_ocr(result)
        else:
            result = engine.predict(
                str(path),
                use_doc_orientation_classify=req.useDocOrientationClassify,
                use_doc_unwarping=req.useDocUnwarping,
                use_chart_recognition=req.useChartRecognition,
                format_block_content=True,
            )
            blocks = _extract_blocks_from_ppstructure(result)
        if blocks:
            return blocks
        LOGGER.warning("Primary backend returned no text blocks; trying OCR fallback")
    except Exception as exc:
        LOGGER.exception("Primary layout backend failed; trying OCR fallback: %s", exc)

    fallback = _get_fallback_engine()
    result = fallback.predict(str(path))
    return _extract_blocks_from_ocr(result)


@app.get("/health")
def health() -> Dict[str, Any]:
    return {"ok": True, "backend": BACKEND, "token_required": bool(AUTH_TOKEN)}


@app.post("/")
def parse_layout(
    req: LayoutRequest, authorization: Optional[str] = Header(default=None)
) -> Dict[str, Any]:
    _check_auth(authorization)
    data = _decode_image(req.file)

    suffix = ".png" if req.fileType == 1 else ".bin"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(data)
        tmp_path = Path(tmp.name)

    try:
        blocks = _run_prediction(tmp_path, req)
    finally:
        try:
            tmp_path.unlink()
        except OSError:
            pass

    return {
        "result": {
            "layoutParsingResults": [
                {"prunedResult": {"parsing_res_list": blocks}}
            ]
        }
    }
