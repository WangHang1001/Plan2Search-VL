"""Lazy bootstrap for an optional, external ``upload.py`` COS uploader.

The internal codebase ships a small ``upload.py`` that wraps the Tencent
COS Python SDK. To keep this package self-contained we look for the
module at runtime in a configurable list of search paths and only call
into it when it is available. When no uploader is found the rest of the
pipeline degrades gracefully: ``image_search`` returns a clear error and
edited images fall back to base64 inlining.
"""

from __future__ import annotations

import importlib.util
import hashlib
import hmac
import logging
import os
import sys
import tempfile
from datetime import datetime
from typing import Callable, List, Optional, Tuple, Union
from urllib.parse import quote

import requests
from . import config


logger = logging.getLogger(__name__)


_UploadFunc = Callable[..., Tuple[Optional[str], Optional[str]]]
_upload_cos: Optional[_UploadFunc] = None
_attempted_paths: List[str] = []


def _candidate_paths() -> List[str]:
    """Return the ordered list of directories to search for ``upload.py``."""

    candidates: List[str] = []
    here = os.path.dirname(os.path.abspath(__file__))
    candidates.append(os.path.dirname(here))  # parent of opensearch_infer/
    candidates.append(here)
    if config.COS_UPLOAD_PATHS:
        for entry in config.COS_UPLOAD_PATHS.split(":"):
            entry = entry.strip()
            if entry:
                candidates.append(entry)
    # Deduplicate while keeping order.
    seen = set()
    ordered: List[str] = []
    for path in candidates:
        if path and path not in seen:
            ordered.append(path)
            seen.add(path)
    return ordered


def _load_upload_module(path: str) -> Optional[_UploadFunc]:
    upload_file = os.path.join(path, "upload.py")
    if not os.path.exists(upload_file):
        return None
    try:
        spec = importlib.util.spec_from_file_location("upload", upload_file)
        if spec is None or spec.loader is None:
            return None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        candidate = getattr(module, "upload_cos", None)
        if callable(candidate):
            return candidate
    except Exception as exc:
        logger.warning(
            "Skipping upload.py at %s due to import error: %s",
            upload_file,
            exc,
        )
    # Fallback: add to sys.path and ``import upload`` directly. Some
    # legacy uploaders rely on relative imports inside their package.
    try:
        if path not in sys.path:
            sys.path.insert(0, path)
        import upload  # type: ignore
        candidate = getattr(upload, "upload_cos", None)
        if callable(candidate):
            return candidate
    except Exception as exc:
        logger.warning(
            "Direct import of upload.py at %s failed: %s", upload_file, exc
        )
    return None


def _ensure_loaded() -> None:
    """Discover and bind the external ``upload_cos`` once."""

    global _upload_cos, _attempted_paths

    if _upload_cos is not None or _attempted_paths:
        return

    paths = _candidate_paths()
    for path in paths:
        loaded = _load_upload_module(path)
        if loaded is not None:
            _upload_cos = loaded
            logger.info("Loaded COS uploader from %s", path)
            break
    _attempted_paths = paths

    if _upload_cos is None and _native_cos_configured():
        logger.info(
            "Legacy upload.py COS uploader not available; using native COS "
            "XML uploader. Searched: %s",
            ", ".join(paths),
        )
    elif _upload_cos is None:
        logger.info(
            "COS uploader not available. Image upload will be skipped. "
            "Searched: %s",
            ", ".join(paths),
        )


def upload_available() -> bool:
    """Return ``True`` when either legacy or native COS upload is configured."""

    _ensure_loaded()
    return _upload_cos is not None or _native_cos_configured()


def _native_cos_configured() -> bool:
    return bool(
        config.COS_SECRET_ID
        and config.COS_SECRET_KEY
        and config.COS_REGION
        and config.COS_BUCKET
    )


def _cos_host() -> str:
    return f"{config.COS_BUCKET}.cos.{config.COS_REGION}.myqcloud.com"


def _quote_cos_path(value: str) -> str:
    return quote(value, safe="/-_.~")


def _cos_base_url(host: Optional[str] = None) -> str:
    configured = (host or config.COS_DOMAIN or "").strip().rstrip("/")
    if configured:
        if configured.startswith(("http://", "https://")):
            return configured
        return "https://" + configured
    return "https://" + _cos_host()


def _hmac_sha1(key: Union[bytes, str], msg: str) -> str:
    if isinstance(key, str):
        key = key.encode("utf-8")
    return hmac.new(key, msg.encode("utf-8"), hashlib.sha1).hexdigest()


def _cos_auth(
    method: str,
    path: str,
    host: str,
    start: int,
    end: int,
    extra_headers: Optional[dict] = None,
) -> str:
    key_time = f"{start};{end}"
    sign_key = _hmac_sha1(config.COS_SECRET_KEY, key_time)
    signed_headers = {"host": host.lower()}
    if extra_headers:
        for key, value in extra_headers.items():
            signed_headers[key.lower()] = str(value)
    header_keys = sorted(signed_headers)
    http_headers = "&".join(
        f"{quote(key, safe='')}={quote(signed_headers[key], safe='-_.~')}"
        for key in header_keys
    )
    header_list = ";".join(header_keys)
    http_string = (
        f"{method.lower()}\n"
        f"{path}\n"
        "\n"
        f"{http_headers}\n"
    )
    string_to_sign = (
        "sha1\n"
        f"{key_time}\n"
        f"{hashlib.sha1(http_string.encode('utf-8')).hexdigest()}\n"
    )
    signature = _hmac_sha1(sign_key, string_to_sign)
    return (
        "q-sign-algorithm=sha1&"
        f"q-ak={config.COS_SECRET_ID}&"
        f"q-sign-time={key_time}&"
        f"q-key-time={key_time}&"
        f"q-header-list={header_list}&"
        "q-url-param-list=&"
        f"q-signature={signature}"
    )


def _signed_get_url(object_key: str, expire_seconds: int) -> str:
    import time

    base_url = _cos_base_url()
    host = base_url.split("://", 1)[-1].split("/", 1)[0]
    path = "/" + _quote_cos_path(object_key)
    start = int(time.time()) - 60
    end = start + max(expire_seconds, 60)
    signature = _cos_auth("GET", path, host, start, end)
    return f"{base_url}{path}?sign={quote(signature, safe='')}"


def _native_upload_file(local_path: str, object_key: str) -> Optional[str]:
    """Upload ``local_path`` to Tencent COS using the XML API directly."""

    import time

    host = _cos_host()
    path = "/" + _quote_cos_path(object_key)
    start = int(time.time()) - 60
    end = start + max(config.COS_SIGNED_URL_EXPIRE, 60)
    acl_headers = {"x-cos-acl": "public-read"} if config.COS_PUBLIC_READ else {}
    auth = _cos_auth("PUT", path, host, start, end, acl_headers)
    url = f"https://{host}{path}"
    headers = {
        "Authorization": auth,
        "Host": host,
        "Content-Type": "image/png",
    }
    headers.update(acl_headers)
    with open(local_path, "rb") as fh:
        response = requests.put(
            url,
            data=fh,
            headers=headers,
            timeout=60,
        )
    response.raise_for_status()

    if config.COS_PUBLIC_READ:
        return f"{_cos_base_url()}{path}"
    return _signed_get_url(object_key, config.COS_SIGNED_URL_EXPIRE)


def _build_object_key(
    filename_prefix: str,
    case_idx: int,
    turn_num: int,
    tool_name: str,
    userid: str,
) -> str:
    date_str = datetime.now().strftime("%Y-%m-%d")
    filename = f"{filename_prefix}_{case_idx}_trajectory_turn{turn_num}_{tool_name}.png"
    parts = [
        config.COS_KEY_PREFIX,
        userid,
        f"{filename_prefix}_{date_str}_{filename_prefix}",
        filename,
    ]
    return "/".join(part.strip("/") for part in parts if part)


def upload_pil_image(
    image_pil,
    filename_prefix: str,
    case_idx: int,
    turn_num: int,
    tool_name: str,
    userid: Optional[str] = None,
) -> Optional[str]:
    """Upload a PIL image to COS and return a public URL.

    Returns ``None`` when the uploader is unavailable or the upload fails.
    Errors are swallowed and logged so the pipeline can fall back to inline
    base64 transmission for visual reasoning.
    """

    _ensure_loaded()
    if _upload_cos is None and not _native_cos_configured():
        return None

    user = userid or config.COS_UPLOAD_USERID
    tmp_path: Optional[str] = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
            image_pil.save(tmp.name, format="PNG")
            tmp_path = tmp.name

        date_str = datetime.now().strftime("%Y-%m-%d")
        filename = (
            f"{filename_prefix}_{case_idx}_trajectory_turn{turn_num}_{tool_name}.png"
        )
        mode = f"{filename_prefix}_{date_str}_{filename_prefix}"

        if _upload_cos is not None:
            cos_key, cos_url = _upload_cos(
                tmp_path,
                filename,
                date_str,
                mode,
                user,
                use_direct_url=True,
            )

            if cos_url:
                return cos_url
            if cos_key and config.COS_BUCKET_HOST_TEMPLATE:
                return config.COS_BUCKET_HOST_TEMPLATE.rstrip("/") + cos_key
            return None

        object_key = _build_object_key(
            filename_prefix, case_idx, turn_num, tool_name, user
        )
        return _native_upload_file(tmp_path, object_key)
    except Exception as exc:
        logger.warning("Upload to COS failed: %s", exc)
        return None
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
