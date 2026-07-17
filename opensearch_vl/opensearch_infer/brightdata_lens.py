"""Bright Data Google Lens adapter for the ``image_search`` tool.

The agent-side tool contract is deliberately small: ``search.image_search``
receives either an image URL or a local image path and calls a
``visual_lookup`` callable. This module implements that callable using
Bright Data's SERP API Google Lens endpoint while preserving the existing
tool semantics.
"""

from __future__ import annotations

import json
import logging
import base64
import mimetypes
import os
import socket
import ssl
import tempfile
from typing import Any, Dict, List, Optional
from urllib.parse import quote
from uuid import uuid4

import requests
from PIL import Image

from . import config
from . import cos_upload


logger = logging.getLogger(__name__)

_LENS_BASE_URL = "https://lens.google.com/uploadbyurl"
_LENS_UPLOAD_URL = "https://lens.google.com/v3/upload"
_SUPPORTED_MODES = {
    "",
    "all",
    "exact_matches",
    "visual_matches",
    "products",
    "homework",
}


def is_configured() -> bool:
    """Return ``True`` when Bright Data Lens credentials are available."""

    return bool(
        (config.BRIGHTDATA_API_KEY and config.BRIGHTDATA_LENS_ZONE)
        or upload_file_configured()
    )


def upload_file_configured() -> bool:
    """Return ``True`` when native proxy credentials are available."""

    return bool(
        config.BRIGHTDATA_PROXY_HOST
        and config.BRIGHTDATA_PROXY_PORT
        and config.BRIGHTDATA_PROXY_USER
        and config.BRIGHTDATA_PROXY_PASSWORD
    )


def _preproxy_configured() -> bool:
    return bool(config.BRIGHTDATA_PREPROXY_SOCKS_HOST and config.BRIGHTDATA_PREPROXY_SOCKS_PORT)


def build_lens_url(image_url: str) -> str:
    """Build the Google Lens URL documented by Bright Data."""

    if not image_url:
        raise ValueError("image_url is required")

    mode = config.BRIGHTDATA_LENS_MODE.strip()
    if mode not in _SUPPORTED_MODES:
        raise ValueError(
            "Unsupported BRIGHTDATA_LENS_MODE={!r}; expected one of {}".format(
                mode, ", ".join(sorted(m for m in _SUPPORTED_MODES if m))
            )
        )

    lens_url = f"{_LENS_BASE_URL}?url={quote(image_url, safe='')}&brd_json=1"
    if mode and mode != "all":
        lens_url += f"&brd_lens={quote(mode, safe='')}"
    if config.BRIGHTDATA_LENS_HL:
        lens_url += f"&hl={quote(config.BRIGHTDATA_LENS_HL, safe='')}"
    if config.BRIGHTDATA_LENS_UULE:
        lens_url += f"&uule={quote(config.BRIGHTDATA_LENS_UULE, safe='+,')}"
    return lens_url


def _parse_response(response: requests.Response) -> Any:
    """Parse Bright Data's raw response, accepting either JSON or text."""

    try:
        data = response.json()
        if isinstance(data, dict) and isinstance(data.get("body"), str):
            body = data["body"].strip()
            if body.startswith("{") or body.startswith("["):
                try:
                    return json.loads(body)
                except json.JSONDecodeError:
                    return data
        return data
    except ValueError:
        text = response.text.strip()
        if not text:
            return {}
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return {"raw": text}


def _raise_for_brightdata_wrapper_error(data: Any) -> None:
    """Surface Bright Data browser-pool / target-page errors for retries."""

    if not isinstance(data, dict):
        return
    status_code = data.get("status_code")
    headers = data.get("headers") if isinstance(data.get("headers"), dict) else {}
    brd_error = headers.get("x-brd-error") or headers.get("x-brd-error-code")
    if status_code and int(status_code) >= 400:
        detail = brd_error or data.get("body") or f"status_code={status_code}"
        raise RuntimeError(f"Bright Data Lens request failed: {detail}")
    if data == {}:
        raise RuntimeError("Bright Data Lens request returned an empty body")


def _parse_upload_response(response: requests.Response) -> Any:
    """Parse the Lens upload response.

    The native proxy endpoint can return parsed JSON directly, HTML with
    embedded JSON, or an empty body when the browser pool fails. We accept the
    useful JSON shapes and otherwise preserve a short raw prefix for debugging.
    """

    data = _parse_response(response)
    if isinstance(data, dict):
        if "body" in data and isinstance(data["body"], str):
            body = data["body"].strip()
            if body.startswith("{"):
                try:
                    return json.loads(body)
                except json.JSONDecodeError:
                    pass
        return data
    return data


def _parse_upload_bytes(body: bytes) -> Any:
    text = body.decode("utf-8", errors="replace").strip()
    if not text:
        return {}
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return {"raw": text[:4000]}


def _recv_exact(sock: socket.socket, size: int) -> bytes:
    chunks = []
    remaining = size
    while remaining:
        chunk = sock.recv(remaining)
        if not chunk:
            raise OSError("socket closed while reading")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _open_socks5_connection(
    target_host: str,
    target_port: int,
    socks_host: str,
    socks_port: int,
    timeout: int,
) -> socket.socket:
    sock = socket.create_connection((socks_host, socks_port), timeout=timeout)
    sock.settimeout(timeout)
    sock.sendall(b"\x05\x01\x00")
    greeting = _recv_exact(sock, 2)
    if greeting != b"\x05\x00":
        sock.close()
        raise OSError(f"SOCKS5 authentication negotiation failed: {greeting!r}")

    host_bytes = target_host.encode("idna")
    if len(host_bytes) > 255:
        sock.close()
        raise OSError(f"SOCKS5 target host is too long: {target_host}")
    request = (
        b"\x05\x01\x00\x03"
        + bytes([len(host_bytes)])
        + host_bytes
        + int(target_port).to_bytes(2, "big")
    )
    sock.sendall(request)
    header = _recv_exact(sock, 4)
    if header[1] != 0:
        sock.close()
        raise OSError(f"SOCKS5 connect failed with reply code {header[1]}")
    atyp = header[3]
    if atyp == 1:
        _recv_exact(sock, 4)
    elif atyp == 3:
        length = _recv_exact(sock, 1)[0]
        _recv_exact(sock, length)
    elif atyp == 4:
        _recv_exact(sock, 16)
    else:
        sock.close()
        raise OSError(f"Unsupported SOCKS5 address type in reply: {atyp}")
    _recv_exact(sock, 2)
    return sock


def _read_until(sock: socket.socket, marker: bytes) -> bytes:
    data = bytearray()
    while marker not in data:
        chunk = sock.recv(4096)
        if not chunk:
            break
        data.extend(chunk)
        if len(data) > 1024 * 1024:
            raise OSError("HTTP headers exceeded 1 MiB")
    return bytes(data)


def _decode_chunked(body: bytes) -> bytes:
    pos = 0
    chunks = []
    while True:
        end = body.find(b"\r\n", pos)
        if end < 0:
            raise OSError("Malformed chunked response")
        size_line = body[pos:end].split(b";", 1)[0].strip()
        size = int(size_line, 16)
        pos = end + 2
        if size == 0:
            return b"".join(chunks)
        chunks.append(body[pos : pos + size])
        pos += size + 2


def _read_chunked_body(sock: socket.socket, initial: bytes) -> bytes:
    buffer = bytearray(initial)
    chunks = []

    def read_until_marker(marker: bytes) -> bytes:
        while marker not in buffer:
            chunk = sock.recv(65536)
            if not chunk:
                raise OSError("socket closed while reading chunked response")
            buffer.extend(chunk)
        idx = buffer.index(marker)
        out = bytes(buffer[:idx])
        del buffer[: idx + len(marker)]
        return out

    while True:
        size_line = read_until_marker(b"\r\n").split(b";", 1)[0].strip()
        if not size_line:
            continue
        size = int(size_line, 16)
        if size == 0:
            read_until_marker(b"\r\n")
            return b"".join(chunks)
        while len(buffer) < size + 2:
            chunk = sock.recv(65536)
            if not chunk:
                raise OSError("socket closed while reading chunk data")
            buffer.extend(chunk)
        chunks.append(bytes(buffer[:size]))
        del buffer[: size + 2]


def _read_http_response(sock: socket.socket) -> tuple[int, Dict[str, str], bytes]:
    initial = _read_until(sock, b"\r\n\r\n")
    if b"\r\n\r\n" not in initial:
        raise OSError("HTTP response ended before headers")
    header_bytes, body = initial.split(b"\r\n\r\n", 1)
    header_text = header_bytes.decode("iso-8859-1", errors="replace")
    lines = header_text.split("\r\n")
    status_parts = lines[0].split(" ", 2)
    if len(status_parts) < 2 or not status_parts[1].isdigit():
        raise OSError(f"Malformed HTTP status line: {lines[0]!r}")
    status = int(status_parts[1])
    headers: Dict[str, str] = {}
    for line in lines[1:]:
        if ":" in line:
            key, value = line.split(":", 1)
            headers[key.lower()] = value.strip()

    if headers.get("transfer-encoding", "").lower() == "chunked":
        body = _read_chunked_body(sock, body)
    elif "content-length" in headers:
        expected = int(headers["content-length"])
        if len(body) < expected:
            body += _recv_exact(sock, expected - len(body))
        body = body[:expected]
    else:
        chunks = [body]
        while True:
            chunk = sock.recv(65536)
            if not chunk:
                break
            chunks.append(chunk)
        body = b"".join(chunks)

    return status, headers, body


def _read_http_headers(sock: socket.socket) -> tuple[int, Dict[str, str], bytes]:
    initial = _read_until(sock, b"\r\n\r\n")
    if b"\r\n\r\n" not in initial:
        raise OSError("HTTP response ended before headers")
    header_bytes, rest = initial.split(b"\r\n\r\n", 1)
    header_text = header_bytes.decode("iso-8859-1", errors="replace")
    lines = header_text.split("\r\n")
    status_parts = lines[0].split(" ", 2)
    if len(status_parts) < 2 or not status_parts[1].isdigit():
        raise OSError(f"Malformed HTTP status line: {lines[0]!r}")
    status = int(status_parts[1])
    headers: Dict[str, str] = {}
    for line in lines[1:]:
        if ":" in line:
            key, value = line.split(":", 1)
            headers[key.lower()] = value.strip()
    return status, headers, rest


def _connect_brightdata_tunnel_via_socks(timeout: int) -> ssl.SSLSocket:
    proxy_host = config.BRIGHTDATA_PROXY_HOST
    proxy_port = int(config.BRIGHTDATA_PROXY_PORT)
    socks_host = config.BRIGHTDATA_PREPROXY_SOCKS_HOST
    socks_port = int(config.BRIGHTDATA_PREPROXY_SOCKS_PORT)
    raw = _open_socks5_connection(proxy_host, proxy_port, socks_host, socks_port, timeout)
    auth = base64.b64encode(
        f"{config.BRIGHTDATA_PROXY_USER}:{config.BRIGHTDATA_PROXY_PASSWORD}".encode("utf-8")
    ).decode("ascii")
    connect = (
        "CONNECT lens.google.com:443 HTTP/1.1\r\n"
        "Host: lens.google.com:443\r\n"
        f"Proxy-Authorization: Basic {auth}\r\n"
        "Proxy-Connection: Keep-Alive\r\n"
        "\r\n"
    ).encode("ascii")
    raw.sendall(connect)
    status, _, body = _read_http_headers(raw)
    if status != 200:
        raw.close()
        raise OSError(f"Bright Data CONNECT failed with HTTP {status}: {body[:300]!r}")
    if body:
        raw.close()
        raise OSError("Bright Data CONNECT returned unexpected buffered body bytes")

    if config.BRIGHTDATA_PROXY_VERIFY_SSL:
        context = ssl.create_default_context()
    else:
        context = ssl._create_unverified_context()
    return context.wrap_socket(raw, server_hostname="lens.google.com")


def _build_lens_upload_request(image_path: str) -> bytes:
    boundary = "----OpenSearchVL" + uuid4().hex
    filename = os.path.basename(image_path)
    mime_type = mimetypes.guess_type(filename)[0] or "application/octet-stream"
    with open(image_path, "rb") as fh:
        image_bytes = fh.read()
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="encoded_image"; filename="{filename}"\r\n'
        f"Content-Type: {mime_type}\r\n\r\n"
    ).encode("utf-8") + image_bytes + f"\r\n--{boundary}--\r\n".encode("utf-8")
    headers = (
        "POST /v3/upload HTTP/1.1\r\n"
        "Host: lens.google.com\r\n"
        "x-unblock-data-format: parsed\r\n"
        f"Content-Type: multipart/form-data; boundary={boundary}\r\n"
        f"Content-Length: {len(body)}\r\n"
        "\r\n"
    ).encode("utf-8")
    return headers + body


def _make_upload_thumbnail(image_path: str) -> str:
    """Create a small JPEG for Lens upload and return its temp path."""

    max_side = max(64, int(config.BRIGHTDATA_LENS_UPLOAD_MAX_SIDE))
    quality = min(95, max(20, int(config.BRIGHTDATA_LENS_UPLOAD_QUALITY)))
    with Image.open(image_path) as image:
        pil_image = image.convert("RGB")
        pil_image.thumbnail((max_side, max_side))
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
            pil_image.save(tmp.name, format="JPEG", quality=quality, optimize=True)
            return tmp.name


def _upload_file_via_socks_preproxy(image_path: str) -> Any:
    timeout = config.BRIGHTDATA_LENS_TIMEOUT
    logger.info(
        "Calling Bright Data Google Lens Upload File via SOCKS preproxy: proxy=%s:%s socks=%s:%s path=%s",
        config.BRIGHTDATA_PROXY_HOST,
        config.BRIGHTDATA_PROXY_PORT,
        config.BRIGHTDATA_PREPROXY_SOCKS_HOST,
        config.BRIGHTDATA_PREPROXY_SOCKS_PORT,
        os.path.basename(image_path),
    )
    sock = _connect_brightdata_tunnel_via_socks(timeout)
    try:
        sock.settimeout(timeout)
        sock.sendall(_build_lens_upload_request(image_path))
        status, _, body = _read_http_response(sock)
    finally:
        sock.close()

    logger.info(
        "Bright Data Google Lens Upload File preproxy response: status=%s bytes=%s",
        status,
        len(body or b""),
    )
    if status >= 400:
        raise RuntimeError(f"Bright Data Lens upload failed: HTTP {status} {body[:300]!r}")
    return _parse_upload_bytes(body)


def _is_data_uri(value: object) -> bool:
    return isinstance(value, str) and value.startswith("data:image/")


def _compact_image_item(item: object, rank: int) -> Dict[str, object]:
    """Keep evidence fields and drop large base64 payloads."""

    if not isinstance(item, dict):
        return {"title": str(item), "rank": rank}

    image_url = item.get("image_url") or item.get("thumbnail")
    if not image_url and not _is_data_uri(item.get("image")):
        image_url = item.get("image")

    compact: Dict[str, object] = {
        "title": item.get("title") or item.get("name") or item.get("label"),
        "source": item.get("source"),
        "link": item.get("link") or item.get("url"),
        "image_url": image_url,
        "rank": item.get("rank", rank),
        "global_rank": item.get("global_rank"),
    }
    return {key: value for key, value in compact.items() if value not in (None, "")}


def _compact_tab(tab: object) -> Dict[str, object]:
    if not isinstance(tab, dict):
        return {"name": str(tab)}
    compact = {
        "name": tab.get("name"),
        "type": tab.get("type"),
        "selected": tab.get("selected"),
        "link": tab.get("link"),
    }
    return {key: value for key, value in compact.items() if value not in (None, "")}


def compact_lens_payload(data: Any, top_k: Optional[int] = None) -> object:
    """Reduce Bright Data Lens payload to the fields useful for summarization."""

    if not isinstance(data, dict):
        return data

    limit = top_k if top_k is not None else config.BRIGHTDATA_LENS_TOP_K
    images: List[Dict[str, object]] = []
    seen = set()
    for source_key in ("images", "organic", "related_search", "visual_matches", "exact_matches"):
        for rank, item in enumerate(data.get(source_key, []) or [], start=1):
            if len(images) >= limit:
                break
            compact_item = _compact_image_item(item, rank)
            marker = (
                compact_item.get("title"),
                compact_item.get("source"),
                compact_item.get("link"),
            )
            if marker in seen:
                continue
            seen.add(marker)
            images.append(compact_item)
        if len(images) >= limit:
            break

    tabs = [_compact_tab(tab) for tab in (data.get("tabs", []) or [])]
    compact: Dict[str, object] = {
        "general": data.get("general", {}),
        "tabs": tabs,
        "images": images,
    }

    for key in ("knowledge_graph", "answer_box", "error"):
        if key in data:
            compact[key] = data[key]

    return compact


def brightdata_lens_lookup(image_url: str) -> object:
    """Call Bright Data Google Lens for ``image_url`` and return compact JSON."""

    if not is_configured():
        raise RuntimeError(
            "Bright Data Lens is not configured. Set BRIGHTDATA_API_KEY and "
            "BRIGHTDATA_LENS_ZONE."
        )

    lens_url = build_lens_url(image_url)
    payload = {
        "zone": config.BRIGHTDATA_LENS_ZONE,
        "url": lens_url,
        "format": "raw",
    }
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {config.BRIGHTDATA_API_KEY}",
    }
    endpoint = config.BRIGHTDATA_LENS_ENDPOINT
    if config.BRIGHTDATA_LENS_ASYNC and "async=" not in endpoint:
        endpoint += "&async=true" if "?" in endpoint else "?async=true"

    logger.info(
        "Calling Bright Data Google Lens: endpoint=%s zone=%s image_url_host=%s",
        endpoint,
        config.BRIGHTDATA_LENS_ZONE,
        image_url.split("/", 3)[2] if "://" in image_url else "local",
    )
    response = requests.post(
        endpoint,
        headers=headers,
        json=payload,
        timeout=config.BRIGHTDATA_LENS_TIMEOUT,
    )
    logger.info(
        "Bright Data Google Lens response: status=%s bytes=%s",
        response.status_code,
        len(response.content or b""),
    )
    response.raise_for_status()
    data = _parse_response(response)
    _raise_for_brightdata_wrapper_error(data)
    compact = compact_lens_payload(data)
    if isinstance(compact, dict):
        logger.info(
            "Bright Data Google Lens compact result: images=%s tabs=%s has_error=%s",
            len(compact.get("images", []) or []),
            len(compact.get("tabs", []) or []),
            "error" in compact,
        )
    return compact


def brightdata_lens_upload_file(image_path: str) -> object:
    """Upload a local image file to Google Lens through Bright Data proxy."""

    if not upload_file_configured():
        raise RuntimeError(
            "Bright Data Lens upload-file proxy is not configured. Set "
            "BRIGHTDATA_PROXY_HOST, BRIGHTDATA_PROXY_PORT, "
            "BRIGHTDATA_PROXY_USER, and BRIGHTDATA_PROXY_PASSWORD."
        )
    if not image_path or not os.path.exists(image_path):
        raise FileNotFoundError(f"Image file not found for Lens upload: {image_path}")

    upload_path = _make_upload_thumbnail(image_path)
    try:
        logger.info(
            "Prepared Bright Data Lens upload thumbnail: source=%s bytes=%s max_side=%s quality=%s",
            os.path.basename(image_path),
            os.path.getsize(upload_path),
            config.BRIGHTDATA_LENS_UPLOAD_MAX_SIDE,
            config.BRIGHTDATA_LENS_UPLOAD_QUALITY,
        )

        if _preproxy_configured():
            data = _upload_file_via_socks_preproxy(upload_path)
            compact = compact_lens_payload(data)
            if isinstance(compact, dict):
                logger.info(
                    "Bright Data Google Lens Upload File compact result: images=%s tabs=%s has_error=%s",
                    len(compact.get("images", []) or []),
                    len(compact.get("tabs", []) or []),
                    "error" in compact,
                )
            return compact

        proxy_url = f"http://{config.BRIGHTDATA_PROXY_USER}:{config.BRIGHTDATA_PROXY_PASSWORD}@{config.BRIGHTDATA_PROXY_HOST}:{config.BRIGHTDATA_PROXY_PORT}"
        proxies = {"http": proxy_url, "https": proxy_url}
        headers = {"x-unblock-data-format": "parsed"}

        logger.info(
            "Calling Bright Data Google Lens Upload File: proxy=%s:%s path=%s",
            config.BRIGHTDATA_PROXY_HOST,
            config.BRIGHTDATA_PROXY_PORT,
            os.path.basename(upload_path),
        )
        with open(upload_path, "rb") as fh:
            files = {"encoded_image": (os.path.basename(upload_path), fh, "image/jpeg")}
            response = requests.post(
                _LENS_UPLOAD_URL,
                files=files,
                headers=headers,
                proxies=proxies,
                verify=False,
                timeout=config.BRIGHTDATA_LENS_TIMEOUT,
            )
        logger.info(
            "Bright Data Google Lens Upload File response: status=%s bytes=%s",
            response.status_code,
            len(response.content or b""),
        )
        response.raise_for_status()
        data = _parse_upload_response(response)
        compact = compact_lens_payload(data)
        if isinstance(compact, dict):
            logger.info(
                "Bright Data Google Lens Upload File compact result: images=%s tabs=%s has_error=%s",
                len(compact.get("images", []) or []),
                len(compact.get("tabs", []) or []),
                "error" in compact,
            )
        return compact
    finally:
        try:
            os.unlink(upload_path)
        except OSError:
            pass


def _upload_thumbnail_to_cos(image_path: str) -> str:
    """Upload a Lens-friendly local thumbnail to COS and return its URL."""

    if not cos_upload.upload_available():
        raise RuntimeError("COS upload is not configured for local Lens URL mode")
    with Image.open(image_path) as image:
        pil_image = image.convert("RGB")
        max_side = max(64, int(config.BRIGHTDATA_LENS_LOCAL_THUMB_MAX_SIDE))
        pil_image.thumbnail((max_side, max_side))
        upload_id = uuid4().hex[:12]
        url = cos_upload.upload_pil_image(
            pil_image,
            f"brightdata_lens_{upload_id}",
            0,
            0,
            "local_thumb",
        )
    if not url:
        raise RuntimeError("COS thumbnail upload returned no URL")
    return url


def brightdata_lens_lookup_local_via_cos(image_path: str) -> object:
    """Lookup a local image by uploading a compact thumbnail then using URL mode."""

    if not image_path or not os.path.exists(image_path):
        raise FileNotFoundError(f"Image file not found for Lens lookup: {image_path}")
    url = _upload_thumbnail_to_cos(image_path)
    logger.info(
        "Calling Bright Data Google Lens URL mode for local thumbnail: path=%s url_host=%s",
        os.path.basename(image_path),
        url.split("/", 3)[2] if "://" in url else "local",
    )
    return brightdata_lens_lookup(url)


def brightdata_lens_visual_lookup(
    image_url: Optional[str] = None,
    image_path: Optional[str] = None,
) -> object:
    """Lookup local images via upload-file, falling back to URL mode."""

    if image_path:
        mode = config.BRIGHTDATA_LENS_LOCAL_MODE
        if mode in {"upload", "upload_file", "native"} and upload_file_configured():
            return brightdata_lens_upload_file(image_path)
        if mode in {"cos", "cos_url", "url"}:
            return brightdata_lens_lookup_local_via_cos(image_path)
        if mode == "auto":
            if upload_file_configured():
                try:
                    return brightdata_lens_upload_file(image_path)
                except Exception as exc:
                    logger.warning(
                        "Local Lens upload-file mode failed, falling back to COS URL mode: %s",
                        exc,
                    )
            try:
                return brightdata_lens_lookup_local_via_cos(image_path)
            except Exception as exc:
                logger.warning(
                    "Local Lens COS URL mode failed, falling back to upload-file: %s",
                    exc,
                )
                if upload_file_configured():
                    return brightdata_lens_upload_file(image_path)
                raise
    if image_url:
        return brightdata_lens_lookup(image_url)
    raise ValueError("image_url or image_path is required for Bright Data Lens lookup")


def visual_lookup_from_env():
    """Return the configured visual lookup callable, or ``None``."""

    if not is_configured():
        return None
    if config.BRIGHTDATA_LENS_LOCAL_MODE in {"cos", "cos_url", "url"}:
        logger.info("Using Bright Data Google Lens COS thumbnail URL backend for local image_search")
    elif upload_file_configured():
        logger.info("Using Bright Data Google Lens Upload File backend for local image_search")
    else:
        logger.info("Using Bright Data Google Lens URL backend for image_search")
    return brightdata_lens_visual_lookup
