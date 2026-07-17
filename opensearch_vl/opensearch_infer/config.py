"""Environment-driven configuration and the model registry.

Every value is read from an environment variable so the codebase does
not embed any internal hostname, credential or storage path. Callers
that want non-default behaviour set the variable before running, or
override the value via the CLI.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict, Optional


# ---------------------------------------------------------------------------
# Generic runtime knobs
# ---------------------------------------------------------------------------

# Maximum number of agent turns per case before forcing termination.
MAX_TURNS: int = int(os.environ.get("AGENT_MAX_TURNS", "50"))

# Stronger online protocol for checkpoints trained on plan-action trajectories.
# When enabled, the prompt tells the model to emit only the next action or the
# final response, and the runtime truncates any hallucinated future execution.
ONLINE_INTERACTION_MODE: bool = os.environ.get(
    "ONLINE_INTERACTION_MODE", "false"
).lower() in {"1", "true", "yes", "on"}

# Optional retrieval server (used when the agent runs against a local index).
RETRIEVAL_SERVER_URL: str = os.environ.get(
    "RETRIEVAL_SERVER_URL", "http://127.0.0.1:8000"
)

# Local directory that holds raw benchmark images keyed by ``case_id``.
# When set, the pipeline can recover from broken URLs by loading the
# original picture from disk. Leave empty to disable the fallback.
FVQA_IMAGE_DIR: str = os.environ.get("FVQA_IMAGE_DIR", "")


# ---------------------------------------------------------------------------
# Optional API gateway that proxies Serper / Jina behind one HMAC key
# ---------------------------------------------------------------------------

API_HOST: str = os.environ.get("API_HOST", "")
API_USER: str = os.environ.get("API_USER", "")
API_KEY: str = os.environ.get("API_KEY", "")


def gateway_enabled() -> bool:
    """Return ``True`` when the Serper / Jina gateway is fully configured."""

    return bool(API_HOST and API_USER and API_KEY)


# ---------------------------------------------------------------------------
# Direct provider keys (used when the gateway is not configured)
# ---------------------------------------------------------------------------

SERPER_API_KEY: str = os.environ.get("SERPER_API_KEY", "")
SERPER_SEARCH_URL: str = os.environ.get(
    "SERPER_SEARCH_URL", "https://google.serper.dev/search"
)
JINA_API_KEY: str = os.environ.get("JINA_API_KEY", "")
JINA_READER_URL: str = os.environ.get("JINA_READER_URL", "https://r.jina.ai/")
JINA_HTTP_PROXY: str = os.environ.get("JINA_HTTP_PROXY", "")
JINA_HTTPS_PROXY: str = os.environ.get("JINA_HTTPS_PROXY", JINA_HTTP_PROXY)


# ---------------------------------------------------------------------------
# Direct visual lookup provider for image_search (Bright Data Google Lens)
# ---------------------------------------------------------------------------

BRIGHTDATA_API_KEY: str = os.environ.get("BRIGHTDATA_API_KEY", "")
BRIGHTDATA_LENS_ZONE: str = os.environ.get("BRIGHTDATA_LENS_ZONE", "")
BRIGHTDATA_LENS_ENDPOINT: str = os.environ.get(
    "BRIGHTDATA_LENS_ENDPOINT", "https://api.brightdata.com/request"
)
BRIGHTDATA_LENS_ASYNC: bool = os.environ.get(
    "BRIGHTDATA_LENS_ASYNC", "true"
).lower() in {"1", "true", "yes", "on"}
BRIGHTDATA_LENS_MODE: str = os.environ.get(
    "BRIGHTDATA_LENS_MODE", "visual_matches"
)
BRIGHTDATA_LENS_HL: str = os.environ.get("BRIGHTDATA_LENS_HL", "")
BRIGHTDATA_LENS_UULE: str = os.environ.get("BRIGHTDATA_LENS_UULE", "")
BRIGHTDATA_LENS_TIMEOUT: int = int(os.environ.get("BRIGHTDATA_LENS_TIMEOUT", "90"))
BRIGHTDATA_LENS_TOP_K: int = int(os.environ.get("BRIGHTDATA_LENS_TOP_K", "20"))
BRIGHTDATA_LENS_LOCAL_MODE: str = os.environ.get(
    "BRIGHTDATA_LENS_LOCAL_MODE", "cos_url"
).strip().lower()
BRIGHTDATA_LENS_LOCAL_THUMB_MAX_SIDE: int = int(
    os.environ.get("BRIGHTDATA_LENS_LOCAL_THUMB_MAX_SIDE", "640")
)
BRIGHTDATA_LENS_LOCAL_THUMB_QUALITY: int = int(
    os.environ.get("BRIGHTDATA_LENS_LOCAL_THUMB_QUALITY", "85")
)
BRIGHTDATA_LENS_UPLOAD_MAX_SIDE: int = int(
    os.environ.get("BRIGHTDATA_LENS_UPLOAD_MAX_SIDE", "384")
)
BRIGHTDATA_LENS_UPLOAD_QUALITY: int = int(
    os.environ.get("BRIGHTDATA_LENS_UPLOAD_QUALITY", "65")
)
BRIGHTDATA_PROXY_HOST: str = os.environ.get("BRIGHTDATA_PROXY_HOST", "brd.superproxy.io").strip()
BRIGHTDATA_PROXY_PORT: str = os.environ.get("BRIGHTDATA_PROXY_PORT", "33335").strip()
BRIGHTDATA_PROXY_USER: str = os.environ.get("BRIGHTDATA_PROXY_USER", "").strip()
BRIGHTDATA_PROXY_PASSWORD: str = os.environ.get("BRIGHTDATA_PROXY_PASSWORD", "").strip()
BRIGHTDATA_PREPROXY_SOCKS_HOST: str = os.environ.get(
    "BRIGHTDATA_PREPROXY_SOCKS_HOST", ""
).strip()
BRIGHTDATA_PREPROXY_SOCKS_PORT: str = os.environ.get(
    "BRIGHTDATA_PREPROXY_SOCKS_PORT", ""
).strip()
BRIGHTDATA_PROXY_VERIFY_SSL: bool = os.environ.get(
    "BRIGHTDATA_PROXY_VERIFY_SSL", "false"
).lower() in {"1", "true", "yes", "on"}


# ---------------------------------------------------------------------------
# Summarization / image-search backbone (defaults to a local OpenAI-compatible
# server such as vLLM hosting Qwen3-32B).
# ---------------------------------------------------------------------------

QWEN_API_BASE: str = os.environ.get("QWEN_API_BASE", "http://localhost:8000/v1")
QWEN_MODEL_NAME: str = os.environ.get("QWEN_MODEL_NAME", "Qwen/Qwen3-32B")
QWEN_API_KEY: str = os.environ.get(
    "QWEN_API_KEY", os.environ.get("OPENROUTER_API_KEY", "")
).strip()
QWEN_HTTP_REFERER: str = os.environ.get("QWEN_HTTP_REFERER", "").strip()
QWEN_APP_TITLE: str = os.environ.get(
    "QWEN_APP_TITLE", os.environ.get("OPENROUTER_APP_TITLE", "OpenSearch-VL")
).strip()
QWEN_EXTRA_BODY_ENABLED: bool = os.environ.get(
    "QWEN_EXTRA_BODY_ENABLED",
    "false" if "openrouter.ai" in QWEN_API_BASE.lower() else "true",
).lower() in {"1", "true", "yes", "on"}


# ---------------------------------------------------------------------------
# Layout parsing (PP-StructureV3 compatible) endpoint
# ---------------------------------------------------------------------------

LAYOUT_PARSING_API_URL: str = os.environ.get("LAYOUT_PARSING_API_URL", "")
LAYOUT_PARSING_TOKEN: str = os.environ.get("LAYOUT_PARSING_TOKEN", "")
LAYOUT_PARSING_TIMEOUT: int = int(os.environ.get("LAYOUT_PARSING_TIMEOUT", "300"))


# ---------------------------------------------------------------------------
# Claude gateway (HMAC-secured ``/data_eval`` endpoint)
# ---------------------------------------------------------------------------

CLAUDE_API_HOST: str = os.environ.get("CLAUDE_API_HOST", "")
CLAUDE_API_USER: str = os.environ.get("CLAUDE_API_USER", "")
CLAUDE_API_KEY: str = os.environ.get("CLAUDE_API_KEY", "")
CLAUDE_API_SOURCE: str = os.environ.get("CLAUDE_API_SOURCE", CLAUDE_API_USER)
CLAUDE_API_VERSION: str = os.environ.get("CLAUDE_API_VERSION", "v2.03")
CLAUDE_MODEL_MARKER: str = os.environ.get(
    "CLAUDE_MODEL_MARKER", "api_anthropic_claude-opus-4-5-20251101"
)


# ---------------------------------------------------------------------------
# COS uploader bootstrap. We keep this isolated so the package can run
# without the optional internal uploader.
# ---------------------------------------------------------------------------

COS_UPLOAD_PATHS: str = os.environ.get("COS_UPLOAD_PATHS", "")
COS_UPLOAD_USERID: str = os.environ.get("COS_UPLOAD_USERID", "opensearch-vl")
COS_BUCKET_HOST_TEMPLATE: str = os.environ.get(
    "COS_BUCKET_HOST_TEMPLATE", ""
)
"""Optional template used to reconstruct a public URL when the uploader only
returns an object key. Use ``{bucket}`` / ``{region}`` placeholders, e.g.
``http://{bucket}.cos.{region}.myqcloud.com``. Leave empty when the
uploader already returns a fully-qualified URL.
"""
COS_SECRET_ID: str = os.environ.get("COS_SECRET_ID", "").strip()
COS_SECRET_KEY: str = os.environ.get("COS_SECRET_KEY", "").strip()
COS_REGION: str = os.environ.get("COS_REGION", "").strip()
COS_BUCKET: str = os.environ.get("COS_BUCKET", "").strip()
COS_DOMAIN: str = os.environ.get(
    "COS_DOMAIN",
    os.environ.get(
        "TENCENT_COS_DOMAIN", os.environ.get("COS_PUBLIC_DOMAIN", "")
    ),
).strip()
COS_PUBLIC_READ: bool = os.environ.get("COS_PUBLIC_READ", "false").lower() in {
    "1",
    "true",
    "yes",
    "on",
}
COS_SIGNED_URL_EXPIRE: int = int(
    os.environ.get("COS_SIGNED_URL_EXPIRE", os.environ.get("SIGNED_URL_EXPIRE", "3600"))
)
COS_KEY_PREFIX: str = os.environ.get("COS_KEY_PREFIX", "opensearch-vl").strip().strip("/")


# ---------------------------------------------------------------------------
# Model registry
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ModelSpec:
    """Static metadata describing one supported model variant."""

    name: str
    family: str  # "qwen3_vl_dense" | "qwen3_vl_moe" | "claude"
    display_name: str
    default_checkpoint_env: Optional[str] = None
    default_checkpoint: str = ""
    supports_multi_gpu: bool = True
    needs_moe_patch: bool = False
    extra: Dict[str, str] = field(default_factory=dict)


MODEL_REGISTRY: Dict[str, ModelSpec] = {
    "8b": ModelSpec(
        name="8b",
        family="qwen3_vl_dense",
        display_name="Qwen3-VL-8B-Instruct",
        default_checkpoint_env="QWEN3VL_8B_PATH",
        default_checkpoint="Qwen/Qwen3-VL-8B-Instruct",
    ),
    "32b": ModelSpec(
        name="32b",
        family="qwen3_vl_dense",
        display_name="Qwen3-VL-32B-Instruct",
        default_checkpoint_env="QWEN3VL_32B_PATH",
        default_checkpoint="Qwen/Qwen3-VL-32B-Instruct",
    ),
    "30b-a3b": ModelSpec(
        name="30b-a3b",
        family="qwen3_vl_moe",
        display_name="Qwen3-VL-30B-A3B-Instruct",
        default_checkpoint_env="QWEN3VL_30B_A3B_PATH",
        default_checkpoint="Qwen/Qwen3-VL-30B-A3B-Instruct",
        needs_moe_patch=True,
    ),
    "claude": ModelSpec(
        name="claude",
        family="claude",
        display_name="Claude Opus 4.5",
        default_checkpoint="",
        supports_multi_gpu=False,
    ),
}


def resolve_checkpoint(spec: ModelSpec, override: Optional[str] = None) -> str:
    """Resolve a checkpoint path / HF id with CLI > env > default priority."""

    if override:
        return override
    if spec.default_checkpoint_env:
        env_value = os.environ.get(spec.default_checkpoint_env, "").strip()
        if env_value:
            return env_value
    return spec.default_checkpoint


def list_model_names() -> str:
    return ", ".join(sorted(MODEL_REGISTRY))
