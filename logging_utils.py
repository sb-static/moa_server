"""Console logging helpers for the MoA server."""

from __future__ import annotations

import json
import logging
import os
import sys
from typing import Any, Dict, Iterable, Mapping, Optional

SENSITIVE_KEYS = {
    "authorization",
    "api_key",
    "apikey",
    "access_token",
    "refresh_token",
    "token",
    "password",
    "secret",
    "client_secret",
    "x-api-key",
}


def get_logger() -> logging.Logger:
    """Return a configured console logger."""
    logger = logging.getLogger("moa_server")
    level_name = os.getenv("MOA_LOG_LEVEL", "DEBUG").upper()
    level = getattr(logging, level_name, logging.DEBUG)
    logger.setLevel(level)
    logger.propagate = False

    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(
            logging.Formatter(
                fmt="%(asctime)s %(levelname)s [%(name)s] %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            )
        )
        logger.addHandler(handler)

    for handler in logger.handlers:
        handler.setLevel(level)
    return logger


def _is_sensitive_key(key: str) -> bool:
    key_lower = key.lower()
    return key_lower in SENSITIVE_KEYS or any(part in key_lower for part in ("authorization", "api_key", "token", "secret", "password"))


def redact(value: Any) -> Any:
    """Recursively redact secrets from dictionaries/lists before logging."""
    if isinstance(value, Mapping):
        redacted: Dict[str, Any] = {}
        for key, item in value.items():
            key_str = str(key)
            if _is_sensitive_key(key_str):
                redacted[key_str] = "<redacted>"
            else:
                redacted[key_str] = redact(item)
        return redacted
    if isinstance(value, list):
        return [redact(item) for item in value]
    return value


def redact_headers(headers: Mapping[str, str]) -> Dict[str, str]:
    return {key: ("<redacted>" if _is_sensitive_key(key) else value) for key, value in headers.items()}


def format_json_for_log(value: Any, *, max_chars: Optional[int] = None) -> str:
    """Pretty-print JSON-ish values safely and truncate long output."""
    if max_chars is None:
        max_chars = int(os.getenv("MOA_LOG_MAX_CHARS", "20000"))
    try:
        text = json.dumps(redact(value), ensure_ascii=False, indent=2, default=str)
    except Exception:
        text = repr(value)
    if max_chars > 0 and len(text) > max_chars:
        return text[:max_chars] + f"... <truncated {len(text) - max_chars} chars>"
    return text


def decode_body_for_log(body: bytes, *, max_chars: Optional[int] = None) -> str:
    """Decode a raw request/response body for logging."""
    if max_chars is None:
        max_chars = int(os.getenv("MOA_LOG_MAX_CHARS", "20000"))
    try:
        text = body.decode("utf-8", errors="replace")
    except Exception:
        text = repr(body)

    # Try to redact JSON bodies.
    stripped = text.strip()
    if stripped.startswith("{") or stripped.startswith("["):
        try:
            parsed = json.loads(text)
            text = format_json_for_log(parsed, max_chars=max_chars)
        except Exception:
            pass

    if max_chars > 0 and len(text) > max_chars:
        return text[:max_chars] + f"... <truncated {len(text) - max_chars} chars>"
    return text
