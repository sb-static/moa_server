"""
OpenAI-compatible downstream model client for the Mixture-of-Agents server.

There is no local ``transformers`` or ``torch`` inference path in this module.
Every reference-model and aggregator call is routed to an OpenAI-compatible
Chat Completions API using the ``openai`` Python SDK.

Environment variables:
    OPENAI_API_KEY / MOA_OPENAI_API_KEY
        API key for the downstream OpenAI-compatible API. For servers such as
        vLLM or llama.cpp that ignore authentication, this can be any non-empty
        value; when omitted, ``EMPTY`` is used.

    OPENAI_BASE_URL / OPENAI_API_BASE / MOA_OPENAI_BASE_URL
        Base URL for the downstream API, for example ``http://localhost:8001/v1``
        for vLLM or ``https://api.openai.com/v1`` for OpenAI.

    MOA_MODEL_<SANITIZED_MODEL_NAME>_API_KEY
    MOA_MODEL_<SANITIZED_MODEL_NAME>_BASE_URL
        Optional per-model overrides. Non-alphanumeric characters in the model
        name are converted to underscores and upper-cased. For example the
        model ``Qwen3.4-4B`` uses ``MOA_MODEL_QWEN3_4_4B_BASE_URL``.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Any, AsyncIterator, Dict, List, Optional

from .logging_utils import format_json_for_log, get_logger

try:  # Keep import lazy-friendly for environments before requirements install.
    from openai import AsyncOpenAI  # type: ignore
except Exception:  # pragma: no cover - exercised only when dependency is missing.
    AsyncOpenAI = None  # type: ignore


@dataclass
class Completion:
    """Minimal OpenAI-style assistant completion."""

    content: Optional[str] = ""
    role: str = "assistant"
    tool_calls: Optional[List[Dict[str, Any]]] = None
    finish_reason: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        message: Dict[str, Any] = {"role": self.role, "content": self.content or ""}
        if self.tool_calls:
            # OpenAI Chat Completions returns content=null on assistant messages
            # whose purpose is to request tool execution. Returning final plain
            # text here breaks OpenAI-compatible client tool loops.
            message["content"] = self.content if self.content else None
            message["tool_calls"] = self.tool_calls
        return message


def _get(obj: Any, key: str, default: Any = None) -> Any:
    """Read a field from either a dict-like object or an SDK object."""
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _model_env_slug(model_name: str) -> str:
    """Return the environment-variable slug for a model name."""
    return re.sub(r"[^A-Za-z0-9]+", "_", model_name).strip("_").upper()


def _resolve_api_key(model_name: str) -> str:
    slug = _model_env_slug(model_name)
    return (
        os.getenv(f"MOA_MODEL_{slug}_API_KEY")
        or os.getenv("MOA_OPENAI_API_KEY")
        or os.getenv("OPENAI_API_KEY")
        or "EMPTY"
    )


def _resolve_base_url(model_name: str) -> Optional[str]:
    slug = _model_env_slug(model_name)
    return (
        os.getenv(f"MOA_MODEL_{slug}_BASE_URL")
        or os.getenv("MOA_OPENAI_BASE_URL")
        or os.getenv("OPENAI_BASE_URL")
        or os.getenv("OPENAI_API_BASE")
        or None
    )


def _normalize_tool_choice(tool_choice: Optional[Any]) -> Optional[Any]:
    """Normalize common tool_choice forms to OpenAI Chat Completions syntax."""
    if tool_choice is None:
        return None
    if isinstance(tool_choice, dict):
        return tool_choice
    if isinstance(tool_choice, str):
        if tool_choice in {"auto", "none", "required"}:
            return tool_choice
        return {"type": "function", "function": {"name": tool_choice}}
    return tool_choice


def _normalize_tool_calls(raw_tool_calls: Any) -> Optional[List[Dict[str, Any]]]:
    """Convert SDK tool-call objects to JSON-serializable dictionaries."""
    if not raw_tool_calls:
        return None

    normalized: List[Dict[str, Any]] = []
    for call in raw_tool_calls:
        function = _get(call, "function", {})
        normalized.append(
            {
                "id": _get(call, "id", ""),
                "type": _get(call, "type", "function") or "function",
                "function": {
                    "name": _get(function, "name", ""),
                    "arguments": _get(function, "arguments", "{}") or "{}",
                },
            }
        )
    return normalized


def _normalize_stream_tool_call_deltas(raw_tool_calls: Any) -> Optional[List[Dict[str, Any]]]:
    """Convert streaming SDK tool-call delta objects to JSON-serializable dicts.

    Streaming tool calls are delivered incrementally. Unlike full tool calls,
    a delta may contain only a partial ``function.arguments`` string, and only
    the first delta usually contains ``id`` / ``type`` / ``function.name``. The
    proxy forwards those partial deltas to the client instead of assembling them
    server-side.
    """
    if not raw_tool_calls:
        return None

    normalized: List[Dict[str, Any]] = []
    for call in raw_tool_calls:
        item: Dict[str, Any] = {}

        index = _get(call, "index")
        if index is not None:
            item["index"] = index

        call_id = _get(call, "id")
        if call_id is not None:
            item["id"] = call_id

        call_type = _get(call, "type")
        if call_type is not None:
            item["type"] = call_type

        function = _get(call, "function")
        if function is not None:
            function_delta: Dict[str, Any] = {}
            name = _get(function, "name")
            arguments = _get(function, "arguments")
            if name is not None:
                function_delta["name"] = name
            if arguments is not None:
                function_delta["arguments"] = arguments
            if function_delta:
                item["function"] = function_delta

        if item:
            normalized.append(item)

    return normalized or None


class OpenAIChatModel:
    """A chat model backed exclusively by an OpenAI-compatible API."""

    RESERVED_KWARGS = {"model", "messages", "stream", "tools", "tool_choice"}

    # Defense in depth: server.py already filters public payload fields, but the
    # model client also sanitizes kwargs immediately before calling the OpenAI SDK.
    # This prevents unexpected kwargs like litellm_session_id from reaching
    # AsyncCompletions.create().
    ALLOWED_CHAT_KWARGS = {
        "temperature",
        "top_p",
        "n",
        "stop",
        "max_tokens",
        "max_completion_tokens",
        "presence_penalty",
        "frequency_penalty",
        "logit_bias",
        "logprobs",
        "top_logprobs",
        "seed",
        "user",
        "tools",
        "tool_choice",
        "parallel_tool_calls",
        "response_format",
        "functions",
        "function_call",
        "reasoning_effort",
        "verbosity",
        "prediction",
        "modalities",
        "audio",
        "metadata",
        "store",
        "service_tier",
        "stream_options",
    }

    @classmethod
    def _configured_extra_downstream_params(cls) -> set[str]:
        raw = os.getenv("MOA_ALLOWED_EXTRA_DOWNSTREAM_PARAMS", "")
        return {item.strip() for item in raw.split(",") if item.strip()}

    @classmethod
    def _sanitize_openai_kwargs(cls, kwargs: Dict[str, Any], *, stream: bool) -> Dict[str, Any]:
        allowed = cls.ALLOWED_CHAT_KWARGS | cls._configured_extra_downstream_params()
        # Core required kwargs are always allowed.
        allowed = allowed | {"model", "messages", "stream"}

        sanitized: Dict[str, Any] = {}
        dropped: Dict[str, Any] = {}
        for key, value in kwargs.items():
            if key in allowed:
                sanitized[key] = value
            else:
                dropped[key] = value

        # Never pass public-request header/client-control kwargs downstream.
        for forbidden in (
            "headers",
            "extra_headers",
            "extra_query",
            "timeout",
            "api_key",
            "base_url",
            "organization",
            "project",
        ):
            if forbidden in sanitized:
                dropped[forbidden] = sanitized.pop(forbidden, None)

        if not stream:
            # stream_options is only valid/meaningful for a streaming downstream
            # call. Reference calls and non-streaming aggregation must not get it.
            if "stream_options" in sanitized:
                dropped["stream_options"] = sanitized.pop("stream_options", None)

        if dropped:
            get_logger().warning(
                "sanitized downstream kwargs dropped keys=%s values=%s",
                sorted(dropped.keys()),
                format_json_for_log(dropped),
            )

        return sanitized

    def __init__(self, model_name: str) -> None:
        if AsyncOpenAI is None:
            raise ImportError(
                "The 'openai' package is required. Install dependencies with: "
                "pip install -r moa_server/requirements.txt"
            )

        self.model_name = model_name
        self.base_url = _resolve_base_url(model_name)
        self.api_key = _resolve_api_key(model_name)
        self.client = AsyncOpenAI(api_key=self.api_key, base_url=self.base_url)
        self.logger = get_logger()
        self.logger.info("downstream model configured model=%s base_url=%s", self.model_name, self.base_url or "OpenAI default")

    @staticmethod
    def _clean_messages(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Keep only fields accepted by OpenAI-compatible chat APIs."""
        allowed = {"role", "content", "name", "tool_call_id", "tool_calls"}
        cleaned: List[Dict[str, Any]] = []
        for message in messages:
            cleaned_message = {k: v for k, v in message.items() if k in allowed and v is not None}
            # Some providers reject a missing content field. Tool-call assistant
            # messages may legitimately have content=None; use empty string for
            # broad compatibility.
            if "content" not in cleaned_message and cleaned_message.get("role") != "tool":
                cleaned_message["content"] = ""
            cleaned.append(cleaned_message)
        return cleaned

    @classmethod
    def _merge_kwargs(
        cls,
        *,
        messages: List[Dict[str, Any]],
        max_tokens: int,
        temperature: float,
        tools: Optional[List[Dict[str, Any]]],
        tool_choice: Optional[Any],
        openai_params: Optional[Dict[str, Any]],
        stream: bool,
        model_name: str,
    ) -> Dict[str, Any]:
        """Build downstream OpenAI kwargs while preserving caller params.

        ``openai_params`` is the request body minus server-only fields. This lets
        top_p, penalties, stop, response_format, seed, user, extra_body, etc. pass
        through to every downstream reference and aggregator call. Core fields are
        set explicitly so callers cannot accidentally override model/messages.
        """
        kwargs: Dict[str, Any] = dict(openai_params or {})
        for key in cls.RESERVED_KWARGS:
            kwargs.pop(key, None)

        kwargs.update(
            {
                "model": model_name,
                "messages": cls._clean_messages(messages),
                "max_tokens": max_tokens,
                "temperature": temperature,
            }
        )
        if stream:
            kwargs["stream"] = True
        else:
            # Public MoA streaming is implemented by the proxy after a completed
            # aggregate response is produced. Downstream calls that use
            # stream=False must not receive stream_options either; several
            # OpenAI-compatible backends reject or mis-handle stream_options
            # without stream=True.
            kwargs.pop("stream_options", None)
        if tools:
            kwargs["tools"] = tools
        normalized_tool_choice = _normalize_tool_choice(tool_choice)
        if normalized_tool_choice is not None:
            kwargs["tool_choice"] = normalized_tool_choice

        return cls._sanitize_openai_kwargs(kwargs, stream=stream)

    async def generate(
        self,
        messages: List[Dict[str, Any]],
        *,
        max_tokens: int = 512,
        temperature: float = 0.7,
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Optional[Any] = None,
        openai_params: Optional[Dict[str, Any]] = None,
    ) -> Completion:
        """Call the downstream OpenAI-compatible Chat Completions API."""
        kwargs = self._merge_kwargs(
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            tools=tools,
            tool_choice=tool_choice,
            openai_params=openai_params,
            stream=False,
            model_name=self.model_name,
        )

        self.logger.debug(
            "downstream request model=%s base_url=%s stream=false kwargs=%s",
            self.model_name,
            self.base_url or "OpenAI default",
            format_json_for_log(kwargs),
        )
        try:
            response = await self.client.chat.completions.create(**kwargs)
        except Exception as exc:
            self.logger.error(
                "downstream request failed model=%s base_url=%s kwargs=%s error=%s",
                self.model_name,
                self.base_url or "OpenAI default",
                format_json_for_log(kwargs),
                exc,
            )
            base = self.base_url or "OpenAI default base URL"
            raise RuntimeError(
                f"Downstream OpenAI-compatible API call failed for model "
                f"'{self.model_name}' at '{base}': {exc}"
            ) from exc

        self.logger.debug("downstream raw response model=%s response=%s", self.model_name, format_json_for_log(response.model_dump() if hasattr(response, "model_dump") else response))

        choice = response.choices[0]
        message = choice.message
        tool_calls = _normalize_tool_calls(_get(message, "tool_calls"))
        content = _get(message, "content", "") or ""
        self.logger.info(
            "downstream response model=%s finish_reason=%s content_len=%s tool_calls=%s",
            self.model_name,
            _get(choice, "finish_reason"),
            len(content),
            len(tool_calls or []),
        )
        return Completion(
            content=content.strip(),
            role=_get(message, "role", "assistant") or "assistant",
            tool_calls=tool_calls,
            finish_reason=_get(choice, "finish_reason"),
        )

    async def generate_stream(
        self,
        messages: List[Dict[str, Any]],
        *,
        max_tokens: int = 512,
        temperature: float = 0.7,
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Optional[Any] = None,
        openai_params: Optional[Dict[str, Any]] = None,
    ) -> AsyncIterator[str]:
        """Stream text deltas from the downstream OpenAI-compatible API."""
        kwargs = self._merge_kwargs(
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            tools=tools,
            tool_choice=tool_choice,
            openai_params=openai_params,
            stream=True,
            model_name=self.model_name,
        )

        self.logger.debug(
            "downstream stream request model=%s base_url=%s kwargs=%s",
            self.model_name,
            self.base_url or "OpenAI default",
            format_json_for_log(kwargs),
        )
        try:
            stream = await self.client.chat.completions.create(**kwargs)
            async for chunk in stream:
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta
                content = _get(delta, "content")
                if content:
                    yield content
        except Exception as exc:
            base = self.base_url or "OpenAI default base URL"
            self.logger.error(
                "downstream stream request failed model=%s base_url=%s kwargs=%s error=%s",
                self.model_name,
                self.base_url or "OpenAI default",
                format_json_for_log(kwargs),
                exc,
            )
            raise RuntimeError(
                f"Downstream OpenAI-compatible streaming call failed for model "
                f"'{self.model_name}' at '{base}': {exc}"
            ) from exc

    async def stream_chat(
        self,
        messages: List[Dict[str, Any]],
        *,
        max_tokens: int = 512,
        temperature: float = 0.7,
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Optional[Any] = None,
        openai_params: Optional[Dict[str, Any]] = None,
    ) -> AsyncIterator[Dict[str, Any]]:
        """Stream normalized OpenAI Chat Completion deltas from downstream.

        This preserves both text deltas and native streaming ``tool_calls``
        deltas. It is used only for the final aggregator call; reference-model
        calls stay non-streaming even when the public MoA request uses
        ``stream: true``.
        """
        kwargs = self._merge_kwargs(
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            tools=tools,
            tool_choice=tool_choice,
            openai_params=openai_params,
            stream=True,
            model_name=self.model_name,
        )

        self.logger.debug(
            "downstream aggregator stream request model=%s base_url=%s kwargs=%s",
            self.model_name,
            self.base_url or "OpenAI default",
            format_json_for_log(kwargs),
        )
        try:
            stream = await self.client.chat.completions.create(**kwargs)
            async for chunk in stream:
                if not chunk.choices:
                    continue

                choice = chunk.choices[0]
                delta_obj = choice.delta
                delta: Dict[str, Any] = {}

                role = _get(delta_obj, "role")
                if role is not None:
                    delta["role"] = role

                content = _get(delta_obj, "content")
                if content is not None:
                    delta["content"] = content

                tool_calls = _normalize_stream_tool_call_deltas(
                    _get(delta_obj, "tool_calls")
                )
                if tool_calls:
                    delta["tool_calls"] = tool_calls

                yield {
                    "delta": delta,
                    "finish_reason": _get(choice, "finish_reason"),
                }
        except Exception as exc:
            base = self.base_url or "OpenAI default base URL"
            self.logger.error(
                "downstream aggregator stream request failed model=%s base_url=%s kwargs=%s error=%s",
                self.model_name,
                self.base_url or "OpenAI default",
                format_json_for_log(kwargs),
                exc,
            )
            raise RuntimeError(
                f"Downstream OpenAI-compatible streaming call failed for model "
                f"'{self.model_name}' at '{base}': {exc}"
            ) from exc


__all__ = ["OpenAIChatModel", "Completion"]
