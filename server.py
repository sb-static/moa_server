"""OpenAI-compatible HTTP server backed by a Mixture-of-Agents router.

Run with:
    uvicorn moa_server.server:app --host 0.0.0.0 --port 8000

Endpoint:
    POST /v1/chat/completions

This server intentionally parses the Chat Completions request body as raw JSON
instead of a strict Pydantic model. That keeps it compatible with OpenAI clients
that send less-common fields such as content arrays, tool_calls, function_call,
parallel_tool_calls, response_format, extra_body, metadata, etc.
"""

from __future__ import annotations

import json
import os
import time
import traceback
from typing import Any, Callable, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse

from .logging_utils import decode_body_for_log, format_json_for_log, get_logger, redact_headers
from .moa import MixtureOfAgents


class ToolRegistry:
    """Simple registry for server-side functions invoked by tool calls."""

    def __init__(self) -> None:
        self._funcs: Dict[str, Callable[[Dict[str, Any]], Any]] = {}

    def register(self, name: str) -> Callable[[Callable[[Dict[str, Any]], Any]], Callable[[Dict[str, Any]], Any]]:
        def decorator(func: Callable[[Dict[str, Any]], Any]) -> Callable[[Dict[str, Any]], Any]:
            self._funcs[name] = func
            return func

        return decorator

    def call(self, name: str, args: Dict[str, Any]) -> Any:
        if name not in self._funcs:
            raise ValueError(f"Unknown tool: {name}")
        return self._funcs[name](args)


tool_registry = ToolRegistry()


@tool_registry.register("echo")
def tool_echo(args: Dict[str, Any]) -> Dict[str, Any]:
    return {"echo": args}


@tool_registry.register("get_current_time")
def tool_get_current_time(args: Dict[str, Any]) -> Dict[str, Any]:
    import datetime

    return {"current_time": datetime.datetime.utcnow().isoformat() + "Z"}


def tool_executor(name: str, arguments: Dict[str, Any]) -> Any:
    return tool_registry.call(name, arguments)


moa_instance = MixtureOfAgents(tool_executor=tool_executor)
app = FastAPI(title="OpenAI-compatible MoA Server")
logger = get_logger()


def _log_request_body(prefix: str, request: Request, body: bytes) -> None:
    logger.error(
        "%s method=%s path=%s client=%s headers=%s body=%s",
        prefix,
        request.method,
        request.url.path,
        request.client.host if request.client else None,
        format_json_for_log(redact_headers(request.headers)),
        decode_body_for_log(body),
    )


class RequestBodyLoggingMiddleware:
    """Pure ASGI request logger that safely replays the request body.

    The previous implementation used FastAPI/Starlette's @app.middleware
    decorator and replaced request._receive. That combination can break
    StreamingResponse because BaseHTTPMiddleware keeps listening for disconnects
    after the response starts and may receive an unexpected extra
    ``http.request`` message. This pure ASGI middleware consumes the body once,
    logs it, and replays it exactly once to FastAPI; any later receive call gets
    ``http.disconnect`` instead of another ``http.request``.
    """

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        method = scope.get("method")
        path = scope.get("path") or ""
        query_string = (scope.get("query_string") or b"").decode("utf-8", "replace")
        client = scope.get("client")
        raw_headers = scope.get("headers") or []
        headers = {
            k.decode("latin-1"): v.decode("latin-1")
            for k, v in raw_headers
        }
        request_id = f"req_{int(time.time() * 1000)}"

        body_parts = []
        disconnected = False
        while True:
            message = await receive()
            msg_type = message.get("type")
            if msg_type == "http.disconnect":
                disconnected = True
                break
            if msg_type != "http.request":
                break
            body_parts.append(message.get("body", b""))
            if not message.get("more_body", False):
                break

        body = b"".join(body_parts)
        should_log_body = path == "/v1/chat/completions" or path.endswith("/chat/completions")

        logger.info(
            "request start id=%s method=%s path=%s query=%s client=%s content_type=%s content_length=%s",
            request_id,
            method,
            path,
            query_string,
            client[0] if client else None,
            headers.get("content-type"),
            headers.get("content-length"),
        )
        if should_log_body:
            logger.debug(
                "request body id=%s headers=%s body=%s",
                request_id,
                format_json_for_log(redact_headers(headers)),
                decode_body_for_log(body),
            )

        replayed = False

        async def replay_receive():
            """Replay the buffered request body once, then wait for real disconnect.

            StreamingResponse calls receive() after response start to detect client
            disconnects. Returning ``http.disconnect`` immediately after replaying
            the buffered body makes Starlette/Uvicorn think the client vanished and
            can produce: "ASGI callable returned without completing response."

            So after the replay, do not synthesize disconnect. Instead, keep
            reading the original ASGI receive channel until a real disconnect is
            observed. If a server/client sends extra ``http.request`` messages
            after the body was already consumed, swallow them rather than exposing
            them to Starlette's disconnect listener.
            """
            nonlocal replayed
            if disconnected and not replayed:
                replayed = True
                return {"type": "http.disconnect"}
            if not replayed:
                replayed = True
                return {"type": "http.request", "body": body, "more_body": False}

            while True:
                message = await receive()
                msg_type = message.get("type")
                if msg_type == "http.disconnect":
                    return message
                if msg_type == "http.request":
                    # Body was already buffered and replayed. Ignore any trailing
                    # request-body messages so StreamingResponse does not see an
                    # unexpected http.request while listening for disconnects.
                    continue
                return message

        status_code = 500

        async def logging_send(message):
            nonlocal status_code
            if message.get("type") == "http.response.start":
                status_code = int(message.get("status", 500))
            await send(message)

        try:
            await self.app(scope, replay_receive, logging_send)
        except Exception:
            logger.error(
                "request exception id=%s method=%s path=%s body=%s\n%s",
                request_id,
                method,
                path,
                decode_body_for_log(body),
                traceback.format_exc(),
            )
            raise

        if status_code >= 400:
            logger.error(
                "request failed id=%s status=%s method=%s path=%s body=%s",
                request_id,
                status_code,
                method,
                path,
                decode_body_for_log(body),
            )
        else:
            logger.info("request done id=%s status=%s", request_id, status_code)


app.add_middleware(RequestBodyLoggingMiddleware)


@app.exception_handler(RequestValidationError)
async def request_validation_exception_handler(request: Request, exc: RequestValidationError):
    body = await request.body()
    logger.error(
        "FASTAPI REQUEST VALIDATION ERROR status=422 path=%s errors=%s body=%s headers=%s",
        request.url.path,
        format_json_for_log(exc.errors()),
        decode_body_for_log(body),
        format_json_for_log(redact_headers(request.headers)),
    )
    return JSONResponse(
        status_code=422,
        content={
            "error": {
                "message": "Request validation failed. See server console logs for raw request body and validation details.",
                "type": "invalid_request_error",
                "param": None,
                "code": None,
                "details": exc.errors(),
            }
        },
    )


@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    body = await request.body()
    logger.error(
        "HTTPException status=%s path=%s detail=%s body=%s",
        exc.status_code,
        request.url.path,
        format_json_for_log(exc.detail),
        decode_body_for_log(body),
    )
    return JSONResponse(status_code=exc.status_code, content=exc.detail if isinstance(exc.detail, dict) else {"detail": exc.detail})


def _openai_error(message: str, *, status_code: int = 400, param: Optional[str] = None) -> HTTPException:
    """Return an OpenAI-shaped error response."""
    return HTTPException(
        status_code=status_code,
        detail={
            "error": {
                "message": message,
                "type": "invalid_request_error",
                "param": param,
                "code": None,
            }
        },
    )


# Strict allowlist of request-body parameters that may be forwarded to
# downstream OpenAI-compatible chat/completions APIs. This intentionally filters
# proxy/framework/private fields such as `litellm_session_id`, request headers,
# trace IDs, auth fields, etc. Those fields can crash the OpenAI Python SDK with
# errors like: AsyncCompletions.create() got an unexpected keyword argument ...
DOWNSTREAM_CHAT_PARAM_ALLOWLIST = {
    # sampling / generation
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
    # structured output / tool calling
    "tools",
    "tool_choice",
    "parallel_tool_calls",
    "response_format",
    "functions",
    "function_call",
    # newer OpenAI-compatible params that some backends accept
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


def _configured_extra_downstream_params() -> set[str]:
    """Optional comma-separated extra body params for specific backends.

    Keep empty by default. Example:
        MOA_ALLOWED_EXTRA_DOWNSTREAM_PARAMS=top_k,min_p
    """
    raw = os.getenv("MOA_ALLOWED_EXTRA_DOWNSTREAM_PARAMS", "")
    return {item.strip() for item in raw.split(",") if item.strip()}


def _downstream_openai_params(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Return sanitized params to pass to downstream OpenAI APIs.

    The public MoA endpoint consumes ``model``, ``messages`` and ``stream``.
    Only known OpenAI Chat Completions body params are forwarded. This prevents
    client/proxy/private fields, headers, and LiteLLM bookkeeping values such as
    ``litellm_session_id`` from being sent as kwargs to the downstream OpenAI
    SDK call.

    To forward backend-specific *body* parameters, explicitly allow them with:
        MOA_ALLOWED_EXTRA_DOWNSTREAM_PARAMS=top_k,min_p

    Header/client kwargs such as ``headers``, ``extra_headers``, ``extra_query``
    and ``timeout`` are intentionally not forwarded from the public request.
    """
    allowed = DOWNSTREAM_CHAT_PARAM_ALLOWLIST | _configured_extra_downstream_params()
    server_only = {"model", "messages", "stream"}

    params: Dict[str, Any] = {}
    dropped: Dict[str, Any] = {}
    for key, value in payload.items():
        if key in server_only:
            continue
        if key in allowed:
            params[key] = value
        else:
            dropped[key] = value

    # Never forward request header/client-control fields from the public payload.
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
        if forbidden in params:
            dropped[forbidden] = params.pop(forbidden, None)

    if dropped:
        logger.warning(
            "dropped non-OpenAI downstream params keys=%s values=%s",
            sorted(dropped.keys()),
            format_json_for_log(dropped),
        )

    return params


def _normalize_tool_choice(tool_choice: Any) -> Any:
    """Accept OpenAI syntax plus shorthand string function names."""
    if tool_choice is None:
        return None
    if isinstance(tool_choice, str):
        if tool_choice in {"auto", "none", "required"}:
            return tool_choice
        return {"type": "function", "function": {"name": tool_choice}}
    return tool_choice


@app.get("/v1/models")
async def list_models() -> Dict[str, Any]:
    names = sorted({*moa_instance.reference_model_names, moa_instance.aggregator_model_name})
    return {
        "object": "list",
        "data": [
            {"id": name, "object": "model", "owned_by": "moa-downstream"}
            for name in names
        ],
    }


@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    try:
        payload = await request.json()
    except Exception as exc:
        raise _openai_error(f"Request body is not valid JSON: {exc}", param="body") from exc

    logger.debug("parsed payload=%s", format_json_for_log(payload))

    if not isinstance(payload, dict):
        raise _openai_error("Request body must be a JSON object.", param="body")

    messages = payload.get("messages")
    if not isinstance(messages, list):
        raise _openai_error("'messages' is required and must be an array.", param="messages")

    # Keep messages as raw dictionaries so OpenAI-compatible message variants are
    # accepted instead of rejected by local validation.
    for idx, message in enumerate(messages):
        if not isinstance(message, dict):
            raise _openai_error(f"messages[{idx}] must be an object.", param=f"messages[{idx}]")
        if not isinstance(message.get("role"), str):
            raise _openai_error(f"messages[{idx}].role is required and must be a string.", param=f"messages[{idx}].role")

    temperature = payload.get("temperature", 0.7)
    max_tokens = payload.get("max_tokens", 512)
    stream = bool(payload.get("stream", False))
    tools = payload.get("tools")
    tool_choice = _normalize_tool_choice(payload.get("tool_choice"))
    openai_params = _downstream_openai_params(payload)
    if tool_choice is not None:
        openai_params["tool_choice"] = tool_choice

    logger.info(
        "chat request parsed stream=%s messages=%s tools=%s tool_choice=%s downstream_params=%s",
        stream,
        len(messages),
        len(tools) if isinstance(tools, list) else None,
        format_json_for_log(tool_choice),
        format_json_for_log(openai_params),
    )

    try:
        if stream:
            async def event_generator():
                async for chunk in moa_instance.chat_stream(
                    messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    tools=tools,
                    tool_choice=tool_choice,
                    openai_params=openai_params,
                ):
                    yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
                yield "data: [DONE]\n\n"

            return StreamingResponse(event_generator(), media_type="text/event-stream")

        result = await moa_instance.chat(
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            tools=tools,
            tool_choice=tool_choice,
            openai_params=openai_params,
        )
        return JSONResponse(result)
    except HTTPException:
        raise
    except Exception as exc:
        logger.error("chat completion failed: %s\n%s", exc, traceback.format_exc())
        raise HTTPException(
            status_code=500,
            detail={
                "error": {
                    "message": str(exc),
                    "type": "server_error",
                    "param": None,
                    "code": None,
                }
            },
        ) from exc
