"""
Mixture-of-Agents orchestration backed by OpenAI-compatible downstream APIs.

The :class:`MixtureOfAgents` class coordinates multiple reference models and
aggregates their outputs with a separate aggregator model. All model calls are
performed through OpenAI-compatible Chat Completions APIs; there is no local
``transformers`` inference path.

Tool-call flow:

1. Every reference model receives the same OpenAI request parameters that the
   public endpoint received, including ``tools`` and ``tool_choice``.
2. If a reference model proposes tool calls, those tool calls are serialized and
   injected into the aggregator context together with the model's text output.
3. The aggregator receives the same OpenAI parameters too, so it can make the
   final tool-call decision using the original tool schema.
4. If the aggregator emits tool calls, the public API returns those tool calls
   to the client with ``finish_reason='tool_calls'`` by default, matching
   OpenAI Chat Completions semantics. Set ``MOA_AUTO_EXECUTE_TOOLS=1`` only if
   you explicitly want the server to execute aggregator tool calls internally
   and return the final text answer in the same request.
"""

from __future__ import annotations

import asyncio
import json
import os
import time
import uuid
from dataclasses import dataclass
from typing import Any, AsyncIterator, Callable, Dict, List, Optional

from .config import (
    DEFAULT_AGGREGATOR_MODEL,
    DEFAULT_MAX_TOKENS,
    DEFAULT_REFERENCE_MODELS,
    DEFAULT_TEMPERATURE,
)
from .models import Completion, OpenAIChatModel
from .logging_utils import format_json_for_log, get_logger


@dataclass
class ReferenceResult:
    """Output returned by a reference model for aggregation."""

    model: str
    content: str = ""
    tool_calls: Optional[List[Dict[str, Any]]] = None
    finish_reason: Optional[str] = None

    def to_aggregation_dict(self) -> Dict[str, Any]:
        data: Dict[str, Any] = {
            "model": self.model,
            "content": self.content,
            "finish_reason": self.finish_reason,
        }
        if self.tool_calls:
            data["tool_calls"] = self.tool_calls
        return data


class MixtureOfAgents:
    """Orchestrates reference models and aggregates their responses."""

    def __init__(
        self,
        reference_models: Optional[List[str]] = None,
        aggregator_model: Optional[str] = None,
        tool_executor: Optional[Callable[[str, Dict[str, Any]], Any]] = None,
        auto_execute_tools: Optional[bool] = None,
    ) -> None:
        """
        Args:
            reference_models: Model names to call as reference agents through an
                OpenAI-compatible API.
            aggregator_model: Model name used for the final aggregate answer.
            tool_executor: Optional callable used to execute requested tools.
                It receives ``(tool_name, arguments_dict)`` and should return a
                JSON-serializable result.
            auto_execute_tools: When ``False`` (default), the public API behaves
                like OpenAI Chat Completions and returns the aggregator's
                ``tool_calls`` to the client with ``finish_reason='tool_calls'``.
                The client should execute tools and send follow-up ``tool``
                messages. When ``True``, the server executes aggregator tool
                calls internally and returns the final text answer. This can also
                be enabled with ``MOA_AUTO_EXECUTE_TOOLS=1``.
        """
        self.reference_model_names = reference_models or list(DEFAULT_REFERENCE_MODELS)
        self.aggregator_model_name = aggregator_model or DEFAULT_AGGREGATOR_MODEL
        self._reference_models: Dict[str, OpenAIChatModel] = {}
        self._aggregator_model: Optional[OpenAIChatModel] = None
        self.tool_executor = tool_executor
        self.logger = get_logger()
        if auto_execute_tools is None:
            auto_execute_tools = os.getenv("MOA_AUTO_EXECUTE_TOOLS", "0").lower() in {
                "1",
                "true",
                "yes",
                "on",
            }
        self.auto_execute_tools = auto_execute_tools

        # Total number of attempts for the final aggregation call when the
        # downstream aggregator returns an empty assistant message. Empty means
        # no text content and no native tool_calls. Default is 2 as requested.
        try:
            self.max_aggregation_attempts = max(
                1, int(os.getenv("MOA_MAX_AGGREGATION_ATTEMPTS", "2"))
            )
        except ValueError:
            self.max_aggregation_attempts = 2

    async def _get_model(self, name: str) -> OpenAIChatModel:
        if name not in self._reference_models:
            self._reference_models[name] = OpenAIChatModel(name)
        return self._reference_models[name]

    async def _get_aggregator(self) -> OpenAIChatModel:
        if self._aggregator_model is None:
            self._aggregator_model = OpenAIChatModel(self.aggregator_model_name)
        return self._aggregator_model

    async def _run_reference(
        self,
        model_name: str,
        messages: List[Dict[str, Any]],
        temperature: float,
        max_tokens: int,
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Optional[Any] = None,
        openai_params: Optional[Dict[str, Any]] = None,
    ) -> ReferenceResult:
        """Run one reference model with the same params as the input request."""
        model = await self._get_model(model_name)
        completion = await model.generate(
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            tools=tools,
            tool_choice=tool_choice,
            openai_params=openai_params,
        )
        return ReferenceResult(
            model=model_name,
            content=completion.content,
            tool_calls=completion.tool_calls,
            finish_reason=completion.finish_reason,
        )

    def _inject_references(
        self,
        messages: List[Dict[str, Any]],
        references: List[ReferenceResult],
    ) -> List[Dict[str, Any]]:
        """Inject reference outputs without changing chat role ordering.

        This intentionally follows the older, function-calling-friendly pattern:

        * preserve the caller's original message list and role order;
        * append aggregation instructions/reference outputs to the existing first
          system message, or prepend one if the caller did not provide a system
          message;
        * keep the latest user message as the active user prompt, but append an
          explicit ``Original user request`` block to it so the aggregator has the
          source request in the role most tool-calling models pay attention to
          when deciding whether to emit ``tool_calls``.

        In other words, we do **not** build ``[aggregation_system,
        *original_messages]`` anymore. Some OpenAI-compatible backends and local
        tool-call templates are sensitive to additional leading system messages or
        multiple system messages, and that can degrade native tool calling.
        """
        new_messages: List[Dict[str, Any]] = [msg.copy() for msg in messages]
        serialized_references = [ref.to_aggregation_dict() for ref in references]
        original_request = self._latest_user_request_text(messages)

        system_text = (
            "You are the aggregator in a Mixture-of-Agents system.\n\n"
            "Authoritative task source: use the active user prompt in this same "
            "request as the task. The latest user prompt has also been adjusted "
            "with an explicit 'Original user request' block. Do not answer a "
            "different question and do not treat reference outputs as the task.\n\n"
            "Reference outputs: responses from the reference models are candidate "
            "answers/proposals only. Critically evaluate them because some may be "
            "incomplete, biased, incorrectly formatted, or wrong. Synthesize them "
            "into one high-quality final answer that satisfies the original "
            "conversation. Do not merely concatenate them.\n\n"
            "Important tool-call rule: reference models may have proposed tool_calls. "
            "Those tool_calls are serialized below exactly as they were returned by "
            "the downstream OpenAI-compatible APIs. Treat them as proposals/evidence "
            "only. If a tool should actually be called, emit your own "
            "OpenAI-compatible tool_calls using the tool schema supplied in this "
            "request. Do not invent a tool result.\n\n"
            "Serialized reference outputs and tool-call proposals:\n"
            f"{json.dumps(serialized_references, ensure_ascii=False, indent=2)}"
        )

        if new_messages and new_messages[0].get("role") == "system":
            new_messages[0] = new_messages[0].copy()
            new_messages[0]["content"] = (
                f"{new_messages[0].get('content', '')}\n\n{system_text}"
            )
        else:
            new_messages.insert(0, {"role": "system", "content": system_text})

        if original_request:
            self._append_original_request_to_latest_user(new_messages, original_request)

        return new_messages

    @staticmethod
    def _message_content_to_text(content: Any) -> str:
        """Best-effort stringify OpenAI message content for aggregation prompts."""
        if content is None:
            return ""
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts: List[str] = []
            for item in content:
                if isinstance(item, dict):
                    if item.get("type") == "text" and isinstance(item.get("text"), str):
                        parts.append(item["text"])
                    else:
                        parts.append(json.dumps(item, ensure_ascii=False))
                else:
                    parts.append(str(item))
            return "\n".join(part for part in parts if part)
        return json.dumps(content, ensure_ascii=False)

    def _latest_user_request_text(self, messages: List[Dict[str, Any]]) -> str:
        """Return the most recent user message content as text."""
        for msg in reversed(messages):
            if msg.get("role") == "user":
                return self._message_content_to_text(msg.get("content")).strip()
        return ""

    def _append_original_request_to_latest_user(
        self,
        messages: List[Dict[str, Any]],
        original_request: str,
    ) -> None:
        """Append an explicit original-request block to the latest user message.

        This keeps the active prompt in the user role, which is important for
        native tool calling on many OpenAI-compatible backends.
        """
        block = (
            "\n\n---\n"
            "MoA aggregation note: The following is the original user request and "
            "is authoritative. Reference model outputs are only candidate answers.\n"
            f"Original user request:\n{original_request}"
        )
        for idx in range(len(messages) - 1, -1, -1):
            if messages[idx].get("role") != "user":
                continue

            msg = messages[idx].copy()
            content = msg.get("content")
            if isinstance(content, str) or content is None:
                msg["content"] = f"{content or ''}{block}"
            elif isinstance(content, list):
                msg["content"] = content + [{"type": "text", "text": block}]
            else:
                msg["content"] = f"{self._message_content_to_text(content)}{block}"
            messages[idx] = msg
            return

    @staticmethod
    def _response_format_instruction(response_format: Optional[Dict[str, Any]]) -> Optional[str]:
        """Build a system instruction that reinforces response_format.

        OpenAI-compatible servers usually enforce ``response_format`` at the
        protocol level, but some local backends only partially honor it. Adding a
        system instruction makes the requirement explicit for the aggregator and
        also satisfies APIs that require the prompt to mention JSON when
        ``response_format={"type":"json_object"}`` is used.
        """
        if not response_format:
            return None

        fmt_type = response_format.get("type")
        if fmt_type == "json_schema":
            return (
                "Response format enforcement: your final aggregated answer MUST "
                "strictly follow the supplied response_format JSON schema. Return "
                "only valid JSON that conforms to this schema. Do not wrap it in "
                "Markdown. response_format:\n"
                f"{json.dumps(response_format, ensure_ascii=False, indent=2)}"
            )
        if fmt_type == "json_object":
            return (
                "Response format enforcement: your final aggregated answer MUST "
                "be a valid non-empty JSON object. Return only JSON. Do not wrap "
                "it in Markdown."
            )
        return (
            "Response format enforcement: honor this response_format exactly for "
            "the final aggregated answer. response_format:\n"
            f"{json.dumps(response_format, ensure_ascii=False, indent=2)}"
        )

    def _inject_response_format_instruction(
        self,
        messages: List[Dict[str, Any]],
        response_format: Optional[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """Return a message list with an aggregator-only response-format prompt."""
        instruction = self._response_format_instruction(response_format)
        if not instruction:
            return messages

        new_messages = [msg.copy() for msg in messages]
        if new_messages and new_messages[0].get("role") == "system":
            new_messages[0]["content"] = (
                f"{new_messages[0].get('content', '')}\n\n{instruction}"
            )
        else:
            new_messages.insert(0, {"role": "system", "content": instruction})
        return new_messages

    @staticmethod
    def _has_non_empty_assistant_output(completion: Completion) -> bool:
        """Return True if the aggregator produced text or native tool calls."""
        if completion.tool_calls:
            return True
        return bool((completion.content or "").strip())

    def _messages_for_empty_retry(self, messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Add a retry instruction after an empty aggregator response."""
        retry_instruction = (
            "The previous aggregator generation returned an empty assistant message. "
            "Regenerate now and produce a non-empty final response. If a tool should "
            "be called, emit OpenAI-compatible tool_calls. If response_format is set, "
            "return a valid non-empty response matching that response_format."
        )
        retry_messages = [msg.copy() for msg in messages]
        if retry_messages and retry_messages[0].get("role") == "system":
            retry_messages[0]["content"] = (
                f"{retry_messages[0].get('content', '')}\n\n{retry_instruction}"
            )
        else:
            retry_messages.insert(0, {"role": "system", "content": retry_instruction})
        return retry_messages

    async def _generate_aggregated_with_retries(
        self,
        aggregator: OpenAIChatModel,
        messages: List[Dict[str, Any]],
        *,
        temperature: float,
        max_tokens: int,
        tools: Optional[List[Dict[str, Any]]],
        tool_choice: Optional[Any],
        openai_params: Optional[Dict[str, Any]],
        phase: str,
    ) -> Completion:
        """Generate with the aggregator, retrying once on an empty response.

        ``MOA_MAX_AGGREGATION_ATTEMPTS`` controls total attempts and defaults to
        2. A tool-call response is non-empty even when content is null, matching
        OpenAI Chat Completions semantics.
        """
        attempt_messages = messages
        last_completion: Optional[Completion] = None
        for attempt in range(1, self.max_aggregation_attempts + 1):
            self.logger.info(
                "aggregator generation attempt phase=%s attempt=%s/%s response_format=%s tool_choice=%s",
                phase,
                attempt,
                self.max_aggregation_attempts,
                format_json_for_log((openai_params or {}).get("response_format")),
                format_json_for_log(tool_choice),
            )
            completion = await aggregator.generate(
                attempt_messages,
                temperature=temperature,
                max_tokens=max_tokens,
                tools=tools,
                tool_choice=tool_choice,
                openai_params=openai_params,
            )
            last_completion = completion

            legacy_tool_calls = self._parse_json_tool_calls(completion.content or "")
            content_len = len((completion.content or "").strip())
            tool_call_count = len(completion.tool_calls or legacy_tool_calls or [])
            is_empty = not self._has_non_empty_assistant_output(completion) and not legacy_tool_calls
            self.logger.info(
                "aggregator feedback check phase=%s attempt=%s/%s finish_reason=%s content_len=%s tool_calls=%s empty=%s",
                phase,
                attempt,
                self.max_aggregation_attempts,
                completion.finish_reason,
                content_len,
                tool_call_count,
                is_empty,
            )
            self.logger.debug(
                "aggregator feedback raw phase=%s attempt=%s message=%s",
                phase,
                attempt,
                format_json_for_log(completion.to_dict()),
            )
            if not is_empty:
                return completion

            self.logger.warning(
                "empty aggregator response detected phase=%s attempt=%s/%s finish_reason=%s; retrying=%s",
                phase,
                attempt,
                self.max_aggregation_attempts,
                completion.finish_reason,
                attempt < self.max_aggregation_attempts,
            )
            if attempt < self.max_aggregation_attempts:
                attempt_messages = self._messages_for_empty_retry(messages)

        return last_completion or Completion(content="", finish_reason="stop")

    def _parse_json_tool_calls(self, text: str) -> Optional[List[Dict[str, Any]]]:
        """Parse legacy JSON-encoded tool calls from plain text, if present."""
        text = (text or "").strip()
        if not text:
            return None
        if text.startswith("```json") and text.endswith("```"):
            text = text[len("```json") : -3].strip()
        elif text.startswith("```") and text.endswith("```"):
            text = text[3:-3].strip()

        try:
            data = json.loads(text)
        except Exception:
            return None

        tool_calls = data.get("tool_calls")
        return tool_calls if isinstance(tool_calls, list) else None

    @staticmethod
    def _tool_name_and_args(call: Dict[str, Any]) -> tuple[str, Dict[str, Any]]:
        """Extract a tool name and arguments from OpenAI or flat tool-call forms."""
        function = call.get("function") or {}
        name = call.get("name") or function.get("name")
        if not name:
            raise ValueError(f"Tool call missing function name: {call}")

        raw_arguments = call.get("arguments", function.get("arguments", {}))
        if isinstance(raw_arguments, str):
            raw_arguments = raw_arguments.strip() or "{}"
            try:
                arguments = json.loads(raw_arguments)
            except Exception:
                arguments = {"_raw_arguments": raw_arguments}
        elif isinstance(raw_arguments, dict):
            arguments = raw_arguments
        else:
            arguments = {"value": raw_arguments}
        return name, arguments

    async def _execute_tools(self, tool_calls: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Execute tool calls and return OpenAI-compatible tool result messages."""
        results: List[Dict[str, Any]] = []
        if not self.tool_executor:
            return results

        for call in tool_calls:
            tool_call_id = call.get("id") or f"call_{uuid.uuid4().hex}"
            try:
                name, arguments = self._tool_name_and_args(call)
                result = await asyncio.to_thread(self.tool_executor, name, arguments)
                content = json.dumps(result, ensure_ascii=False)
            except Exception as exc:
                content = json.dumps({"error": str(exc)}, ensure_ascii=False)

            results.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call_id,
                    "content": content,
                }
            )
        return results

    async def chat(
        self,
        messages: List[Dict[str, Any]],
        *,
        temperature: float = DEFAULT_TEMPERATURE,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Optional[Any] = None,
        openai_params: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Generate a non-streaming OpenAI-compatible chat completion.

        For public ``stream: false`` requests, the final aggregator feedback is
        explicitly checked before returning. If the aggregator returns an empty
        assistant message (no text content and no native or legacy tool calls),
        it is regenerated up to ``MOA_MAX_AGGREGATION_ATTEMPTS`` total attempts
        before the final response is returned.
        """
        references = await asyncio.gather(
            *[
                self._run_reference(
                    name,
                    messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    tools=tools,
                    tool_choice=tool_choice,
                    openai_params=openai_params,
                )
                for name in self.reference_model_names
            ]
        )

        response_format = (openai_params or {}).get("response_format")
        agg_messages = self._inject_references(messages, references)
        agg_messages = self._inject_response_format_instruction(agg_messages, response_format)
        self.logger.info(
            "aggregation context built style=inline_system_plus_adjusted_user_prompt original_messages=%s reference_outputs=%s aggregator_messages=%s first_original_role=%s",
            len(messages),
            len(references),
            len(agg_messages),
            messages[0].get("role") if messages else None,
        )
        self.logger.debug(
            "aggregation messages=%s",
            format_json_for_log(agg_messages),
        )
        aggregator = await self._get_aggregator()
        agg_completion: Completion = await self._generate_aggregated_with_retries(
            aggregator,
            agg_messages,
            temperature=temperature,
            max_tokens=max_tokens,
            tools=tools,
            tool_choice=tool_choice,
            openai_params=openai_params,
            phase="initial",
        )

        tool_calls = agg_completion.tool_calls or self._parse_json_tool_calls(agg_completion.content)
        finish_reason = agg_completion.finish_reason or "stop"

        if tool_calls:
            agg_completion.tool_calls = tool_calls

        if tool_calls and self.tool_executor and self.auto_execute_tools:
            # Add the aggregator's tool-call message, append tool outputs, then ask
            # the aggregator for the final natural-language answer. Preserve the
            # same request params, but force tool_choice="none" on this final call
            # to avoid repeated tool-call loops.
            assistant_tool_message = {
                "role": "assistant",
                "content": agg_completion.content or "",
                "tool_calls": tool_calls,
            }
            tool_messages = await self._execute_tools(tool_calls)
            final_messages = agg_messages + [assistant_tool_message] + tool_messages
            agg_completion = await self._generate_aggregated_with_retries(
                aggregator,
                final_messages,
                temperature=temperature,
                max_tokens=max_tokens,
                tools=tools,
                tool_choice="none",
                openai_params=openai_params,
                phase="after_tool_execution",
            )
            finish_reason = agg_completion.finish_reason or "stop"
        elif tool_calls:
            # OpenAI-compatible behavior: do not execute the tool inside the
            # server. Return the aggregator's tool call to the client. The client
            # will execute the tool and send the tool result in the next request.
            finish_reason = "tool_calls"

        return {
            "id": f"chatcmpl-{uuid.uuid4().hex}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": self.aggregator_model_name,
            "choices": [
                {
                    "index": 0,
                    "message": agg_completion.to_dict(),
                    "finish_reason": finish_reason,
                }
            ],
        }

    async def chat_stream(
        self,
        messages: List[Dict[str, Any]],
        *,
        temperature: float = DEFAULT_TEMPERATURE,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Optional[Any] = None,
        openai_params: Optional[Dict[str, Any]] = None,
    ) -> AsyncIterator[Dict[str, Any]]:
        """Generate OpenAI-compatible streaming chunks for the final aggregate response.

        Public ``stream: true`` means:

        * reference model calls are always non-streaming;
        * aggregation context is built only after references complete;
        * the final aggregator call is streamed downstream with ``stream=True``;
        * aggregator deltas are proxied to the client as OpenAI-style chunks.

        This keeps expensive/parallel reference tasks simple and deterministic,
        while still giving the client a streamed final MoA answer. If the streamed
        aggregator attempt produces no text and no tool-call deltas, the proxy
        retries the aggregator stream up to ``MOA_MAX_AGGREGATION_ATTEMPTS``. If
        every streamed attempt is empty, it falls back to one non-streaming final
        aggregator call and chunks that completed response to the client.
        """
        stream_id = f"chatcmpl-{uuid.uuid4().hex}"

        self.logger.info(
            "public stream requested; reference calls stream=false; final aggregator call stream=true"
        )

        # Reference model calls intentionally use generate(), not stream_chat(),
        # so they are always sent downstream with stream=False even when the
        # public MoA request asked for stream=True.
        references = await asyncio.gather(
            *[
                self._run_reference(
                    name,
                    messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    tools=tools,
                    tool_choice=tool_choice,
                    openai_params=openai_params,
                )
                for name in self.reference_model_names
            ]
        )

        response_format = (openai_params or {}).get("response_format")
        agg_messages = self._inject_references(messages, references)
        agg_messages = self._inject_response_format_instruction(agg_messages, response_format)
        self.logger.info(
            "stream aggregation context built style=inline_system_plus_adjusted_user_prompt original_messages=%s reference_outputs=%s aggregator_messages=%s first_original_role=%s",
            len(messages),
            len(references),
            len(agg_messages),
            messages[0].get("role") if messages else None,
        )
        self.logger.debug("stream aggregation messages=%s", format_json_for_log(agg_messages))

        aggregator = await self._get_aggregator()
        attempt_messages = agg_messages
        terminal_finish_reason = "stop"

        for attempt in range(1, self.max_aggregation_attempts + 1):
            self.logger.info(
                "final aggregator streaming attempt attempt=%s/%s response_format=%s tool_choice=%s",
                attempt,
                self.max_aggregation_attempts,
                format_json_for_log((openai_params or {}).get("response_format")),
                format_json_for_log(tool_choice),
            )

            saw_output = False
            saw_tool_calls = False
            downstream_finish_reason: Optional[str] = None
            sent_role = False
            pending_role: Optional[str] = None

            async for event in aggregator.stream_chat(
                attempt_messages,
                temperature=temperature,
                max_tokens=max_tokens,
                tools=tools,
                tool_choice=tool_choice,
                openai_params=openai_params,
            ):
                delta = event.get("delta") or {}
                finish_reason = event.get("finish_reason")
                if finish_reason:
                    downstream_finish_reason = finish_reason

                role = delta.get("role")
                if isinstance(role, str) and role:
                    pending_role = role

                out_delta: Dict[str, Any] = {}
                content_delta = delta.get("content")
                if isinstance(content_delta, str) and content_delta != "":
                    saw_output = True
                    out_delta["content"] = content_delta

                tool_call_delta = delta.get("tool_calls")
                if tool_call_delta:
                    saw_output = True
                    saw_tool_calls = True
                    out_delta["tool_calls"] = tool_call_delta

                # Do not forward role-only / empty streaming attempts immediately.
                # If a provider returns only a role and then stops, this lets us
                # retry/fallback without having already emitted a partial stream.
                # As soon as real content or tool-call output appears, emit the
                # pending role first and then proxy deltas as they arrive.
                if out_delta:
                    if not sent_role:
                        yield {
                            "id": stream_id,
                            "object": "chat.completion.chunk",
                            "created": int(time.time()),
                            "model": self.aggregator_model_name,
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {"role": pending_role or "assistant"},
                                    "finish_reason": None,
                                }
                            ],
                        }
                        sent_role = True

                    yield {
                        "id": stream_id,
                        "object": "chat.completion.chunk",
                        "created": int(time.time()),
                        "model": self.aggregator_model_name,
                        "choices": [
                            {
                                "index": 0,
                                "delta": out_delta,
                                "finish_reason": None,
                            }
                        ],
                    }

            if saw_output:
                terminal_finish_reason = downstream_finish_reason or (
                    "tool_calls" if saw_tool_calls else "stop"
                )
                yield {
                    "id": stream_id,
                    "object": "chat.completion.chunk",
                    "created": int(time.time()),
                    "model": self.aggregator_model_name,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {},
                            "finish_reason": terminal_finish_reason,
                        }
                    ],
                }
                return

            self.logger.warning(
                "empty streamed final aggregator response attempt=%s/%s finish_reason=%s; retrying=%s",
                attempt,
                self.max_aggregation_attempts,
                downstream_finish_reason,
                attempt < self.max_aggregation_attempts,
            )
            if attempt < self.max_aggregation_attempts:
                attempt_messages = self._messages_for_empty_retry(agg_messages)

        # Fallback: do not return an empty public stream. This final fallback is
        # non-streaming downstream and then chunked to the client.
        self.logger.warning(
            "all streamed final aggregator attempts were empty; falling back to non-streaming aggregator call and chunking result"
        )
        fallback_completion = await self._generate_aggregated_with_retries(
            aggregator,
            self._messages_for_empty_retry(agg_messages),
            temperature=temperature,
            max_tokens=max_tokens,
            tools=tools,
            tool_choice=tool_choice,
            openai_params=openai_params,
            phase="stream_fallback_non_streaming",
        )

        fallback_tool_calls = fallback_completion.tool_calls or self._parse_json_tool_calls(
            fallback_completion.content or ""
        )

        yield {
            "id": stream_id,
            "object": "chat.completion.chunk",
            "created": int(time.time()),
            "model": self.aggregator_model_name,
            "choices": [
                {
                    "index": 0,
                    "delta": {"role": fallback_completion.role or "assistant"},
                    "finish_reason": None,
                }
            ],
        }

        if fallback_tool_calls:
            yield {
                "id": stream_id,
                "object": "chat.completion.chunk",
                "created": int(time.time()),
                "model": self.aggregator_model_name,
                "choices": [
                    {
                        "index": 0,
                        "delta": {"tool_calls": fallback_tool_calls},
                        "finish_reason": None,
                    }
                ],
            }
            terminal_finish_reason = "tool_calls"
        else:
            content = fallback_completion.content or ""
            if content:
                chunk_size = int(os.getenv("MOA_STREAM_FALLBACK_CHUNK_CHARS", "120"))
                chunk_size = max(1, chunk_size)
                for start in range(0, len(content), chunk_size):
                    yield {
                        "id": stream_id,
                        "object": "chat.completion.chunk",
                        "created": int(time.time()),
                        "model": self.aggregator_model_name,
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"content": content[start : start + chunk_size]},
                                "finish_reason": None,
                            }
                        ],
                    }
            terminal_finish_reason = fallback_completion.finish_reason or "stop"

        yield {
            "id": stream_id,
            "object": "chat.completion.chunk",
            "created": int(time.time()),
            "model": self.aggregator_model_name,
            "choices": [
                {
                    "index": 0,
                    "delta": {},
                    "finish_reason": terminal_finish_reason,
                }
            ],
        }
