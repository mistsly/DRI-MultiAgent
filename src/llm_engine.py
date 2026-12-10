"""Asynchronous structured completions and token-level confidence signals."""

import asyncio
import json
import logging
import math
import os
import re
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TypeVar

from pydantic import BaseModel, ValidationError

from src.schemas import AgentAction, ForcedFinalAnswer, StepLLMResult

logger = logging.getLogger(__name__)
ResponseModel = TypeVar("ResponseModel", bound=BaseModel)


@dataclass
class SingleCallResult:
    value: BaseModel | None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    requests: int = 0
    error: str | None = None
    validation_types: tuple[str, ...] = ()


_single_call: ContextVar[SingleCallResult | None] = ContextVar("single_call", default=None)


@dataclass
class StructuredAudit:
    requests: int = 0
    responses: int = 0
    rejected: int = 0


_structured_audit: ContextVar[StructuredAudit | None] = ContextVar("structured_audit", default=None)


@dataclass
class PromptBudget:
    tokenizer: object
    limit: int
    peak_input_tokens: int = 0
    peak_gateway_tokens: int = 0
    gateway_prompt_total: int = 0
    gateway_completion_total: int = 0
    required_user: str | None = None
    leading_user_sections: tuple[str, ...] = ()

    def size(self, messages):
        text = json.dumps(messages, ensure_ascii=False, separators=(",", ":"))
        return len(self.tokenizer.encode_ordinary(text)) + 16

    def fit(self, messages):
        # Instructor has already injected the schema and any validation re-ask.
        bounded = list(messages)
        if self.size(bounded) > self.limit:
            # Keep the system/schema and routing metadata. A large invalid
            # completion echoes no new evidence and can be dropped on re-ask.
            while len(bounded) > 2 and self.size(bounded) > self.limit:
                retry_echo = next((
                    i for i in range(len(bounded) - 1, 1, -1)
                    if bounded[i]["role"] == "assistant"
                ), None)
                del bounded[retry_echo if retry_echo is not None else 2]
        if self.size(bounded) > self.limit and len(bounded) == 2 and self.required_user is not None:
            # Instructor merges adjacent user messages. The first user turn on
            # the wire can therefore contain both required metadata and evidence.
            user = bounded[1]
            prefix = self.required_user + "\n\n"
            if user["role"] == "user" and isinstance(user["content"], str) and user["content"].startswith(prefix):
                retained = consumed = self.required_user
                bounded[1] = {**user, "content": retained}
                for section in self.leading_user_sections:
                    consumed += "\n\n" + section
                    if not user["content"].startswith(consumed):
                        break
                    candidate = retained + "\n\n" + section
                    bounded[1]["content"] = candidate
                    if self.size(bounded) > self.limit:
                        bounded[1]["content"] = retained
                    else:
                        retained = candidate
        used = self.size(bounded)
        if used > self.limit:
            raise ValueError("Required structured prompt exceeds the configured input budget")
        self.peak_input_tokens = max(self.peak_input_tokens, used)
        return bounded


_prompt_budget: ContextVar[PromptBudget | None] = ContextVar("prompt_budget", default=None)


def _audit_response(_response):
    if (audit := _structured_audit.get()) is not None:
        audit.responses += 1
    if (budget := _prompt_budget.get()) is not None:
        usage = _field(_response, "usage")
        tokens = int(_field(usage, "prompt_tokens") or 0)
        budget.peak_gateway_tokens = max(budget.peak_gateway_tokens, tokens)
        budget.gateway_prompt_total += tokens
        budget.gateway_completion_total += int(_field(usage, "completion_tokens") or 0)


def _audit_rejection(_error, **_metadata):
    if (audit := _structured_audit.get()) is not None:
        audit.rejected += 1


_TRUNCATION_RETRY_MESSAGE = (
    "Your previous JSON output was truncated because it was too long. "
    "Output a MUCH SHORTER thought (<50 words) and concise payload (<100 words) in valid JSON."
)


def _is_truncation(error: BaseException) -> bool:
    """Detect instructor truncation errors, including retry-wrapped ones."""
    current: BaseException | None = error
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if type(current).__name__ == "IncompleteOutputException":
            return True
        if "incompleteoutputexception" in str(current).casefold():
            return True
        choices = _field(getattr(current, "last_completion", None), "choices") or []
        if choices and _field(choices[0], "finish_reason") == "length":
            return True
        current = current.__cause__ or current.__context__
    return False


def _field(obj, name: str, default=None):
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _completion_object(content: str) -> dict:
    """Recover the last JSON object from a fenced or lightly malformed reply."""
    try:
        value = json.loads(content)
    except json.JSONDecodeError:
        try:
            from instructor.v2.core.json import extract_json_from_codeblock
        except ImportError:
            from instructor.utils import extract_json_from_codeblock

        # Match complete strings first so punctuation inside them stays verbatim.
        cleaned = re.sub(r'("(?:\\.|[^"\\])*")|,(?=\s*[}\]])',
                         lambda m: m[1] or "", content)
        value = json.loads(extract_json_from_codeblock(cleaned))
    if isinstance(value, str):
        value = json.loads(value)
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object")
    return value


def _audit_single_completion(schema, content, finish_reason, result):
    destination = os.environ.get("DRI_V8_COMPLETION_AUDIT")
    if not destination:
        return
    record = {"schema": schema.__name__, "content": content, "finish_reason": finish_reason,
              "accepted": result.value is not None, "validation_types": result.validation_types}
    with os.fdopen(os.open(destination, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600), "a") as log:
        log.write(json.dumps(record, ensure_ascii=False) + "\n")


def _forced_fallback_from_error(error: Exception) -> ForcedFinalAnswer | None:
    """Recover a ForcedFinalAnswer from the raw JSON kept by instructor.

    On the last step the model sometimes still emits an AgentAction-shaped JSON
    object. Instructor keeps the raw completion in ``last_completion`` and in
    ``failed_attempts[-1].completion``; parsing that text costs no extra LLM call.
    """
    candidates: list[object] = []
    current: BaseException | None = error
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        candidates.append(_field(current, "last_completion"))
        attempts = _field(current, "failed_attempts") or []
        if attempts:
            candidates.append(_field(attempts[-1], "completion"))
        current = current.__cause__ or current.__context__
    contents: list[str] = []
    for completion in candidates:
        for choice in _field(completion, "choices") or []:
            message = _field(choice, "message")
            content = _field(message, "content") or _field(choice, "text")
            if isinstance(content, str) and content.strip():
                contents.append(content.strip())
    for content in reversed(contents):
        try:
            payload = json.loads(content)
        except (TypeError, ValueError):
            continue
        if not isinstance(payload, Mapping):
            continue
        short = (
            payload.get("canonical_answer")
            or payload.get("short_canonical_answer")
            or payload.get("answer")
        )
        if not isinstance(short, str) or not short.strip():
            payload_text = payload.get("payload")
            if isinstance(payload_text, str) and payload_text.strip():
                short = payload_text.strip()
        if not isinstance(short, str) or not short.strip():
            continue
        summary = (
            payload.get("reasoning_summary")
            or payload.get("thought")
            or payload.get("payload")
            or short
        )
        if not isinstance(summary, str) or not summary.strip():
            summary = short
        return ForcedFinalAnswer(
            reasoning_summary=summary.strip(),
            short_canonical_answer=short.strip(),
        )
    return None


def _logprobs_unsupported(error: Exception) -> bool:
    # Instructor wraps provider exceptions when its retry budget is exhausted.
    current: BaseException | None = error
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        message = str(_field(current, "message", current)).lower()
        if "logprobs" in message and (
            _field(current, "status_code") in {400, 422}
            or type(current).__name__ == "UnsupportedParamsError"
        ) and any(term in message for term in ("not support", "unsupported", "unknown", "unrecognized")):
            return True
        current = current.__cause__ or current.__context__
    return False


class LLMEngine:
    """Share one concurrency budget across agent and auxiliary LLM calls."""

    def __init__(
        self,
        model_name: str = "openai/gpt-4o-mini",
        temperature: float = 0.2,
        max_tokens: int = 4096,
        max_concurrency: int = 16,
        timeout: float = 60.0,
        num_retries: int = 0,
        *,
        api_base: str | None = None,
        request_logprobs: bool = True,
        direct_connection: bool = False,
        requests_per_minute: int | None = None,
    ) -> None:
        import instructor
        import litellm

        if max_concurrency < 1 or max_tokens < 1 or timeout <= 0:
            raise ValueError("LLM concurrency, token limit, and timeout must be positive")
        # JSON mode exposes confidence on assistant content. Tool mode can
        # place the entire response in unscored tool argument fields.
        async def budgeted_completion(*args, **kwargs):
            if (budget := _prompt_budget.get()) is not None:
                kwargs["messages"] = budget.fit(kwargs["messages"])
            return await litellm.acompletion(*args, **kwargs)

        self._client = instructor.from_litellm(budgeted_completion, mode=instructor.Mode.JSON)
        if hasattr(self._client, "on"):
            self._client.on("completion:response", _audit_response)
            self._client.on("parse:error", _audit_rejection)
        self._model_name = model_name
        self._options = {
            "model": model_name,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "timeout": timeout,
            "num_retries": num_retries,
        }
        if api_base is not None:
            self._options["api_base"] = api_base
        self._direct_client = None
        if requests_per_minute is not None and (requests_per_minute < 1 or not direct_connection):
            raise ValueError("requests_per_minute requires direct_connection and a positive limit")
        if direct_connection:
            if not api_base or not model_name.startswith("openai/"):
                raise ValueError("direct_connection requires api_base and an openai/ model")
            import httpx
            from openai import AsyncOpenAI

            hooks = None
            if requests_per_minute is not None:
                gate = asyncio.Lock()
                next_request = 0.0

                async def pace_request(request: httpx.Request) -> None:
                    nonlocal next_request
                    clock = asyncio.get_running_loop().time
                    async with gate:
                        await asyncio.sleep(max(0.0, next_request - clock()))
                        next_request = clock() + 60 / requests_per_minute

                hooks = {"request": [pace_request]}
            async def record_single_request(request: httpx.Request) -> None:
                if (budget := _prompt_budget.get()) is not None:
                    messages = json.loads(request.content)["messages"]
                    used = budget.size(messages)
                    if used > budget.limit:
                        raise ValueError("Final gateway messages exceed the configured input budget")
                    budget.peak_input_tokens = max(budget.peak_input_tokens, used)
                if (audit := _structured_audit.get()) is not None:
                    audit.requests += 1
                ledger = _single_call.get()
                if ledger is not None:
                    if ledger.requests:
                        raise RuntimeError("Single-call transport cannot retry")
                    ledger.requests += 1

            hooks = {"request": [*(hooks or {}).get("request", ()), record_single_request]}
            self._direct_client = AsyncOpenAI(
                base_url=api_base,
                timeout=timeout,
                http_client=httpx.AsyncClient(trust_env=False, timeout=timeout, event_hooks=hooks),
            )
            # LiteLLM consumes stream=False while selecting its parser and
            # omits it from the request. The relay needs it on the wire.
            self._options.update(client=self._direct_client, extra_body={"stream": False})
        self._slots = asyncio.Semaphore(max_concurrency)
        self._request_logprobs = request_logprobs
        self._warned_missing_logprobs = False

    async def aclose(self) -> None:
        if self._direct_client is not None:
            await self._direct_client.close()

    @contextmanager
    def validation_audit(self):
        audit = StructuredAudit()
        token = _structured_audit.set(audit)
        try:
            yield audit
        finally:
            _structured_audit.reset(token)

    @contextmanager
    def prompt_budget(self, tokenizer, limit):
        budget = PromptBudget(tokenizer, limit)
        token = _prompt_budget.set(budget)
        try:
            yield budget
        finally:
            _prompt_budget.reset(token)

    async def _create(
        self,
        messages: Sequence[dict[str, str]],
        response_model: type[ResponseModel],
        *,
        logprobs: bool,
    ) -> tuple[ResponseModel, object]:
        options = {**self._options, "logprobs": True} if logprobs else self._options
        payload = [dict(message) for message in messages]
        if (budget := _prompt_budget.get()) is not None and len(payload) >= 2 and payload[1]["role"] == "user":
            budget.required_user = payload[1]["content"]
            sections = []
            for message in payload[2:]:
                if message["role"] != "user":
                    break
                sections.append(message["content"])
            budget.leading_user_sections = tuple(sections)
        try:
            async with self._slots:
                return await self._client.chat.completions.create_with_completion(
                    messages=payload,
                    response_model=response_model,
                    max_retries=2,
                    **options,
                )
        except Exception as exc:
            if not _is_truncation(exc):
                raise
            logger.warning(
                "%s returned a truncated completion; retrying once with a short-JSON instruction.",
                self._model_name,
            )
            payload.append({"role": "user", "content": _TRUNCATION_RETRY_MESSAGE})
            async with self._slots:
                return await self._client.chat.completions.create_with_completion(
                    messages=payload,
                    response_model=response_model,
                    max_retries=2,
                    **options,
                )

    async def structured(
        self,
        messages: Sequence[dict[str, str]],
        response_model: type[ResponseModel],
    ) -> ResponseModel:
        result, _ = await self._create(messages, response_model, logprobs=False)
        return result

    async def structured_with_usage(
        self,
        messages: Sequence[dict[str, str]],
        response_model: type[ResponseModel],
    ) -> tuple[ResponseModel, int, int]:
        result, completion = await self._create(messages, response_model, logprobs=False)
        usage = _field(completion, "usage")
        return (
            result,
            int(_field(usage, "prompt_tokens") or 0),
            int(_field(usage, "completion_tokens") or 0),
        )

    async def _create_with_optional_logprobs(
        self,
        messages: Sequence[dict[str, str]],
        response_model: type[ResponseModel],
    ) -> tuple[ResponseModel, object]:
        request_logprobs = self._request_logprobs
        try:
            return await self._create(messages, response_model, logprobs=request_logprobs)
        except Exception as exc:
            if not request_logprobs or not _logprobs_unsupported(exc):
                raise
            self._request_logprobs = False
            return await self._create(messages, response_model, logprobs=False)

    def _step_result(self, action: AgentAction, completion: object) -> StepLLMResult:
        usage = _field(completion, "usage")
        prompt_tokens = int(_field(usage, "prompt_tokens") or 0)
        completion_tokens = int(_field(usage, "completion_tokens") or 0)
        choices = _field(completion, "choices") or []
        choice = choices[0] if choices else None
        content = _field(_field(choice, "logprobs"), "content") or []
        logprobs = []
        for token in content:
            try:
                value = float(_field(token, "logprob"))
            except (TypeError, ValueError):
                continue
            if math.isfinite(value):
                logprobs.append(value)
        fallback = not logprobs
        if fallback:
            if not self._warned_missing_logprobs:
                logger.warning("%s returned no token logprobs, using -0.1.", self._model_name)
                self._warned_missing_logprobs = True
            logprobs = [-0.1] * max(1, completion_tokens)

        return StepLLMResult(
            action=action,
            token_logprobs=logprobs,
            logprobs_fallback=fallback,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )

    async def complete(
        self,
        messages: Sequence[dict[str, str]],
        response_model: type[AgentAction] = AgentAction,
    ) -> StepLLMResult:
        action, completion = await self._create_with_optional_logprobs(messages, response_model)
        return self._step_result(action, completion)

    async def complete_forced(self, messages: Sequence[dict[str, str]]) -> StepLLMResult:
        try:
            answer, completion = await self._create_with_optional_logprobs(
                messages, ForcedFinalAnswer
            )
        except Exception as exc:
            recovered = _forced_fallback_from_error(exc)
            if recovered is None:
                raise
            logger.warning(
                "%s returned a non-conforming final-step JSON; recovered the answer "
                "from the raw completion without an extra LLM call.",
                self._model_name,
            )
            answer, completion = recovered, _field(exc, "last_completion")
        action = AgentAction(
            thought=answer.reasoning_summary,
            action_type="FINAL_ANSWER",
            payload=answer.short_canonical_answer,
            canonical_answer=answer.short_canonical_answer,
        )
        return self._step_result(action, completion)

    async def complete_once(self, messages: Sequence[dict[str, str]], response_model: type[ResponseModel],
                            *, capture_context_overflow: bool = False):
        """One paced gateway request with validation and transport accounting."""
        from openai import APIConnectionError, APIStatusError

        if self._direct_client is None:
            raise ValueError("Single-call transport requires direct_connection")
        result = SingleCallResult(None)
        schema = json.dumps(response_model.model_json_schema(), ensure_ascii=False)
        payload = [dict(message) for message in messages]
        payload[0]["content"] += f"\nReturn one JSON object matching this schema:\n{schema}"
        token = _single_call.set(result)
        try:
            async with self._slots:
                response = await self._direct_client.with_options(max_retries=0).chat.completions.create(
                    model=self._model_name.removeprefix("openai/"), messages=payload,
                    temperature=self._options["temperature"], max_tokens=self._options["max_tokens"],
                    response_format={"type": "json_object"}, extra_body={"stream": False},
                )
            result.prompt_tokens = int(_field(response.usage, "prompt_tokens") or 0)
            result.completion_tokens = int(_field(response.usage, "completion_tokens") or 0)
            choice = next(iter(response.choices), None)
            content = _field(_field(choice, "message"), "content") or ""
            try:
                result.value = response_model.model_validate(_completion_object(content))
            except ValidationError as error:
                result.error = "Invalid structured completion"
                result.validation_types = tuple(dict.fromkeys(item["type"] for item in error.errors()))
            except ValueError:
                result.error = "Invalid structured completion"
                result.validation_types = ("invalid_json" if content.strip() else "empty_content",)
            _audit_single_completion(response_model, content, _field(choice, "finish_reason"), result)
        except APIConnectionError as error:
            result.error = type(error).__name__
        except APIStatusError as error:
            context_error = capture_context_overflow and error.status_code in {400, 413} and any(
                phrase in str(error).lower() for phrase in (
                    "context_length_exceeded", "maximum context length", "context length",
                    "prompt is too long", "input is too long",
                )
            )
            if context_error:
                result.error = "Gateway context length exceeded"
            elif error.status_code < 500 and error.status_code not in {408, 429}:
                raise
            else:
                result.error = f"Gateway HTTP {error.status_code}"
        finally:
            _single_call.reset(token)
        return result
