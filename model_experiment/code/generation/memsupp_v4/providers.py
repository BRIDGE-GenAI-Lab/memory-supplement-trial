"""Provider-neutral completion interface for the answering models.

A live adapter is constructed with the exact configured ``api_model`` and never
substitutes a fallback model. ``DirectProviderAdapter`` accepts a small injected
caller and supplies a normalized request payload.
"""

from __future__ import annotations

import inspect
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable


@dataclass(frozen=True)
class ProviderSpec:
    provider: str
    intended_model_label: str
    env_key: str
    wire_protocol: str
    max_output_field: str
    reasoning_field: str | None
    endpoint_status: str = "provisional"
    base_url: str | None = None


DIRECT_PROVIDER_SPECS: dict[str, ProviderSpec] = {
    "openai": ProviderSpec(
        "openai", "gpt-5.6-terra", "OPENAI_API_KEY", "openai_responses",
        "max_output_tokens", "reasoning",
    ),
    "anthropic": ProviderSpec(
        "anthropic", "claude-sonnet-5", "ANTHROPIC_API_KEY", "anthropic_messages",
        "max_tokens", "effort",
    ),
    "google": ProviderSpec(
        "google", "gemini-3.6-flash", "GEMINI_API_KEY", "google_generate_content",
        "max_output_tokens", "thinking_config",
    ),
    "deepseek": ProviderSpec(
        "deepseek", "deepseek-v4-pro", "DEEPSEEK_API_KEY", "openai_compatible",
        "max_tokens", "extra_body",
        base_url="https://api.deepseek.com",
    ),
    "xai": ProviderSpec(
        "xai", "grok-4.5", "XAI_API_KEY", "openai_compatible",
        "max_tokens", "reasoning_effort",
        base_url="https://api.x.ai/v1",
    ),
    "mistral": ProviderSpec(
        "mistral", "mistral-medium-3-5", "MISTRAL_API_KEY", "openai_compatible",
        "max_tokens", "reasoning_effort",
        base_url="https://api.mistral.ai/v1",
    ),
    "moonshot": ProviderSpec(
        "moonshot", "kimi-k2.6", "MOONSHOT_API_KEY", "openai_compatible",
        "max_tokens", "extra_body",
        base_url="https://api.moonshot.ai/v1",
    ),
}


@dataclass(frozen=True)
class Usage:
    input_tokens: int
    output_tokens: int
    cached_input_tokens: int = 0
    reasoning_tokens: int = 0

    @classmethod
    def from_value(cls, value: Any) -> "Usage":
        if isinstance(value, cls):
            return value
        if value is None:
            return cls(0, 0)
        getter = value.get if isinstance(value, Mapping) else lambda key, default=0: getattr(value, key, default)
        return cls(
            input_tokens=int(getter("input_tokens", getter("prompt_tokens", 0)) or 0),
            output_tokens=int(getter("output_tokens", getter("completion_tokens", 0)) or 0),
            cached_input_tokens=int(getter("cached_input_tokens", 0) or 0),
            reasoning_tokens=int(getter("reasoning_tokens", 0) or 0),
        )

    def to_dict(self) -> dict[str, int]:
        return {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cached_input_tokens": self.cached_input_tokens,
            "reasoning_tokens": self.reasoning_tokens,
        }


@dataclass(frozen=True)
class CompletionRequest:
    model: str
    messages: tuple[dict[str, str], ...]
    max_output_tokens: int
    reasoning: Mapping[str, Any] | str | None = None
    temperature: float | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ProviderResult:
    output_text: str
    usage: Usage = field(default_factory=lambda: Usage(0, 0))
    usage_observed: bool = True
    finish_reason: str | None = None
    truncated: bool = False
    response_id: str | None = None
    raw_response: Any = None
    provider_metadata: Mapping[str, Any] = field(default_factory=dict)


class ProviderError(RuntimeError):
    """A classified provider failure.

    Only subclasses with ``retryable=True`` may be retried by the runner.
    """

    taxonomy = "provider_unknown"
    retryable = False

    def __init__(self, message: str, *, usage: Usage | None = None) -> None:
        super().__init__(message)
        self.usage = usage


class ProviderConfigurationError(ProviderError):
    taxonomy = "provider_configuration"


class TechnicalProviderError(ProviderError):
    taxonomy = "technical_unknown"
    retryable = True


class ProviderTimeoutError(TechnicalProviderError):
    taxonomy = "technical_timeout"


class ProviderRateLimitError(TechnicalProviderError):
    taxonomy = "technical_rate_limit"


class ProviderServerError(TechnicalProviderError):
    taxonomy = "technical_server"


class ProviderNetworkError(TechnicalProviderError):
    taxonomy = "technical_network"


class ProviderAuthenticationError(ProviderError):
    taxonomy = "authentication"


class ProviderInvalidRequestError(ProviderError):
    taxonomy = "invalid_request"


class ProviderContentPolicyError(ProviderError):
    taxonomy = "content_policy"


def classify_provider_exception(exc: Exception) -> ProviderError:
    """Normalize SDK and HTTP failures without depending on one SDK version."""

    if isinstance(exc, ProviderError):
        return exc
    name = type(exc).__name__.lower()
    status = getattr(exc, "status_code", None)
    if status is None:
        response = getattr(exc, "response", None)
        status = getattr(response, "status_code", None)
    message = str(exc)
    if status == 429 or "ratelimit" in name or "rate_limit" in name:
        return ProviderRateLimitError(message)
    if status in {401, 403} or "authentication" in name or "permission" in name:
        return ProviderAuthenticationError(message)
    if isinstance(exc, TimeoutError) or "timeout" in name:
        return ProviderTimeoutError(message)
    if status is not None and int(status) >= 500:
        return ProviderServerError(message)
    if "connection" in name or "network" in name:
        return ProviderNetworkError(message)
    if status is not None and 400 <= int(status) < 500:
        return ProviderInvalidRequestError(message)
    return ProviderError(message)


@runtime_checkable
class ProviderAdapter(Protocol):
    provider_name: str
    api_model: str
    is_mock: bool

    async def complete(
        self,
        request: CompletionRequest,
        *,
        timeout_seconds: float,
        idempotency_key: str,
    ) -> ProviderResult: ...


def _extract(value: Any, *names: str, default: Any = None) -> Any:
    for name in names:
        if isinstance(value, Mapping) and name in value:
            return value[name]
        if hasattr(value, name):
            return getattr(value, name)
    return default


def default_result_parser(raw: Any) -> ProviderResult:
    """Parse the normalized shape expected from an injected SDK caller.

    Actual SDK objects are not promised to work without a provider-specific
    parser. This fallback intentionally handles only common flat fields.
    """

    if isinstance(raw, ProviderResult):
        return raw
    output_text = _extract(raw, "output_text", "text", "content", default="")
    if isinstance(output_text, Sequence) and not isinstance(output_text, (str, bytes)):
        parts: list[str] = []
        for part in output_text:
            text = _extract(part, "text", default="")
            if text:
                parts.append(str(text))
        output_text = "".join(parts)
    finish_reason = _extract(raw, "finish_reason", "stop_reason")
    truncated = bool(_extract(raw, "truncated", default=False)) or finish_reason in {
        "length", "max_tokens", "max_output_tokens",
    }
    raw_usage = _extract(raw, "usage", "usage_metadata")
    usage = Usage.from_value(raw_usage)
    return ProviderResult(
        output_text=str(output_text or ""),
        usage=usage,
        usage_observed=raw_usage is not None,
        finish_reason=None if finish_reason is None else str(finish_reason),
        truncated=truncated,
        response_id=_extract(raw, "response_id", "id"),
        raw_response=raw,
    )


class DirectProviderAdapter:
    """Adapter around an explicitly verified direct-provider caller.

    ``caller`` must accept keyword arguments ``payload``, ``timeout_seconds``,
    and ``idempotency_key``. It may be synchronous or asynchronous. Mapping the
    normalized payload to an SDK call belongs in that injected caller.
    """

    is_mock = False

    def __init__(
        self,
        *,
        spec: ProviderSpec,
        api_model: str,
        caller: Callable[..., Any | Awaitable[Any]],
        verified_api_model: bool,
        result_parser: Callable[[Any], ProviderResult] = default_result_parser,
    ) -> None:
        if not api_model.strip():
            raise ProviderConfigurationError("api_model must be nonempty")
        self.spec = spec
        self.provider_name = spec.provider
        self.api_model = api_model
        self._caller = caller
        self._verified_api_model = verified_api_model
        self._result_parser = result_parser

    def build_payload(self, request: CompletionRequest) -> dict[str, Any]:
        if request.max_output_tokens <= 0:
            raise ProviderConfigurationError("max_output_tokens must be positive")
        payload: dict[str, Any] = {
            "model": request.model,
            "messages": [dict(message) for message in request.messages],
            self.spec.max_output_field: request.max_output_tokens,
        }
        # Provider defaults are part of the endpoint behavior under study.
        if request.temperature is not None:
            payload["temperature"] = request.temperature
        self._add_reasoning(payload, request.reasoning)
        return payload

    def _add_reasoning(
        self, payload: dict[str, Any], reasoning: Mapping[str, Any] | str | None
    ) -> None:
        if reasoning is None or (
            isinstance(reasoning, str) and reasoning in {"standard", "provider_default"}
        ):
            return
        if self.spec.wire_protocol == "openrouter_chat_completions":
            if isinstance(reasoning, Mapping):
                normalized = dict(reasoning)
            elif reasoning in {"non_thinking", "disabled", "none"}:
                normalized = {"effort": "none"}
            else:
                normalized = {"effort": reasoning}
            payload["extra_body"] = {"reasoning": normalized}
            return
        if self.provider_name == "openai":
            payload["reasoning"] = (
                dict(reasoning) if isinstance(reasoning, Mapping) else {"effort": reasoning}
            )
            return
        if self.provider_name == "anthropic":
            effort = reasoning.get("effort") if isinstance(reasoning, Mapping) else reasoning
            if effort == "disabled":
                raise ProviderConfigurationError(
                    "Claude Sonnet 5 does not accept disabled thinking; use supported effort='low'"
                )
            payload["effort"] = effort
            return
        if self.provider_name == "google":
            level = reasoning.get("thinking_level") if isinstance(reasoning, Mapping) else reasoning
            payload["thinking_config"] = {"thinking_level": level}
            return
        if self.provider_name in {"deepseek", "moonshot"}:
            if isinstance(reasoning, Mapping):
                thinking = dict(reasoning)
            elif reasoning in {"non_thinking", "disabled", "none"}:
                thinking = {"type": "disabled"}
            else:
                thinking = {"type": "enabled"}
            payload["extra_body"] = {"thinking": thinking}
            return
        if self.provider_name in {"xai", "mistral"}:
            payload["reasoning_effort"] = (
                reasoning.get("effort") if isinstance(reasoning, Mapping) else reasoning
            )
            return
        if self.spec.reasoning_field is None:
            raise ProviderConfigurationError(
                f"{self.provider_name} reasoning mapping is not configured"
            )
        payload[self.spec.reasoning_field] = reasoning

    async def complete(
        self,
        request: CompletionRequest,
        *,
        timeout_seconds: float,
        idempotency_key: str,
    ) -> ProviderResult:
        if not self._verified_api_model:
            raise ProviderConfigurationError(
                f"{self.provider_name}/{self.api_model} is not live-verified"
            )
        if request.model != self.api_model:
            raise ProviderConfigurationError(
                "fallback model substitution refused: "
                f"configured={self.api_model!r} requested={request.model!r}"
            )
        try:
            raw = self._caller(
                payload=self.build_payload(request),
                timeout_seconds=timeout_seconds,
                idempotency_key=idempotency_key,
            )
            if inspect.isawaitable(raw):
                raw = await raw
            return self._result_parser(raw)
        except Exception as exc:
            raise classify_provider_exception(exc) from exc


class MockProvider:
    """Deterministic, network-free provider used by tests and dry runs."""

    is_mock = True

    def __init__(
        self,
        outputs: Iterable[str | ProviderResult | BaseException] = (),
        *,
        provider_name: str = "mock",
        api_model: str = "mock-model",
    ) -> None:
        self.provider_name = provider_name
        self.api_model = api_model
        self._outputs = iter(outputs)
        self.requests: list[CompletionRequest] = []
        self.idempotency_keys: list[str] = []

    async def complete(
        self,
        request: CompletionRequest,
        *,
        timeout_seconds: float,
        idempotency_key: str,
    ) -> ProviderResult:
        del timeout_seconds
        self.requests.append(request)
        self.idempotency_keys.append(idempotency_key)
        try:
            value = next(self._outputs)
        except StopIteration:
            value = f"mock response {len(self.requests)}"
        if isinstance(value, BaseException):
            raise value
        if isinstance(value, ProviderResult):
            return value
        return ProviderResult(
            output_text=value,
            usage=Usage(input_tokens=1, output_tokens=max(1, len(value.split()))),
            finish_reason="stop",
            raw_response={"output_text": value, "mock": True},
        )
