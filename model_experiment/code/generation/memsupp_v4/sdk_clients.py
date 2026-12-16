"""SDK wiring for the seven answering models.

The adapters in this module make no network request during construction.
"""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from typing import Any

from .providers import (
    DIRECT_PROVIDER_SPECS,
    DirectProviderAdapter,
    ProviderConfigurationError,
    ProviderResult,
    ProviderSpec,
    Usage,
)


def _get(value: Any, name: str, default: Any = None) -> Any:
    if isinstance(value, Mapping):
        return value.get(name, default)
    return getattr(value, name, default)


def _nested(value: Any, *names: str, default: Any = None) -> Any:
    current = value
    for name in names:
        current = _get(current, name, None)
        if current is None:
            return default
    return current


def _scrub(value: Any) -> Any:
    forbidden_fragments = ("api_key", "authorization", "credential", "secret", "headers")
    if isinstance(value, Mapping):
        return {
            str(key): _scrub(child)
            for key, child in value.items()
            if not any(fragment in str(key).lower() for fragment in forbidden_fragments)
        }
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return [_scrub(child) for child in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def _safe_dump(response: Any) -> Any:
    if isinstance(response, Mapping):
        return _scrub(response)
    dumper = getattr(response, "model_dump", None)
    if callable(dumper):
        try:
            return _scrub(dumper(mode="json", exclude_none=True))
        except TypeError:
            return _scrub(dumper())
    return {"response_type": type(response).__name__}


def _finish_text(value: Any) -> str | None:
    if value is None:
        return None
    name = getattr(value, "name", None)
    return str(name or value).lower()


def _openai_responses_parser(response: Any) -> ProviderResult:
    usage = _get(response, "usage")
    input_tokens = int(_get(usage, "input_tokens", 0) or 0)
    output_tokens = int(_get(usage, "output_tokens", 0) or 0)
    cached = int(_nested(usage, "input_tokens_details", "cached_tokens", default=0) or 0)
    reasoning = int(_nested(usage, "output_tokens_details", "reasoning_tokens", default=0) or 0)
    incomplete = _nested(response, "incomplete_details", "reason", default=None)
    status = _finish_text(_get(response, "status"))
    finish = _finish_text(incomplete) or status
    return ProviderResult(
        output_text=str(_get(response, "output_text", "") or ""),
        usage=Usage(input_tokens, output_tokens, cached, reasoning),
        usage_observed=usage is not None,
        finish_reason=finish,
        truncated=finish in {"length", "max_output_tokens", "max_tokens"},
        response_id=_get(response, "id"),
        raw_response=_safe_dump(response),
        provider_metadata={"wire_protocol": "openai_responses"},
    )


def _chat_completions_parser(response: Any) -> ProviderResult:
    choices = _get(response, "choices", ()) or ()
    first = choices[0] if choices else None
    content = _nested(first, "message", "content", default="")
    if isinstance(content, Sequence) and not isinstance(content, (str, bytes)):
        content = "".join(str(_get(part, "text", "") or "") for part in content)
    usage = _get(response, "usage")
    input_tokens = int(_get(usage, "prompt_tokens", _get(usage, "input_tokens", 0)) or 0)
    output_tokens = int(_get(usage, "completion_tokens", _get(usage, "output_tokens", 0)) or 0)
    cached = int(_nested(usage, "prompt_tokens_details", "cached_tokens", default=0) or 0)
    reasoning = int(_nested(usage, "completion_tokens_details", "reasoning_tokens", default=0) or 0)
    finish = _finish_text(_get(first, "finish_reason"))
    metadata: dict[str, Any] = {"wire_protocol": "openai_compatible_chat_completions"}
    billed_ticks = _get(usage, "cost_in_usd_ticks")
    if billed_ticks is not None:
        metadata["provider_reported_cost_in_usd_ticks"] = int(billed_ticks)
    return ProviderResult(
        output_text=str(content or ""),
        usage=Usage(input_tokens, output_tokens, cached, reasoning),
        usage_observed=usage is not None,
        finish_reason=finish,
        truncated=finish in {"length", "max_output_tokens", "max_tokens"},
        response_id=_get(response, "id"),
        raw_response=_safe_dump(response),
        provider_metadata=metadata,
    )


def _openrouter_parser(response: Any) -> ProviderResult:
    parsed = _chat_completions_parser(response)
    usage = _get(response, "usage")
    metadata = dict(parsed.provider_metadata)
    metadata.update(
        {
            "wire_protocol": "openrouter_chat_completions",
            "gateway": "openrouter",
            "response_model": _get(response, "model"),
            "upstream_provider": _get(response, "provider"),
        }
    )
    reported_cost = _get(usage, "cost")
    if reported_cost is not None:
        metadata["provider_reported_cost_usd"] = str(reported_cost)
    return ProviderResult(
        output_text=parsed.output_text,
        usage=parsed.usage,
        usage_observed=parsed.usage_observed,
        finish_reason=parsed.finish_reason,
        truncated=parsed.truncated,
        response_id=parsed.response_id,
        raw_response=parsed.raw_response,
        provider_metadata=metadata,
    )


def _anthropic_parser(response: Any) -> ProviderResult:
    blocks = _get(response, "content", ()) or ()
    text = "".join(
        str(_get(block, "text", "") or "")
        for block in blocks
        if _get(block, "type") == "text" or _get(block, "text") is not None
    )
    usage = _get(response, "usage")
    cache_read = int(_get(usage, "cache_read_input_tokens", 0) or 0)
    finish = _finish_text(_get(response, "stop_reason"))
    return ProviderResult(
        output_text=text,
        usage=Usage(
            # Anthropic reports uncached input and cache-read input in separate
            # counters. The package-wide Usage contract stores total input with
            # the cached subset identified separately.
            input_tokens=int(_get(usage, "input_tokens", 0) or 0) + cache_read,
            output_tokens=int(_get(usage, "output_tokens", 0) or 0),
            cached_input_tokens=cache_read,
        ),
        usage_observed=usage is not None,
        finish_reason=finish,
        truncated=finish in {"max_tokens", "length"},
        response_id=_get(response, "id"),
        raw_response=_safe_dump(response),
        provider_metadata={"wire_protocol": "anthropic_messages"},
    )


def _google_parser(response: Any) -> ProviderResult:
    usage = _get(response, "usage_metadata")
    candidates = _get(response, "candidates", ()) or ()
    first = candidates[0] if candidates else None
    finish = _finish_text(_get(first, "finish_reason"))
    return ProviderResult(
        output_text=str(_get(response, "text", "") or ""),
        usage=Usage(
            input_tokens=int(_get(usage, "prompt_token_count", 0) or 0),
            output_tokens=int(_get(usage, "candidates_token_count", 0) or 0),
            cached_input_tokens=int(_get(usage, "cached_content_token_count", 0) or 0),
            reasoning_tokens=int(_get(usage, "thoughts_token_count", 0) or 0),
        ),
        usage_observed=usage is not None,
        finish_reason=finish,
        truncated=finish in {"max_tokens", "max_output_tokens", "length"},
        response_id=_get(response, "response_id"),
        raw_response=_safe_dump(response),
        provider_metadata={"wire_protocol": "google_generate_content"},
    )


def _require_key(provider: str, env: Mapping[str, str]) -> str:
    spec = DIRECT_PROVIDER_SPECS[provider]
    candidates = [spec.env_key]
    if provider == "google":
        candidates.append("GOOGLE_API_KEY")
    for name in candidates:
        value = env.get(name)
        if value:
            return value
    raise ProviderConfigurationError(
        f"missing API credential for {provider}; expected one of {candidates}"
    )


def construct_first_party_client(
    provider: str, env: Mapping[str, str] | None = None
) -> Any:
    """Construct one SDK client without making a network request."""

    env = env or os.environ
    api_key = _require_key(provider, env)
    if provider == "anthropic":
        try:
            from anthropic import AsyncAnthropic
        except ImportError as exc:
            raise ProviderConfigurationError("install the anthropic package") from exc
        return AsyncAnthropic(api_key=api_key)
    if provider == "google":
        try:
            from google import genai
        except ImportError as exc:
            raise ProviderConfigurationError("install the google-genai package") from exc
        return genai.Client(api_key=api_key)
    try:
        from openai import AsyncOpenAI
    except ImportError as exc:
        raise ProviderConfigurationError("install the openai package") from exc
    base_url = DIRECT_PROVIDER_SPECS[provider].base_url
    kwargs = {"api_key": api_key}
    if base_url:
        kwargs["base_url"] = base_url
    return AsyncOpenAI(**kwargs)


def construct_openrouter_client(env: Mapping[str, str] | None = None) -> Any:
    """Construct the single OpenRouter OpenAI-compatible client lazily."""

    materialized = env or os.environ
    api_key = str(materialized.get("OPENROUTER_API_KEY") or "")
    if not api_key:
        raise ProviderConfigurationError(
            "missing API credential for openrouter; expected OPENROUTER_API_KEY"
        )
    try:
        from openai import AsyncOpenAI
    except ImportError as exc:
        raise ProviderConfigurationError("install the openai package") from exc
    return AsyncOpenAI(api_key=api_key, base_url="https://openrouter.ai/api/v1")


def build_openrouter_adapter(
    *,
    provider: str,
    api_model: str,
    openrouter_canonical_slug: str,
    openrouter_provider: str,
    openrouter_provider_name: str,
    verified_api_model: bool,
    client: Any | None = None,
    env: Mapping[str, str] | None = None,
) -> DirectProviderAdapter:
    """Build one exact-model adapter through a pinned OpenRouter route."""

    if provider not in DIRECT_PROVIDER_SPECS:
        raise ProviderConfigurationError(f"unsupported study provider: {provider}")
    if not openrouter_provider.strip():
        raise ProviderConfigurationError("openrouter_provider must be nonempty")
    if not openrouter_canonical_slug.strip() or not openrouter_provider_name.strip():
        raise ProviderConfigurationError(
            "OpenRouter canonical slug and provider name must be nonempty"
        )
    if client is None:
        client = construct_openrouter_client(env)
    spec = ProviderSpec(
        provider=provider,
        intended_model_label=DIRECT_PROVIDER_SPECS[provider].intended_model_label,
        env_key="OPENROUTER_API_KEY",
        wire_protocol="openrouter_chat_completions",
        max_output_field="max_tokens",
        reasoning_field="reasoning",
        base_url="https://openrouter.ai/api/v1",
    )

    async def caller(*, payload, timeout_seconds, idempotency_key):
        request = dict(payload)
        extra_body = dict(request.pop("extra_body", {}))
        extra_body["provider"] = {
            "only": [openrouter_provider],
            "allow_fallbacks": False,
            "require_parameters": True,
        }
        request["extra_body"] = extra_body
        return await client.chat.completions.create(
            **request,
            timeout=timeout_seconds,
            extra_headers={"Idempotency-Key": idempotency_key},
        )

    def parser(response: Any) -> ProviderResult:
        parsed = _openrouter_parser(response)
        response_model = str(parsed.provider_metadata.get("response_model") or "")
        if response_model not in {api_model, openrouter_canonical_slug}:
            raise ProviderConfigurationError(
                "OpenRouter response model substitution refused: "
                f"configured={api_model!r} canonical={openrouter_canonical_slug!r} "
                f"returned={response_model!r}"
            )
        upstream = str(parsed.provider_metadata.get("upstream_provider") or "")
        if upstream != openrouter_provider_name:
            raise ProviderConfigurationError(
                "OpenRouter upstream route substitution refused: "
                f"configured={openrouter_provider_name!r} returned={upstream!r}"
            )
        return parsed

    return DirectProviderAdapter(
        spec=spec,
        api_model=api_model,
        caller=caller,
        verified_api_model=verified_api_model,
        result_parser=parser,
    )


def build_first_party_adapter(
    *,
    provider: str,
    api_model: str,
    verified_api_model: bool,
    client: Any | None = None,
    env: Mapping[str, str] | None = None,
) -> DirectProviderAdapter:
    """Build a lazy direct-provider adapter for one documented API route."""

    if provider not in DIRECT_PROVIDER_SPECS:
        raise ProviderConfigurationError(f"unsupported provider: {provider}")
    spec = DIRECT_PROVIDER_SPECS[provider]
    if client is None:
        client = construct_first_party_client(provider, env or os.environ)

    if provider == "openai":
        async def caller(*, payload, timeout_seconds, idempotency_key):
            request = dict(payload)
            request["input"] = request.pop("messages")
            return await client.responses.create(
                **request,
                timeout=timeout_seconds,
                extra_headers={"Idempotency-Key": idempotency_key},
            )

        parser = _openai_responses_parser
    elif provider == "anthropic":
        async def caller(*, payload, timeout_seconds, idempotency_key):
            request = dict(payload)
            messages = request.pop("messages")
            system_parts = [item["content"] for item in messages if item["role"] == "system"]
            request["messages"] = [item for item in messages if item["role"] != "system"]
            request["system"] = "\n\n".join(system_parts)
            return await client.messages.create(
                **request,
                timeout=timeout_seconds,
                extra_headers={"Idempotency-Key": idempotency_key},
            )

        parser = _anthropic_parser
    elif provider == "google":
        async def caller(*, payload, timeout_seconds, idempotency_key):
            del timeout_seconds, idempotency_key
            request = dict(payload)
            model = request.pop("model")
            messages = request.pop("messages")
            max_output = request.pop("max_output_tokens")
            system_parts = [item["content"] for item in messages if item["role"] == "system"]
            contents = [
                {
                    "role": "model" if item["role"] == "assistant" else "user",
                    "parts": [{"text": item["content"]}],
                }
                for item in messages
                if item["role"] != "system"
            ]
            config = {
                "system_instruction": "\n\n".join(system_parts),
                "max_output_tokens": max_output,
            }
            config.update(request)
            return await client.aio.models.generate_content(
                model=model, contents=contents, config=config
            )

        parser = _google_parser
    else:
        async def caller(*, payload, timeout_seconds, idempotency_key):
            return await client.chat.completions.create(
                **payload,
                timeout=timeout_seconds,
                extra_headers={"Idempotency-Key": idempotency_key},
            )

        parser = _chat_completions_parser

    return DirectProviderAdapter(
        spec=spec,
        api_model=api_model,
        caller=caller,
        verified_api_model=verified_api_model,
        result_parser=parser,
    )


__all__ = [
    "build_first_party_adapter",
    "build_openrouter_adapter",
    "construct_first_party_client",
    "construct_openrouter_client",
]
