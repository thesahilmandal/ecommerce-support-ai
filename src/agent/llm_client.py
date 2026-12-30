import time
from typing import Any, Protocol

from openai import OpenAI
from pydantic import BaseModel, Field

from src.core.config import Settings, get_settings
from src.router.classifier import RouteTier


class ToolCallRequest(BaseModel):
    """Normalized function-call request emitted by an LLM turn."""

    id: str
    name: str
    raw_arguments: str


class TokenUsage(BaseModel):
    """Normalized token accounting returned by an OpenAI-compatible provider."""

    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)


class LLMResponse(BaseModel):
    """Normalized provider-agnostic completion payload for orchestration and audit traces."""

    model: str
    text: str = ""
    tool_calls: list[ToolCallRequest] = Field(default_factory=list)
    finish_reason: str | None = None
    usage: TokenUsage = Field(default_factory=TokenUsage)
    latency_ms: float = Field(ge=0.0)


class LLMClientProtocol(Protocol):
    """Minimal contract implemented by both OpenAICompatibleLLMClient and test mocks."""

    fast_model: str
    complex_model: str

    def select_model(self, route_tier: RouteTier | str) -> str: ...

    def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str | None = None,
        route_tier: RouteTier | str | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> LLMResponse: ...


class OpenAICompatibleLLMClient:
    """Universal OpenAI-compatible client working with local Ollama or external providers."""

    def __init__(
        self,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        fast_model: str | None = None,
        complex_model: str | None = None,
        timeout_seconds: float = 60.0,
        max_retries: int = 1,
        settings: Settings | None = None,
    ) -> None:
        cfg = settings or get_settings()
        self.base_url = base_url or cfg.llm_base_url
        self.api_key = api_key or cfg.llm_api_key
        self.fast_model = fast_model or cfg.fast_model
        self.complex_model = complex_model or cfg.complex_model
        self._client = OpenAI(
            base_url=self.base_url,
            api_key=self.api_key,
            timeout=timeout_seconds,
            max_retries=max_retries,
        )

    def select_model(self, route_tier: RouteTier | str) -> str:
        """Select FAST_MODEL or COMPLEX_MODEL based on Phase 4 router tier."""
        tier_value = route_tier.value if isinstance(route_tier, RouteTier) else str(route_tier)
        if tier_value == RouteTier.COMPLEX_PATH.value:
            return self.complex_model
        return self.fast_model

    def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str | None = None,
        route_tier: RouteTier | str | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        """Execute one chat completion turn and return a normalized LLMResponse."""
        if not messages:
            raise ValueError("messages cannot be empty.")

        chosen_model = model or (
            self.select_model(route_tier) if route_tier is not None else self.fast_model
        )

        request_kwargs: dict[str, Any] = {
            "model": chosen_model,
            "messages": messages,
            "temperature": temperature,
        }
        if max_tokens is not None:
            request_kwargs["max_tokens"] = max_tokens
        if tools:
            request_kwargs["tools"] = tools
            if tool_choice is not None:
                request_kwargs["tool_choice"] = tool_choice

        started = time.perf_counter()
        raw_response = self._client.chat.completions.create(**request_kwargs)
        elapsed_ms = (time.perf_counter() - started) * 1000.0

        choice = raw_response.choices[0]
        message = choice.message

        parsed_tool_calls: list[ToolCallRequest] = []
        for idx, tc in enumerate(message.tool_calls or []):
            function_payload = getattr(tc, "function", None)
            if function_payload is None:
                continue
            call_id = getattr(tc, "id", None) or f"call_{idx}"
            raw_args = getattr(function_payload, "arguments", None)
            parsed_tool_calls.append(
                ToolCallRequest(
                    id=str(call_id),
                    name=str(function_payload.name),
                    raw_arguments=raw_args if isinstance(raw_args, str) else "{}",
                )
            )

        raw_usage = raw_response.usage
        usage = TokenUsage(
            prompt_tokens=int(getattr(raw_usage, "prompt_tokens", 0) or 0),
            completion_tokens=int(getattr(raw_usage, "completion_tokens", 0) or 0),
            total_tokens=int(getattr(raw_usage, "total_tokens", 0) or 0),
        )

        return LLMResponse(
            model=str(raw_response.model or chosen_model),
            text=(message.content or "").strip(),
            tool_calls=parsed_tool_calls,
            finish_reason=choice.finish_reason,
            usage=usage,
            latency_ms=round(elapsed_ms, 2),
        )

    def close(self) -> None:
        """Close the underlying HTTP connection pool."""
        self._client.close()
