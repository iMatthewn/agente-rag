"""Proveedor compatible con OpenAI que habla *tool calling* nativo.

El proyecto 1 abstrae una llamada de chat de un solo turno. Un agente necesita algo
más: enviar definiciones de herramientas, recibir llamadas estructuradas y devolver
observaciones con el mismo ``tool_call_id``. Este módulo añade esa capacidad sin
romper el proveedor original.
"""

from __future__ import annotations

import json
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, cast

from asistente_rag.config import ProviderName
from asistente_rag.providers.base import LLMProvider
from asistente_rag.providers.factory import ConfigurationError, build_provider
from openai import AsyncOpenAI
from openai.types.chat import ChatCompletion, ChatCompletionMessageParam

from agente_rag.config import Settings


@dataclass(frozen=True, slots=True)
class ToolDefinition:
    """Contrato que se envía al modelo."""

    name: str
    description: str
    parameters: dict[str, Any]

    def to_openai(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


@dataclass(frozen=True, slots=True)
class ParsedToolCall:
    """Llamada ya normalizada, con el JSON de argumentos interpretado."""

    id: str
    name: str
    arguments: dict[str, Any]
    raw_arguments: str
    error: str | None = None


@dataclass(frozen=True, slots=True)
class ToolCompletion:
    text: str
    tool_calls: list[ParsedToolCall]
    assistant_message: dict[str, Any]
    model: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


def _parse_arguments(raw: object) -> tuple[dict[str, Any], str, str | None]:
    """Acepta el string del SDK y el objeto que devuelven algunas variantes."""

    if isinstance(raw, dict):
        arguments = {str(key): value for key, value in raw.items()}
        return arguments, json.dumps(arguments, ensure_ascii=False), None

    text = raw if isinstance(raw, str) else ""
    if not text.strip():
        return {}, "", "la llamada no incluyó argumentos"

    try:
        decoded = json.loads(text)
    except json.JSONDecodeError as exc:
        return {}, text, f"argumentos JSON inválidos: {exc}"

    if not isinstance(decoded, dict):
        return {}, text, "los argumentos deben ser un objeto JSON"
    return {str(key): value for key, value in decoded.items()}, text, None


class ToolCallingProvider:
    """Cliente asíncrono con herramientas para Ollama, OpenRouter y OpenAI."""

    def __init__(
        self,
        *,
        name: str,
        base_url: str,
        api_key: str,
        model: str,
        timeout_s: float = 60.0,
        max_retries: int = 3,
        default_headers: dict[str, str] | None = None,
    ) -> None:
        self.name = name
        self.chat_model = model
        self._client = AsyncOpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=timeout_s,
            max_retries=max_retries,
            default_headers=default_headers,
        )

    async def chat(
        self,
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[ToolDefinition] = (),
        *,
        temperature: float = 0.0,
        max_tokens: int = 512,
    ) -> ToolCompletion:
        params: dict[str, Any] = {
            "model": self.chat_model,
            "messages": cast(
                list[ChatCompletionMessageParam],
                [dict(message) for message in messages],
            ),
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if tools:
            params["tools"] = [tool.to_openai() for tool in tools]
            params["tool_choice"] = "auto"

        started = time.perf_counter()
        response: ChatCompletion = await self._client.chat.completions.create(**params)
        latency_ms = (time.perf_counter() - started) * 1000
        message = response.choices[0].message

        parsed_calls: list[ParsedToolCall] = []
        serialized_calls: list[dict[str, Any]] = []
        for index, call in enumerate(message.tool_calls or []):
            function = getattr(call, "function", None)
            if function is None:
                continue
            arguments, raw_arguments, error = _parse_arguments(function.arguments)
            call_id = getattr(call, "id", None) or f"call_{index}"
            parsed_calls.append(
                ParsedToolCall(
                    id=call_id,
                    name=function.name,
                    arguments=arguments,
                    raw_arguments=raw_arguments,
                    error=error,
                )
            )
            serialized_calls.append(
                {
                    "id": call_id,
                    "type": "function",
                    "function": {
                        "name": function.name,
                        "arguments": raw_arguments or "{}",
                    },
                }
            )

        assistant_message: dict[str, Any] = {
            "role": "assistant",
            "content": message.content or "",
        }
        if serialized_calls:
            assistant_message["tool_calls"] = serialized_calls

        usage = response.usage
        return ToolCompletion(
            text=message.content or "",
            tool_calls=parsed_calls,
            assistant_message=assistant_message,
            model=response.model,
            prompt_tokens=usage.prompt_tokens if usage else 0,
            completion_tokens=usage.completion_tokens if usage else 0,
            latency_ms=latency_ms,
        )

    async def aclose(self) -> None:
        await self._client.close()


def _require_secret(value: object, env_var: str) -> str:
    getter = getattr(value, "get_secret_value", None)
    resolved = getter() if callable(getter) else None
    if not resolved:
        raise ConfigurationError(
            f"Falta {env_var} para este proveedor. Copia .env.example a .env y "
            f"define la variable, o expórtala en el entorno."
        )
    return str(resolved)


def build_tool_provider(settings: Settings) -> ToolCallingProvider:
    """Selecciona el backend de chat con herramientas."""

    match settings.llm_provider:
        case ProviderName.OLLAMA:
            return ToolCallingProvider(
                name="ollama",
                base_url=settings.ollama_base_url,
                api_key="ollama",
                model=settings.llm_model,
                timeout_s=settings.request_timeout_s,
                max_retries=settings.max_retries,
            )
        case ProviderName.OPENROUTER:
            return ToolCallingProvider(
                name="openrouter",
                base_url=settings.openrouter_base_url,
                api_key=_require_secret(settings.openrouter_api_key, "OPENROUTER_API_KEY"),
                model=settings.llm_model,
                timeout_s=settings.request_timeout_s,
                max_retries=settings.max_retries,
                default_headers={
                    "HTTP-Referer": "https://github.com/iMatthewn/agente-rag",
                    "X-Title": "agente-rag",
                },
            )
        case ProviderName.OPENAI:
            return ToolCallingProvider(
                name="openai",
                base_url=settings.openai_base_url or "https://api.openai.com/v1",
                api_key=_require_secret(settings.openai_api_key, "OPENAI_API_KEY"),
                model=settings.llm_model,
                timeout_s=settings.request_timeout_s,
                max_retries=settings.max_retries,
            )


def build_judge_provider(settings: Settings) -> LLMProvider:
    """El juez usa el mismo proveedor, con un modelo potencialmente distinto."""

    judge_settings = settings.model_copy(
        update={"llm_model": settings.judge_model or settings.llm_model}
    )
    return build_provider(judge_settings)


__all__ = [
    "ParsedToolCall",
    "ToolCallingProvider",
    "ToolCompletion",
    "ToolDefinition",
    "build_judge_provider",
    "build_tool_provider",
]
