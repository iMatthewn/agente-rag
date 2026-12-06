from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import pytest
from asistente_rag.config import ProviderName
from asistente_rag.providers.factory import ConfigurationError
from pydantic import SecretStr

from agente_rag.config import Settings
from agente_rag.provider import (
    ToolCallingProvider,
    ToolCompletion,
    ToolDefinition,
    _parse_arguments,
    build_judge_provider,
    build_tool_provider,
)


def test_parse_argumentos_dict() -> None:
    arguments, raw, error = _parse_arguments({"consulta": "rag"})
    assert arguments == {"consulta": "rag"}
    assert json.loads(raw) == {"consulta": "rag"}
    assert error is None


def test_parse_argumentos_json() -> None:
    arguments, raw, error = _parse_arguments('{"consulta": "rag"}')
    assert arguments == {"consulta": "rag"}
    assert raw == '{"consulta": "rag"}'
    assert error is None


def test_parse_argumentos_vacios() -> None:
    arguments, raw, error = _parse_arguments("   ")
    assert arguments == {}
    assert raw == ""
    assert error is not None
    assert "no incluyó" in error


def test_parse_argumentos_no_string() -> None:
    arguments, raw, error = _parse_arguments(None)
    assert arguments == {}
    assert raw == ""
    assert error is not None


def test_parse_argumentos_json_invalido() -> None:
    arguments, raw, error = _parse_arguments("{no}")
    assert arguments == {}
    assert raw == "{no}"
    assert error is not None
    assert "JSON inválidos" in error


def test_parse_argumentos_no_objeto() -> None:
    arguments, _raw, error = _parse_arguments("[1, 2]")
    assert arguments == {}
    assert error == "los argumentos deben ser un objeto JSON"


def test_definicion_openai() -> None:
    definition = ToolDefinition(
        name="demo",
        description="descripción",
        parameters={"type": "object", "properties": {}},
    )
    payload = definition.to_openai()
    assert payload["type"] == "function"
    assert payload["function"]["name"] == "demo"
    assert payload["function"]["parameters"] == {"type": "object", "properties": {}}


def test_tool_completion_suma_tokens() -> None:
    completion = ToolCompletion(
        text="",
        tool_calls=[],
        assistant_message={},
        model="fake",
        prompt_tokens=7,
        completion_tokens=3,
        latency_ms=1.0,
    )
    assert completion.total_tokens == 10


class _FakeCompletions:
    def __init__(self, response: object, captured: dict[str, Any]) -> None:
        self._response = response
        self._captured = captured

    async def create(self, **kwargs: Any) -> object:
        self._captured.update(kwargs)
        return self._response


class _FakeClient:
    def __init__(self, response: object, captured: dict[str, Any]) -> None:
        self.chat = SimpleNamespace(completions=_FakeCompletions(response, captured))
        self.closed = False

    async def close(self) -> None:
        self.closed = True


def _response(
    *,
    content: str | None = "hola",
    tool_calls: list[object] | None = None,
    usage: object | None = None,
) -> object:
    message = SimpleNamespace(content=content, tool_calls=tool_calls)
    return SimpleNamespace(
        choices=[SimpleNamespace(message=message)],
        model="modelo-falso",
        usage=usage,
    )


def _provider(response: object, captured: dict[str, Any]) -> ToolCallingProvider:
    provider = ToolCallingProvider(
        name="fake",
        base_url="http://localhost:1/v1",
        api_key="x",
        model="modelo",
    )
    provider._client = _FakeClient(response, captured)  # type: ignore[assignment]
    return provider


@pytest.mark.asyncio
async def test_chat_sin_herramientas() -> None:
    captured: dict[str, Any] = {}
    usage = SimpleNamespace(prompt_tokens=11, completion_tokens=4)
    provider = _provider(_response(usage=usage), captured)
    completion = await provider.chat([{"role": "user", "content": "hola"}])
    assert completion.text == "hola"
    assert completion.tool_calls == []
    assert completion.total_tokens == 15
    assert "tools" not in captured
    assert captured["messages"] == [{"role": "user", "content": "hola"}]


@pytest.mark.asyncio
async def test_chat_con_herramientas() -> None:
    captured: dict[str, Any] = {}
    call = SimpleNamespace(
        id="call_1",
        function=SimpleNamespace(name="buscar", arguments='{"consulta": "rag"}'),
    )
    provider = _provider(_response(content=None, tool_calls=[call]), captured)
    tools = [
        ToolDefinition(
            name="buscar",
            description="busca",
            parameters={"type": "object", "properties": {}},
        )
    ]
    completion = await provider.chat([{"role": "user", "content": "hola"}], tools)
    assert completion.text == ""
    assert captured["tool_choice"] == "auto"
    assert captured["tools"][0]["function"]["name"] == "buscar"
    parsed = completion.tool_calls[0]
    assert parsed.id == "call_1"
    assert parsed.name == "buscar"
    assert parsed.arguments == {"consulta": "rag"}
    assert completion.assistant_message["tool_calls"][0]["id"] == "call_1"


@pytest.mark.asyncio
async def test_chat_argumentos_dict_y_sin_id() -> None:
    captured: dict[str, Any] = {}
    call = SimpleNamespace(
        id=None,
        function=SimpleNamespace(name="buscar", arguments={"consulta": "rag"}),
    )
    provider = _provider(_response(tool_calls=[call]), captured)
    completion = await provider.chat([{"role": "user", "content": "hola"}])
    assert completion.tool_calls[0].id == "call_0"
    assert completion.tool_calls[0].arguments == {"consulta": "rag"}


@pytest.mark.asyncio
async def test_chat_ignora_llamadas_sin_function() -> None:
    captured: dict[str, Any] = {}
    custom = SimpleNamespace(id="x")
    provider = _provider(_response(tool_calls=[custom]), captured)
    completion = await provider.chat([{"role": "user", "content": "hola"}])
    assert completion.tool_calls == []
    assert "tool_calls" not in completion.assistant_message


@pytest.mark.asyncio
async def test_chat_cierra_cliente() -> None:
    captured: dict[str, Any] = {}
    provider = _provider(_response(), captured)
    await provider.aclose()
    assert provider._client.closed is True  # type: ignore[attr-defined]


def test_construye_ollama(settings: Settings) -> None:
    provider = build_tool_provider(settings)
    assert provider.name == "ollama"
    assert provider.chat_model == settings.llm_model


def test_construye_openrouter(settings: Settings) -> None:
    configured = settings.model_copy(
        update={
            "llm_provider": ProviderName.OPENROUTER,
            "openrouter_api_key": SecretStr("clave"),
        }
    )
    provider = build_tool_provider(configured)
    assert provider.name == "openrouter"


def test_openrouter_sin_clave(settings: Settings) -> None:
    configured = settings.model_copy(
        update={"llm_provider": ProviderName.OPENROUTER, "openrouter_api_key": None}
    )
    with pytest.raises(ConfigurationError, match="OPENROUTER_API_KEY"):
        build_tool_provider(configured)


def test_construye_openai(settings: Settings) -> None:
    configured = settings.model_copy(
        update={
            "llm_provider": ProviderName.OPENAI,
            "openai_api_key": SecretStr("clave"),
        }
    )
    provider = build_tool_provider(configured)
    assert provider.name == "openai"


def test_openai_sin_clave(settings: Settings) -> None:
    configured = settings.model_copy(
        update={"llm_provider": ProviderName.OPENAI, "openai_api_key": None}
    )
    with pytest.raises(ConfigurationError, match="OPENAI_API_KEY"):
        build_tool_provider(configured)


def test_juez_usa_modelo_propio(settings: Settings) -> None:
    configured = settings.model_copy(update={"judge_model": "juez-local"})
    judge = build_judge_provider(configured)
    assert judge.chat_model == "juez-local"


def test_juez_hereda_modelo(settings: Settings) -> None:
    configured = settings.model_copy(update={"judge_model": None})
    judge = build_judge_provider(configured)
    assert judge.chat_model == settings.llm_model
