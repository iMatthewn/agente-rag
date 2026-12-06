from __future__ import annotations

import json

import pytest
from asistente_rag.rag.prompts import NO_ANSWER

from agente_rag.agent import FINALIZE_PROMPT, SYSTEM_PROMPT, Agent
from agente_rag.config import Settings
from agente_rag.domain import AgentState, EventKind
from agente_rag.provider import ParsedToolCall, ToolCompletion
from agente_rag.tools import ToolError
from tests.fakes import (
    FakeProvider,
    FakeTool,
    final_answer,
    make_result,
    tool_call,
)


def _agent(provider: FakeProvider, settings: Settings, *tools: FakeTool) -> Agent:
    return Agent(provider, list(tools) or [FakeTool()], settings)


async def test_respuesta_directa_sin_herramientas(settings: Settings) -> None:
    provider = FakeProvider([final_answer("La respuesta es 42.")])
    agent = _agent(provider, settings)
    result = await agent.run("¿Cuál es la respuesta?")
    assert result.answer == "La respuesta es 42."
    assert result.steps == 1
    assert result.tool_calls == 0
    assert result.stopped_reason == "respuesta"
    assert result.error is None
    assert result.prompt_tokens == 10
    assert result.completion_tokens == 5
    assert result.total_tokens == 15
    states = [event.state for event in result.trace]
    assert AgentState.INICIO in states
    assert AgentState.PENSANDO in states
    assert AgentState.RESPONDIENDO in states
    assert states[-1] is AgentState.TERMINADO
    assert provider.calls[0][0]["content"] == SYSTEM_PROMPT


async def test_ciclo_herramienta_y_respuesta(settings: Settings) -> None:
    provider = FakeProvider(
        [
            tool_call("eco", call_id="call_1"),
            final_answer("El resultado es eco:ok [1]."),
        ]
    )
    tool = FakeTool(cite=True)
    agent = _agent(provider, settings, tool)
    result = await agent.run("Usa la herramienta.")
    assert result.answer == "El resultado es eco:ok [1]."
    assert result.steps == 2
    assert result.tool_calls == 1
    assert result.tool_executions[0].ok is True
    assert result.tool_executions[0].name == "eco"
    assert [citation.n for citation in result.citations] == [1]
    assert len(result.all_sources) == 1
    assert "eco:ok" in result.context
    kinds = [event.kind for event in result.trace]
    assert EventKind.HERRAMIENTA in kinds
    assert EventKind.OBSERVACION in kinds
    # El mensaje del asistente con la llamada y la observación vuelven al modelo.
    second_call = provider.calls[1]
    assert second_call[-1]["role"] == "tool"
    assert second_call[-1]["tool_call_id"] == "call_1"
    assert "eco:ok" in second_call[-1]["content"]


async def test_repara_citas_ausentes(settings: Settings) -> None:
    provider = FakeProvider(
        [
            tool_call("eco", call_id="call_1"),
            final_answer("Respuesta sin cita."),
            final_answer("Respuesta con cita [1]."),
        ]
    )
    tool = FakeTool(cite=True)
    result = await _agent(provider, settings, tool).run("Cita la fuente.")
    assert result.answer == "Respuesta con cita [1]."
    assert [citation.n for citation in result.citations] == [1]
    assert len(provider.calls) == 3
    assert any("reparación de citas" in event.detail for event in result.trace)
    repair_messages = provider.calls[2]
    assert repair_messages[-2]["role"] == "assistant"
    assert "Fuentes disponibles" in repair_messages[-1]["content"]


async def test_no_repara_citas_si_es_negativa(settings: Settings) -> None:
    provider = FakeProvider(
        [
            tool_call("eco", call_id="call_1"),
            final_answer(NO_ANSWER),
        ]
    )
    result = await _agent(provider, settings, FakeTool(cite=True)).run("No hay evidencia.")
    assert result.answer == NO_ANSWER
    assert len(provider.calls) == 2


async def test_no_repara_citas_sin_fuentes(settings: Settings) -> None:
    provider = FakeProvider([final_answer("Respuesta sin fuentes.")])
    result = await _agent(provider, settings).run("Sin herramientas.")
    assert result.answer == "Respuesta sin fuentes."
    assert len(provider.calls) == 1


async def test_reparacion_vacia_conserva_la_respuesta(settings: Settings) -> None:
    provider = FakeProvider(
        [
            tool_call("eco", call_id="call_1"),
            final_answer("Respuesta sin cita."),
            final_answer("   "),
        ]
    )
    result = await _agent(provider, settings, FakeTool(cite=True)).run("Cita.")
    assert result.answer == "Respuesta sin cita."
    assert any("se descartó" in event.detail for event in result.trace)


async def test_reparacion_que_es_negativa_conserva_la_respuesta(
    settings: Settings,
) -> None:
    provider = FakeProvider(
        [
            tool_call("eco", call_id="call_1"),
            final_answer("Respuesta sin cita."),
            final_answer(NO_ANSWER),
        ]
    )
    result = await _agent(provider, settings, FakeTool(cite=True)).run("Cita.")
    assert result.answer == "Respuesta sin cita."
    assert any("se descartó" in event.detail for event in result.trace)


async def test_llamada_repetida_se_reutiliza(settings: Settings) -> None:
    provider = FakeProvider(
        [
            tool_call("eco", call_id="call_1"),
            tool_call("eco", call_id="call_2"),
            final_answer("eco:ok"),
        ]
    )
    tool = FakeTool()
    agent = _agent(provider, settings, tool)
    result = await agent.run("Repite la llamada.")
    assert result.tool_calls == 1
    assert result.steps == 3
    assert any(event.kind is EventKind.GUARDRAIL for event in result.trace)
    assert any("repetida" in event.detail for event in result.trace)


async def test_herramienta_desconocida(settings: Settings) -> None:
    provider = FakeProvider(
        [
            tool_call("inventada", call_id="call_x"),
            final_answer("No pude usar la herramienta."),
        ]
    )
    agent = _agent(provider, settings)
    result = await agent.run("Llama a algo inexistente.")
    assert result.tool_executions[0].ok is False
    assert "desconocida" in (result.tool_executions[0].error or "")
    assert any("desconocida" in event.detail for event in result.trace)


async def test_argumentos_ilegibles(settings: Settings) -> None:
    raw = ParsedToolCall(
        id="call_bad",
        name="eco",
        arguments={},
        raw_arguments="{no es json",
        error="argumentos JSON inválidos",
    )
    completion = ToolCompletion(
        text="",
        tool_calls=[raw],
        assistant_message={
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_bad",
                    "type": "function",
                    "function": {"name": "eco", "arguments": "{no es json"},
                }
            ],
        },
        model="fake",
        prompt_tokens=1,
        completion_tokens=1,
        latency_ms=1.0,
    )
    provider = FakeProvider([completion, final_answer("Fin.")])
    result = await _agent(provider, settings).run("Argumentos rotos.")
    assert result.tool_executions[0].ok is False
    assert result.tool_executions[0].error == "argumentos JSON inválidos"
    assert any("ilegibles" in event.detail for event in result.trace)


async def test_argumentos_invalidos_por_esquema(settings: Settings) -> None:
    provider = FakeProvider(
        [
            tool_call("eco", {"texto": ["no es texto"]}, call_id="call_1"),
            final_answer("Fin."),
        ]
    )
    result = await _agent(provider, settings).run("Argumentos incompletos.")
    assert result.tool_executions[0].ok is False
    assert "texto" in (result.tool_executions[0].error or "")


async def test_herramienta_que_falla(settings: Settings) -> None:
    provider = FakeProvider(
        [
            tool_call("eco", call_id="call_1"),
            final_answer("La herramienta falló."),
        ]
    )
    tool = FakeTool(error="boom")
    result = await _agent(provider, settings, tool).run("Falla.")
    assert result.tool_executions[0].ok is False
    assert result.tool_executions[0].error == "boom"
    assert any(event.kind is EventKind.ERROR for event in result.trace)


async def test_herramienta_que_expira(settings: Settings) -> None:
    quick = settings.model_copy(update={"tool_timeout_s": 0.01})
    provider = FakeProvider(
        [
            tool_call("eco", call_id="call_1"),
            final_answer("Se agotó el tiempo."),
        ]
    )
    tool = FakeTool(delay=0.2)
    result = await _agent(provider, quick, tool).run("Espera.")
    assert result.tool_executions[0].ok is False
    assert result.tool_executions[0].error == "timeout"
    assert any("agotó el tiempo" in event.detail for event in result.trace)


async def test_limite_de_pasos_cierra_sin_herramientas(settings: Settings) -> None:
    limited = settings.model_copy(update={"max_steps": 1})
    provider = FakeProvider(
        [
            tool_call("eco", call_id="call_1"),
            final_answer("Respuesta de cierre."),
        ]
    )
    result = await _agent(provider, limited).run("No converjas.")
    assert result.stopped_reason == "max_pasos"
    assert result.answer == "Respuesta de cierre."
    # La segunda llamada de cierre no lleva herramientas ni las definiciones.
    assert provider.calls[1][-1]["content"] == FINALIZE_PROMPT
    assert any("límite de pasos" in event.detail for event in result.trace)


async def test_limite_de_herramientas(settings: Settings) -> None:
    limited = settings.model_copy(update={"max_tool_calls": 1})
    first = tool_call("eco", call_id="call_1")
    second = ParsedToolCall(
        id="call_2",
        name="eco",
        arguments={"texto": "otro"},
        raw_arguments=json.dumps({"texto": "otro"}),
    )
    multiple = ToolCompletion(
        text="",
        tool_calls=[*first.tool_calls, second],
        assistant_message={
            "role": "assistant",
            "content": "",
            "tool_calls": [
                *first.assistant_message["tool_calls"],
                {
                    "id": "call_2",
                    "type": "function",
                    "function": {
                        "name": "eco",
                        "arguments": json.dumps({"texto": "otro"}),
                    },
                },
            ],
        },
        model="fake",
        prompt_tokens=1,
        completion_tokens=1,
        latency_ms=1.0,
    )
    provider = FakeProvider([multiple, final_answer("Fin.")])
    result = await _agent(provider, limited).run("Muchas herramientas.")
    assert result.stopped_reason == "max_herramientas"
    assert result.tool_calls == 1
    assert any("límite de herramientas" in event.detail for event in result.trace)


async def test_respuesta_vacia_es_guardrail(settings: Settings) -> None:
    provider = FakeProvider([final_answer("   ")])
    result = await _agent(provider, settings).run("Responde algo.")
    assert result.error is not None
    assert "vacía" in result.error
    assert result.stopped_reason == "guardrail"
    assert result.answer == ""


async def test_pregunta_demasiado_larga(settings: Settings) -> None:
    short = settings.model_copy(update={"max_question_chars": 10})
    result = await _agent(FakeProvider([]), short).run("x" * 11)
    assert result.error is not None
    assert "máximo" in result.error
    assert result.stopped_reason == "guardrail"
    assert result.steps == 0


async def test_pregunta_vacia(settings: Settings) -> None:
    result = await _agent(FakeProvider([]), settings).run("   ")
    assert result.error is not None
    assert "vacía" in result.error


async def test_fallo_del_proveedor(settings: Settings) -> None:
    provider = FakeProvider([])
    result = await _agent(provider, settings).run("Pregunta.")
    assert result.stopped_reason == "error"
    assert result.error is not None
    assert "RuntimeError" in result.error


async def test_cierre_sin_respuesta_usa_negativa(settings: Settings) -> None:
    limited = settings.model_copy(update={"max_steps": 1})
    provider = FakeProvider(
        [
            tool_call("eco", call_id="call_1"),
            final_answer("   "),
        ]
    )
    result = await _agent(provider, limited).run("Sin respuesta.")
    assert result.stopped_reason == "sin_respuesta"
    assert result.answer
    assert any("negativa explícita" in event.detail for event in result.trace)


def test_construccion_valida_herramientas(settings: Settings) -> None:
    agent = Agent(FakeProvider([]), [FakeTool(name="b"), FakeTool(name="a")], settings)
    assert agent.tool_names == ["a", "b"]
    definitions = agent.tool_definitions()
    assert definitions[0]["type"] == "function"
    assert {definition["function"]["name"] for definition in definitions} == {"a", "b"}


def test_rechaza_herramientas_duplicadas(settings: Settings) -> None:
    with pytest.raises(ValueError, match="duplicada"):
        Agent(FakeProvider([]), [FakeTool(), FakeTool()], settings)


def test_rechaza_agente_sin_herramientas(settings: Settings) -> None:
    with pytest.raises(ValueError, match="al menos una"):
        Agent(FakeProvider([]), [], settings)


def test_tool_error_expone_mensaje() -> None:
    error = ToolError("no se pudo")
    assert str(error) == "no se pudo"


def test_make_result_es_serializable() -> None:
    payload = make_result("hola").to_dict()
    assert payload["respuesta"] == "hola"
    assert payload["motivo_fin"] == "respuesta"
