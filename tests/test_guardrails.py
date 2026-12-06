from __future__ import annotations

import pytest
from pydantic import BaseModel

from agente_rag.guardrails import (
    CallBudget,
    GuardrailError,
    RepeatedCalls,
    canonical_key,
    validate_arguments,
    validate_question,
)
from agente_rag.tools import BaseTool, ToolResult


class Args(BaseModel):
    texto: str


class Tool(BaseTool):
    def __init__(self) -> None:
        self.name = "demo"
        self.description = "demo"
        self.args_model = Args

    async def run(self, args: BaseModel, registry: object) -> ToolResult:
        del args, registry
        return ToolResult(content="ok")


def test_pregunta_valida_y_normalizada() -> None:
    assert validate_question("  hola  ", 10) == "hola"


@pytest.mark.parametrize("question", ["", "   "])
def test_pregunta_vacia(question: str) -> None:
    with pytest.raises(GuardrailError, match="vacía"):
        validate_question(question, 10)


def test_pregunta_demasiado_larga() -> None:
    with pytest.raises(GuardrailError, match="máximo"):
        validate_question("x" * 11, 10)


def test_argumentos_validos() -> None:
    tool = Tool()
    parsed = validate_arguments({"texto": "hola"}, tool, 100)
    assert isinstance(parsed, Args)
    assert parsed.texto == "hola"


def test_argumentos_invalidos() -> None:
    with pytest.raises(GuardrailError) as exc:
        validate_arguments({}, Tool(), 100)
    assert exc.value.code == "argumentos_invalidos"
    assert "texto" in str(exc.value)


def test_argumentos_demasiado_largos() -> None:
    with pytest.raises(GuardrailError) as exc:
        validate_arguments({"texto": "x" * 100}, Tool(), 10)
    assert exc.value.code == "argumentos_demasiado_largos"


def test_budget() -> None:
    budget = CallBudget(2)
    budget.consume()
    budget.consume()
    with pytest.raises(GuardrailError) as exc:
        budget.consume()
    assert exc.value.code == "limite_herramientas"


def test_repeated_calls() -> None:
    calls = RepeatedCalls()
    assert calls.get("a") is None
    calls.remember("a", "resultado")
    assert calls.get("a") == "resultado"
    assert len(calls) == 1


def test_canonical_key_ignora_orden() -> None:
    assert canonical_key("eco", {"a": 1, "b": 2}) == canonical_key("eco", {"b": 2, "a": 1})
    assert canonical_key("eco", {"a": 1}) != canonical_key("otra", {"a": 1})
