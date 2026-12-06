"""Guardrails del bucle.

No son un adorno: cada uno evita una forma concreta de fallo. El límite de pasos corta
bucles; el de herramientas corta el gasto; la lista blanca impide que un modelo invente
una herramienta; la validación de argumentos impide que un JSON raro llegue al código; y
el detector de repeticiones evita pagar dos veces por la misma consulta.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from pydantic import BaseModel, ValidationError

from agente_rag.tools import BaseTool


class GuardrailError(RuntimeError):
    """Violación de un límite, con un código estable para la traza."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


def validate_question(question: str, max_chars: int) -> str:
    """Normaliza y valida la pregunta antes de gastar una llamada al modelo."""

    cleaned = question.strip()
    if not cleaned:
        raise GuardrailError("pregunta_vacia", "la pregunta no puede estar vacía")
    if len(cleaned) > max_chars:
        raise GuardrailError(
            "pregunta_larga",
            f"la pregunta supera el máximo de {max_chars} caracteres",
        )
    return cleaned


def validate_arguments(
    raw: Mapping[str, Any],
    tool: BaseTool,
    max_chars: int,
) -> BaseModel:
    """Serializa, limita y valida los argumentos contra el esquema de la herramienta."""

    try:
        serialized = json.dumps(dict(raw), ensure_ascii=False, default=str)
    except (TypeError, ValueError) as exc:
        raise GuardrailError(
            "argumentos_invalidos", f"no se pudieron serializar los argumentos: {exc}"
        ) from exc

    if len(serialized) > max_chars:
        raise GuardrailError(
            "argumentos_demasiado_largos",
            f"los argumentos superan {max_chars} caracteres",
        )

    try:
        return tool.validate(raw)
    except ValidationError as exc:
        errors = exc.errors()
        if errors:
            first = errors[0]
            location = ".".join(str(part) for part in first["loc"]) or "argumentos"
            reason = str(first["msg"])
        else:
            location = "argumentos"
            reason = "no cumplen el esquema"
        raise GuardrailError(
            "argumentos_invalidos",
            f"{tool.name}: {location} {reason}",
        ) from exc


def canonical_key(name: str, arguments: Mapping[str, Any]) -> str:
    """Clave estable para detectar la misma llamada repetida."""

    return name + "|" + json.dumps(dict(arguments), sort_keys=True, ensure_ascii=False, default=str)


class CallBudget:
    """Cuenta las llamadas ejecutadas y falla al superar el presupuesto."""

    def __init__(self, max_calls: int) -> None:
        self.max_calls = max_calls
        self.used = 0

    def consume(self) -> None:
        if self.used >= self.max_calls:
            raise GuardrailError(
                "limite_herramientas",
                f"se alcanzó el máximo de {self.max_calls} llamadas a herramientas",
            )
        self.used += 1


class RepeatedCalls:
    """Cachea la observación de cada llamada para no repetirla."""

    def __init__(self) -> None:
        self._results: dict[str, str] = {}

    def get(self, key: str) -> str | None:
        return self._results.get(key)

    def remember(self, key: str, content: str) -> None:
        self._results[key] = content

    def __len__(self) -> int:
        return len(self._results)
