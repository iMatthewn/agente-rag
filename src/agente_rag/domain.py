"""Modelos del agente: estados, eventos, citas y resultado final.

Todo lo que el usuario ve está en español. Los modelos son inmutables para que una
traza no pueda cambiar después de haberse emitido.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any


class AgentState(StrEnum):
    """Estados explícitos del bucle. La traza siempre indica en cuál está."""

    INICIO = "inicio"
    PENSANDO = "pensando"
    EJECUTANDO = "ejecutando"
    OBSERVANDO = "observando"
    RESPONDIENDO = "respondiendo"
    TERMINADO = "terminado"
    ABORTADO = "abortado"


class EventKind(StrEnum):
    """Tipo de evento, para filtrar la traza sin interpretar el texto."""

    INICIO = "inicio"
    LLM = "llm"
    HERRAMIENTA = "herramienta"
    OBSERVACION = "observacion"
    GUARDRAIL = "guardrail"
    RESPUESTA = "respuesta"
    ERROR = "error"


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


@dataclass(frozen=True, slots=True)
class Citation:
    """Fuente numerada que el modelo puede citar como ``[n]``."""

    n: int
    title: str
    source: str
    page: int | None
    excerpt: str
    distance: float | None = None
    kind: str = "fragmento"

    def to_dict(self) -> dict[str, Any]:
        return {
            "n": self.n,
            "titulo": self.title,
            "fuente": self.source,
            "pagina": self.page,
            "fragmento": self.excerpt,
            "distancia": None if self.distance is None else round(self.distance, 4),
            "tipo": self.kind,
        }


@dataclass(frozen=True, slots=True)
class AgentEvent:
    """Un paso observable de la ejecución."""

    sequence: int
    state: AgentState
    kind: EventKind
    step: int
    detail: str
    data: dict[str, Any] = field(default_factory=dict)
    latency_ms: float | None = None
    timestamp: str = field(default_factory=utc_now)

    def to_dict(self) -> dict[str, Any]:
        return {
            "secuencia": self.sequence,
            "estado": self.state.value,
            "tipo": self.kind.value,
            "paso": self.step,
            "detalle": self.detail,
            "datos": self.data,
            "latencia_ms": None if self.latency_ms is None else round(self.latency_ms, 1),
            "timestamp": self.timestamp,
        }


@dataclass(frozen=True, slots=True)
class ToolExecution:
    """Registro resumido de una llamada a herramienta."""

    name: str
    arguments: dict[str, Any]
    ok: bool
    content_preview: str
    latency_ms: float
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "herramienta": self.name,
            "argumentos": self.arguments,
            "ok": self.ok,
            "vista": self.content_preview,
            "latencia_ms": round(self.latency_ms, 1),
            "error": self.error,
        }


@dataclass(frozen=True, slots=True)
class AgentResult:
    """Respuesta final más todo lo necesario para auditarla."""

    question: str
    answer: str
    citations: list[Citation]
    all_sources: list[Citation]
    trace: list[AgentEvent]
    steps: int
    tool_calls: int
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float
    stopped_reason: str
    tool_executions: list[ToolExecution] = field(default_factory=list)
    context: str = ""
    error: str | None = None

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    @property
    def succeeded(self) -> bool:
        return self.error is None and bool(self.answer.strip())

    def to_dict(self) -> dict[str, Any]:
        return {
            "pregunta": self.question,
            "respuesta": self.answer,
            "fuentes": [citation.to_dict() for citation in self.citations],
            "fuentes_disponibles": [citation.to_dict() for citation in self.all_sources],
            "traza": [event.to_dict() for event in self.trace],
            "pasos": self.steps,
            "llamadas_herramientas": self.tool_calls,
            "tokens_prompt": self.prompt_tokens,
            "tokens_completion": self.completion_tokens,
            "tokens_totales": self.total_tokens,
            "latencia_ms": round(self.latency_ms, 1),
            "motivo_fin": self.stopped_reason,
            "error": self.error,
        }
