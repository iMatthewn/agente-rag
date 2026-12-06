"""Grabador de trazas.

La traza es la prueba de que el agente hizo lo que dice que hizo: cada evento lleva
secuencia, estado, paso, detalle y latencia. Es un dato del producto, no un log de
depuración que se pueda apagar sin consecuencias.
"""

from __future__ import annotations

from typing import Any

from agente_rag.domain import AgentEvent, AgentState, EventKind


class TraceRecorder:
    """Acumula eventos en orden y asigna la secuencia."""

    def __init__(self) -> None:
        self._events: list[AgentEvent] = []

    def add(
        self,
        state: AgentState,
        kind: EventKind,
        step: int,
        detail: str,
        data: dict[str, Any] | None = None,
        *,
        latency_ms: float | None = None,
    ) -> AgentEvent:
        event = AgentEvent(
            sequence=len(self._events) + 1,
            state=state,
            kind=kind,
            step=step,
            detail=detail,
            data=data or {},
            latency_ms=latency_ms,
        )
        self._events.append(event)
        return event

    @property
    def events(self) -> list[AgentEvent]:
        return list(self._events)

    def __len__(self) -> int:
        return len(self._events)
