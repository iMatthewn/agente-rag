from __future__ import annotations

from agente_rag.domain import AgentState, EventKind
from agente_rag.trace import TraceRecorder


def test_secuencia_y_serializacion() -> None:
    trace = TraceRecorder()
    first = trace.add(
        AgentState.INICIO,
        EventKind.INICIO,
        step=0,
        detail="inicio",
        data={"a": 1},
    )
    second = trace.add(
        AgentState.PENSANDO,
        EventKind.LLM,
        step=1,
        detail="modelo",
        latency_ms=12.345,
    )
    assert first.sequence == 1
    assert second.sequence == 2
    assert len(trace) == 2
    assert trace.events[0].state is AgentState.INICIO
    payload = second.to_dict()
    assert payload["estado"] == "pensando"
    assert payload["tipo"] == "llm"
    assert payload["latencia_ms"] == 12.3
    assert "timestamp" in payload
