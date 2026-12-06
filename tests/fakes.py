"""Dobles de prueba: sin red, sin Ollama y sin Chroma."""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from typing import Any

from asistente_rag.providers.base import Completion
from pydantic import BaseModel

from agente_rag.domain import (
    AgentEvent,
    AgentResult,
    AgentState,
    Citation,
    EventKind,
    ToolExecution,
)
from agente_rag.provider import ParsedToolCall, ToolCompletion
from agente_rag.tools import BaseTool, ToolError, ToolResult


@dataclass
class FakeProvider:
    """Devuelve respuestas guionizadas y guarda los mensajes recibidos."""

    responses: list[ToolCompletion]
    calls: list[list[dict[str, Any]]] = field(default_factory=list)
    name: str = "fake"
    chat_model: str = "fake-chat"
    embedding_model: str = "fake-embed"

    async def chat(
        self,
        messages: Any,
        tools: Any = (),
        *,
        temperature: float = 0.0,
        max_tokens: int = 512,
    ) -> ToolCompletion:
        del tools, temperature, max_tokens
        self.calls.append([dict(message) for message in messages])
        if not self.responses:
            raise RuntimeError("el guion no tiene más respuestas")
        return self.responses.pop(0)

    async def aclose(self) -> None:
        return None


def tool_call(
    name: str = "eco",
    arguments: dict[str, Any] | None = None,
    *,
    call_id: str = "call_1",
    text: str = "",
    prompt_tokens: int = 10,
    completion_tokens: int = 5,
) -> ToolCompletion:
    resolved = arguments if arguments is not None else {"texto": "ok"}
    raw = json.dumps(resolved, ensure_ascii=False)
    call = ParsedToolCall(
        id=call_id,
        name=name,
        arguments=resolved,
        raw_arguments=raw,
    )
    assistant = {
        "role": "assistant",
        "content": text,
        "tool_calls": [
            {
                "id": call_id,
                "type": "function",
                "function": {"name": name, "arguments": raw},
            }
        ],
    }
    return ToolCompletion(
        text=text,
        tool_calls=[call],
        assistant_message=assistant,
        model="fake",
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        latency_ms=1.0,
    )


def final_answer(
    text: str,
    *,
    prompt_tokens: int = 10,
    completion_tokens: int = 5,
) -> ToolCompletion:
    return ToolCompletion(
        text=text,
        tool_calls=[],
        assistant_message={"role": "assistant", "content": text},
        model="fake",
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        latency_ms=1.0,
    )


class EchoArgs(BaseModel):
    texto: str = "ok"


class FakeTool(BaseTool):
    """Herramienta configurable: rápida, lenta, fallida o que añade una cita."""

    def __init__(
        self,
        *,
        name: str = "eco",
        content: str = "eco:ok",
        delay: float = 0.0,
        error: str | None = None,
        cite: bool = False,
    ) -> None:
        self.name = name
        self.description = "Herramienta de prueba."
        self.args_model = EchoArgs
        self.content = content
        self.delay = delay
        self.error = error
        self.cite = cite

    async def run(self, args: BaseModel, registry: Any) -> ToolResult:
        del args
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.error:
            raise ToolError(self.error)
        citations: list[Citation] = []
        content = self.content
        if self.cite:
            citation = registry.add_document(
                title="Documento de prueba",
                source="prueba.md",
                text="Contenido de prueba para citar.",
            )
            citations.append(citation)
            content = f"{content} [{citation.n}]"
        return ToolResult(content=content, citations=citations)


class FakeEmbedder:
    name = "fake"
    chat_model = "fake"
    embedding_model = "fake-embed"

    def __init__(self, vectors: list[list[float]] | None = None) -> None:
        self._vectors = vectors or [[1.0, 0.0]]
        self.texts: list[str] = []

    async def complete(
        self,
        messages: Any,
        *,
        temperature: float = 0.0,
        max_tokens: int = 512,
    ) -> Completion:
        del messages, temperature, max_tokens
        return Completion(
            text="ok",
            model="fake",
            prompt_tokens=1,
            completion_tokens=1,
            latency_ms=1.0,
        )

    async def embed(self, texts: Any) -> list[list[float]]:
        self.texts.extend(texts)
        return [list(vector) for vector in self._vectors[: len(texts)]]

    async def aclose(self) -> None:
        return None


class FakeChat:
    name = "fake"
    chat_model = "fake-chat"
    embedding_model = "fake-embed"

    def __init__(self, replies: list[str] | None = None) -> None:
        self.replies = replies or ["respuesta de prueba [1]"]
        self.messages: list[Any] = []

    async def complete(
        self,
        messages: Any,
        *,
        temperature: float = 0.0,
        max_tokens: int = 512,
    ) -> Completion:
        del temperature, max_tokens
        self.messages.append(list(messages))
        text = self.replies.pop(0) if self.replies else ""
        return Completion(
            text=text,
            model="fake-chat",
            prompt_tokens=10,
            completion_tokens=5,
            latency_ms=1.0,
        )

    async def embed(self, texts: Any) -> list[list[float]]:
        return [[0.0, 1.0] for _ in texts]

    async def aclose(self) -> None:
        return None


class FakeAgent:
    def __init__(self, results: list[AgentResult]) -> None:
        self.results = list(results)
        self.questions: list[str] = []

    async def run(self, question: str) -> AgentResult:
        self.questions.append(question)
        if not self.results:
            raise RuntimeError("el agente falso no tiene resultados")
        return self.results.pop(0)


class ScriptedJudge:
    name = "juez"
    chat_model = "juez"
    embedding_model = "juez"

    def __init__(self, replies: list[str] | None = None) -> None:
        self.replies = replies or ['{"afirmaciones": [{"texto": "una", "soportada": true}]}']
        self.calls = 0

    async def complete(
        self,
        messages: Any,
        *,
        temperature: float = 0.0,
        max_tokens: int = 512,
    ) -> Completion:
        del messages, temperature, max_tokens
        self.calls += 1
        text = self.replies.pop(0) if self.replies else '{"afirmaciones": []}'
        return Completion(
            text=text,
            model="juez",
            prompt_tokens=10,
            completion_tokens=5,
            latency_ms=1.0,
        )

    async def embed(self, texts: Any) -> list[list[float]]:
        return [[0.0, 0.0] for _ in texts]

    async def aclose(self) -> None:
        return None


def make_event(
    state: AgentState = AgentState.PENSANDO,
    kind: EventKind = EventKind.LLM,
    sequence: int = 1,
    detail: str = "evento",
) -> AgentEvent:
    return AgentEvent(
        sequence=sequence,
        state=state,
        kind=kind,
        step=1,
        detail=detail,
    )


def make_result(
    answer: str,
    *,
    sources: list[Citation] | None = None,
    context: str = "",
    steps: int = 1,
    tool_calls: int = 0,
    executions: list[ToolExecution] | None = None,
    error: str | None = None,
    stopped_reason: str = "respuesta",
    prompt_tokens: int = 10,
    completion_tokens: int = 5,
    latency_ms: float = 10.0,
    trace: list[AgentEvent] | None = None,
) -> AgentResult:
    resolved_sources = sources or []
    return AgentResult(
        question="pregunta",
        answer=answer,
        citations=resolved_sources,
        all_sources=resolved_sources,
        trace=trace or [make_event()],
        steps=steps,
        tool_calls=tool_calls,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        latency_ms=latency_ms,
        stopped_reason=stopped_reason,
        tool_executions=executions or [],
        context=context,
        error=error,
    )


def make_citation(
    n: int = 1,
    *,
    source: str = "prueba.md",
    title: str = "Documento de prueba",
    text: str = "Contenido de prueba.",
) -> Citation:
    return Citation(n=n, title=title, source=source, page=None, excerpt=text)


__all__ = [
    "EchoArgs",
    "FakeAgent",
    "FakeChat",
    "FakeEmbedder",
    "FakeProvider",
    "FakeTool",
    "ScriptedJudge",
    "final_answer",
    "make_citation",
    "make_event",
    "make_result",
    "tool_call",
]
