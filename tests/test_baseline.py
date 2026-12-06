from __future__ import annotations

import pytest
from asistente_rag.rag.chunking import Chunk
from asistente_rag.rag.prompts import NO_ANSWER
from asistente_rag.rag.store import MemoryStore

from agente_rag.baseline import BaselineAgent
from agente_rag.config import Settings
from agente_rag.domain import AgentState, EventKind
from tests.fakes import FakeChat, FakeEmbedder


def _store() -> MemoryStore:
    store = MemoryStore()
    store.upsert(
        [
            Chunk(
                id="c1",
                text="RAG combina recuperación y generación.",
                source="uno.md",
                title="Documento uno",
                chunk_index=0,
            )
        ],
        [[1.0, 0.0]],
    )
    return store


def _agent(
    chat: FakeChat,
    settings: Settings,
    *,
    store: MemoryStore | None = None,
    embedder: FakeEmbedder | None = None,
) -> BaselineAgent:
    return BaselineAgent(
        chat,
        embedder or FakeEmbedder(),
        store if store is not None else _store(),
        settings,
    )


@pytest.mark.asyncio
async def test_linea_base_responde_con_contexto(settings: Settings) -> None:
    chat = FakeChat(["RAG usa recuperación y generación [1]."])
    result = await _agent(chat, settings).run("¿Qué es RAG?")
    assert result.answer == "RAG usa recuperación y generación [1]."
    assert result.steps == 1
    assert result.tool_calls == 0
    assert result.tool_executions == []
    assert result.error is None
    assert result.stopped_reason == "respuesta"
    assert "RAG combina" in result.context
    assert [citation.n for citation in result.citations] == [1]
    assert result.trace[-1].state is AgentState.TERMINADO
    assert any(event.kind is EventKind.RESPUESTA for event in result.trace)
    assert chat.messages


@pytest.mark.asyncio
async def test_linea_base_sin_contexto(settings: Settings) -> None:
    result = await _agent(FakeChat(), settings, store=MemoryStore()).run("¿Qué es RAG?")
    assert result.answer == NO_ANSWER
    assert result.all_sources == []
    assert result.context == ""
    assert any("sin contexto" in event.detail for event in result.trace)


@pytest.mark.asyncio
async def test_linea_base_sin_vectores(settings: Settings) -> None:
    class EmptyEmbedder(FakeEmbedder):
        async def embed(self, texts: object) -> list[list[float]]:
            del texts
            return []

    result = await _agent(FakeChat(), settings, embedder=EmptyEmbedder()).run("Pregunta.")
    assert result.error is not None
    assert "embeddings" in result.error
    assert result.stopped_reason == "error"
    assert any(event.kind is EventKind.ERROR for event in result.trace)


@pytest.mark.asyncio
async def test_linea_base_con_fallo_del_modelo(settings: Settings) -> None:
    class BrokenChat(FakeChat):
        async def complete(self, *args: object, **kwargs: object) -> object:
            raise RuntimeError("modelo roto")

    result = await _agent(BrokenChat(), settings).run("Pregunta.")
    assert result.error == "RuntimeError: modelo roto"
    assert result.trace[-1].state is AgentState.ABORTADO


def test_linea_base_no_expone_herramientas(settings: Settings) -> None:
    assert _agent(FakeChat(), settings).tool_definitions() == []
