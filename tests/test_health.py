from __future__ import annotations

import pytest
from asistente_rag.rag.chunking import Chunk
from asistente_rag.rag.store import MemoryStore

from agente_rag import health as health_module
from agente_rag.config import Settings
from agente_rag.health import check_tool_calling
from tests.fakes import FakeEmbedder, FakeProvider, final_answer, tool_call


def _store() -> MemoryStore:
    store = MemoryStore()
    store.upsert(
        [
            Chunk(
                id="c1",
                text="contenido",
                source="uno.md",
                title="Uno",
                chunk_index=0,
            )
        ],
        [[1.0, 0.0]],
    )
    return store


def _patch(
    monkeypatch: pytest.MonkeyPatch,
    responses: list[object],
    *,
    vectors: list[list[float]] | None = None,
) -> None:
    embedder = FakeEmbedder(vectors)
    monkeypatch.setattr(
        health_module,
        "build_tool_provider",
        lambda resolved: FakeProvider(responses),  # type: ignore[arg-type]
    )
    monkeypatch.setattr(
        health_module,
        "build_embedding_provider",
        lambda resolved: embedder,
    )
    monkeypatch.setattr(
        health_module,
        "ChromaStore",
        lambda path, collection: _store(),
    )


@pytest.mark.asyncio
async def test_salud_ok(settings: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    _patch(
        monkeypatch,
        [tool_call("eco", {"texto": "ok"}), final_answer("eco:ok")],
    )
    result = await check_tool_calling(settings)
    assert result["estado"] == "ok"
    assert result["tool_calling"] is True
    assert result["dimensiones_embeddings"] == 2
    assert result["fragmentos_indexados"] == 1
    assert result["documentos"] == ["uno.md"]
    assert result["respuesta"] == "eco:ok"


@pytest.mark.asyncio
async def test_salud_degradada_sin_tool_calling(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch(monkeypatch, [final_answer("no uso herramientas")])
    result = await check_tool_calling(settings)
    assert result["estado"] == "degradado"
    assert result["tool_calling"] is False
    assert result["herramientas_llamadas"] == []


@pytest.mark.asyncio
async def test_salud_degradada_sin_embeddings(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch(
        monkeypatch,
        [tool_call("eco", {"texto": "ok"}), final_answer("eco:ok")],
    )

    class EmptyEmbedder(FakeEmbedder):
        async def embed(self, texts: object) -> list[list[float]]:
            del texts
            return []

    monkeypatch.setattr(health_module, "build_embedding_provider", lambda resolved: EmptyEmbedder())
    result = await check_tool_calling(settings)
    assert result["estado"] == "degradado"
    assert result["tool_calling"] is True
    assert result["dimensiones_embeddings"] == 0
