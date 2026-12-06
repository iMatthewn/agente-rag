from __future__ import annotations

import pytest
from asistente_rag.rag.store import MemoryStore

from agente_rag import runtime as runtime_module
from agente_rag.config import Settings
from agente_rag.runtime import build_runtime
from tests.fakes import FakeEmbedder, FakeProvider, FakeTool


def test_build_runtime(settings: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    provider = FakeProvider([])
    embedder = FakeEmbedder()
    monkeypatch.setattr(runtime_module, "build_tool_provider", lambda resolved: provider)
    monkeypatch.setattr(runtime_module, "build_embedding_provider", lambda resolved: embedder)
    monkeypatch.setattr(
        runtime_module,
        "ChromaStore",
        lambda path, collection: MemoryStore(),
    )
    monkeypatch.setattr(
        runtime_module,
        "default_tools",
        lambda **kwargs: [FakeTool(name="buscar_documentos")],
    )

    runtime = build_runtime(settings)
    assert runtime.settings is settings
    assert runtime.provider is provider
    assert runtime.embedder is embedder
    assert runtime.agent.tool_names == ["buscar_documentos"]
    assert runtime.tools[0].name == "buscar_documentos"

    import asyncio

    asyncio.run(runtime.aclose())
