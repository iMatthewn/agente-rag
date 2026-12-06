from __future__ import annotations

from pathlib import Path

import pytest
from asistente_rag.rag.chunking import Chunk
from asistente_rag.rag.store import MemoryStore

from agente_rag.sources import SourceRegistry
from agente_rag.tools import (
    BuscarDocumentosTool,
    CalcularTool,
    EstadisticasCorpusTool,
    LeerDocumentoTool,
    ListarDocumentosTool,
    ToolError,
    default_tools,
)
from tests.fakes import FakeEmbedder


def _store() -> MemoryStore:
    store = MemoryStore()
    store.upsert(
        [
            Chunk(
                id="c1",
                text="RAG combina recuperación y generación con citas.",
                source="uno.md",
                title="Documento uno",
                chunk_index=0,
            )
        ],
        [[1.0, 0.0]],
    )
    return store


def _validate(tool: object, payload: dict[str, object]) -> object:
    return tool.validate(payload)  # type: ignore[attr-defined]


@pytest.mark.asyncio
async def test_buscar_documentos_asigna_cita() -> None:
    registry = SourceRegistry()
    tool = BuscarDocumentosTool(_store(), FakeEmbedder(), default_top_k=4)
    result = await tool.run(_validate(tool, {"consulta": "RAG"}), registry)
    assert "[1]" in result.content
    assert "Documento uno" in result.content
    assert result.citations[0].n == 1
    assert len(registry) == 1


@pytest.mark.asyncio
async def test_buscar_sin_resultados() -> None:
    registry = SourceRegistry()
    tool = BuscarDocumentosTool(MemoryStore(), FakeEmbedder(), default_top_k=4)
    result = await tool.run(_validate(tool, {"consulta": "nada"}), registry)
    assert "No se encontraron" in result.content
    assert result.citations == []


@pytest.mark.asyncio
async def test_buscar_sin_vectores_falla() -> None:
    class EmptyEmbedder(FakeEmbedder):
        async def embed(self, texts: object) -> list[list[float]]:
            del texts
            return []

    tool = BuscarDocumentosTool(MemoryStore(), EmptyEmbedder(), default_top_k=4)
    with pytest.raises(ToolError):
        await tool.run(_validate(tool, {"consulta": "RAG"}), SourceRegistry())


@pytest.mark.asyncio
async def test_listar_documentos(corpus: Path) -> None:
    tool = ListarDocumentosTool(corpus, _store())
    result = await tool.run(_validate(tool, {}), SourceRegistry())
    assert "3 documentos y 1 fragmentos indexados" in result.content
    assert "uno.md" in result.content
    assert "Documento uno" in result.content


@pytest.mark.asyncio
async def test_listar_corpus_vacio(tmp_path: Path) -> None:
    tool = ListarDocumentosTool(tmp_path / "no-existe")
    result = await tool.run(_validate(tool, {}), SourceRegistry())
    assert "No hay documentos" in result.content


@pytest.mark.asyncio
async def test_leer_documento(corpus: Path) -> None:
    registry = SourceRegistry()
    tool = LeerDocumentoTool(corpus)
    result = await tool.run(_validate(tool, {"fuente": "uno.md"}), registry)
    assert "Documento completo" in result.content
    assert "RAG combina" in result.content
    assert result.citations[0].kind == "documento"
    assert len(registry) == 1


@pytest.mark.asyncio
async def test_leer_documento_truncado(corpus: Path) -> None:
    long = corpus / "largo.md"
    long.write_text("# Largo\n\n" + "palabra " * 100, encoding="utf-8")
    tool = LeerDocumentoTool(corpus)
    result = await tool.run(
        _validate(tool, {"fuente": "largo.md", "max_caracteres": 200}),
        SourceRegistry(),
    )
    assert "documento truncado" in result.content


@pytest.mark.asyncio
async def test_leer_documento_rechaza_travesia(corpus: Path) -> None:
    tool = LeerDocumentoTool(corpus)
    with pytest.raises(ToolError, match="fuera del corpus"):
        await tool.run(_validate(tool, {"fuente": "../secreto.md"}), SourceRegistry())


@pytest.mark.asyncio
async def test_leer_documento_rechaza_formato(corpus: Path) -> None:
    (corpus / "malo.pdf").write_bytes(b"%PDF-1.4")
    tool = LeerDocumentoTool(corpus)
    with pytest.raises(ToolError, match="texto"):
        await tool.run(_validate(tool, {"fuente": "malo.pdf"}), SourceRegistry())


@pytest.mark.asyncio
async def test_leer_documento_inexistente(corpus: Path) -> None:
    tool = LeerDocumentoTool(corpus)
    with pytest.raises(ToolError, match="no existe"):
        await tool.run(_validate(tool, {"fuente": "no.md"}), SourceRegistry())


@pytest.mark.asyncio
async def test_estadisticas(corpus: Path) -> None:
    tool = EstadisticasCorpusTool(corpus, _store())
    result = await tool.run(_validate(tool, {}), SourceRegistry())
    assert "3 documentos" in result.content
    assert "1 fragmentos" in result.content
    assert "dos.md" in result.content


@pytest.mark.asyncio
async def test_estadisticas_corpus_vacio(tmp_path: Path) -> None:
    tool = EstadisticasCorpusTool(tmp_path / "vacio", MemoryStore())
    result = await tool.run(_validate(tool, {}), SourceRegistry())
    assert "vacío" in result.content


@pytest.mark.asyncio
async def test_calcular() -> None:
    tool = CalcularTool()
    result = await tool.run(_validate(tool, {"expresion": "900 - 150"}), SourceRegistry())
    assert result.content == "900 - 150 = 750"
    assert result.metadata["resultado"] == 750.0


@pytest.mark.asyncio
async def test_calcular_invalido() -> None:
    tool = CalcularTool()
    with pytest.raises(ToolError):
        await tool.run(_validate(tool, {"expresion": "__import__('os')"}), SourceRegistry())


def test_esquema_y_catalogo(corpus: Path) -> None:
    tool = BuscarDocumentosTool(_store(), FakeEmbedder())
    definition = tool.definition()
    assert definition.name == "buscar_documentos"
    assert "consulta" in definition.parameters["properties"]

    tools = default_tools(
        data_dir=corpus,
        store=_store(),
        embedder=FakeEmbedder(),
        default_top_k=4,
    )
    assert sorted(item.name for item in tools) == [
        "buscar_documentos",
        "calcular",
        "estadisticas_corpus",
        "leer_documento",
        "listar_documentos",
    ]
