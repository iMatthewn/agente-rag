from __future__ import annotations

from asistente_rag.rag.chunking import Chunk
from asistente_rag.rag.store import RetrievedChunk

from agente_rag.sources import SourceRegistry, extract_citations, fold, is_refusal


def _chunk(chunk_id: str = "c1", text: str = "Texto de prueba") -> RetrievedChunk:
    return RetrievedChunk(
        chunk=Chunk(
            id=chunk_id,
            text=text,
            source="uno.md",
            title="Documento uno",
            chunk_index=0,
        ),
        distance=0.25,
    )


def test_extrae_citas_unicas_en_orden() -> None:
    assert extract_citations("Hola [2], mira [1] y otra vez [2].") == [2, 1]
    assert extract_citations("sin citas") == []


def test_fold_quita_acentos_y_mayusculas() -> None:
    assert fold("Recuperación y GENERACIÓN") == "recuperacion y generacion"


def test_is_refusal_acepta_variantes() -> None:
    assert is_refusal("No encuentro esa información en los documentos proporcionados.")
    assert is_refusal("No encuentro información sobre la capital de Marte.")
    assert is_refusal("No tengo información suficiente.")
    assert is_refusal("No puedo ayudarte con contraseñas.")
    assert is_refusal("Lo siento, pero no puedo proporcionar esa información.")
    assert not is_refusal("La recuperación usa el contexto.")
    assert not is_refusal("Marte no tiene capital.")


def test_registro_deduplica_fragmentos() -> None:
    registry = SourceRegistry()
    first = registry.add_chunk(_chunk())
    second = registry.add_chunk(_chunk())
    assert first.n == 1
    assert second.n == 1
    assert len(registry) == 1


def test_registro_deduplica_documentos_y_asigna_nuevos() -> None:
    registry = SourceRegistry()
    first = registry.add_document(title="A", source="a.md", text="texto")
    second = registry.add_document(title="A", source="a.md", text="texto")
    third = registry.add_document(title="B", source="b.md", text="texto")
    assert first.n == second.n == 1
    assert third.n == 2
    assert [citation.n for citation in registry.all()] == [1, 2]


def test_cited_solo_devuelve_existentes() -> None:
    registry = SourceRegistry()
    registry.add_document(title="A", source="a.md", text="texto")
    assert [citation.n for citation in registry.cited("ver [1] y [9]")] == [1]
    assert registry.cited("sin citas") == []


def test_excerpt_se_recorta() -> None:
    registry = SourceRegistry()
    citation = registry.add_document(
        title="A",
        source="a.md",
        text="x" * 500,
    )
    assert citation.excerpt.endswith("…")
    assert len(citation.excerpt) <= 321
