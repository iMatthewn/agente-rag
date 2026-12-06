from __future__ import annotations

from pathlib import Path

import pytest

from agente_rag.config import Settings


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        data_dir=tmp_path / "raw",
        chroma_dir=tmp_path / "chroma",
        llm_model="fake",
        embedding_model="fake",
        max_steps=4,
        max_tool_calls=4,
        tool_timeout_s=1.0,
        judge=False,
    )


@pytest.fixture
def corpus(settings: Settings) -> Path:
    root = settings.data_dir
    root.mkdir(parents=True)
    (root / "uno.md").write_text(
        "# Documento uno\n\nRAG combina recuperación y generación. "
        "El contexto se numera para citar las fuentes.\n",
        encoding="utf-8",
    )
    (root / "dos.md").write_text(
        "# Documento dos\n\nEl solapamiento evita cortar una idea en la frontera. "
        "La búsqueda vectorial usa similitud coseno.\n",
        encoding="utf-8",
    )
    (root / "tres.txt").write_text(
        "Documento de texto plano con información de relleno para las pruebas.\n",
        encoding="utf-8",
    )
    return root
