"""Configuración del agente.

Reutiliza la configuración del proyecto 1 (proveedores, embeddings, índice y
fragmentación) y añade los límites del bucle, el juez y los precios.
"""

from __future__ import annotations

from asistente_rag.config import Settings as RagSettings
from pydantic import Field


class Settings(RagSettings):
    """Configuración común del RAG y del agente."""

    # Bucle del agente
    max_steps: int = Field(default=8, ge=1, le=20)
    max_tool_calls: int = Field(default=12, ge=1, le=40)
    tool_timeout_s: float = Field(default=20.0, gt=0, le=120)
    max_question_chars: int = Field(default=2000, ge=10, le=10_000)
    max_argument_chars: int = Field(default=2000, ge=50, le=20_000)
    max_context_chars: int = Field(default=12_000, ge=1000, le=100_000)

    # Evaluación
    judge: bool = True
    judge_model: str | None = None
    price_input_per_million: float = Field(default=0.0, ge=0)
    price_output_per_million: float = Field(default=0.0, ge=0)


def load_settings() -> Settings:
    """Construye la configuración desde el entorno y ``.env``."""

    return Settings()
