"""Comprobación de salud real: ¿este modelo sabe llamar herramientas?

Un ``/salud`` que solo dice "ok" no sirve. Esta comprobación ejecuta el bucle completo
con una herramienta de eco y confirma que el modelo emite una llamada estructurada, no
un JSON escrito como texto.
"""

from __future__ import annotations

from typing import Any, cast

from asistente_rag.providers.factory import build_embedding_provider
from asistente_rag.rag.store import ChromaStore
from pydantic import BaseModel, Field

from agente_rag.agent import Agent
from agente_rag.config import Settings
from agente_rag.provider import build_tool_provider
from agente_rag.tools import BaseTool, ToolResult


class EcoArgs(BaseModel):
    texto: str = Field(min_length=1, max_length=100)


class EcoTool(BaseTool):
    """Herramienta de prueba sin efectos secundarios."""

    def __init__(self) -> None:
        self.name = "eco"
        self.description = "Devuelve el mismo texto que recibe."
        self.args_model = EcoArgs

    async def run(self, args: BaseModel, registry: Any) -> ToolResult:
        del registry
        parsed = cast(EcoArgs, args)
        return ToolResult(content=f"eco:{parsed.texto}")


async def check_tool_calling(settings: Settings) -> dict[str, Any]:
    """Ejecuta un agente mínimo y devuelve un diagnóstico en español."""

    provider = build_tool_provider(settings)
    embedder = build_embedding_provider(settings)
    store = ChromaStore(settings.chroma_dir, settings.collection_name)
    quick = settings.model_copy(update={"max_steps": 3, "max_tool_calls": 2})
    agent = Agent(provider, [EcoTool()], quick)

    try:
        result = await agent.run(
            "Usa la herramienta eco con el texto 'ok' y responde con el resultado."
        )
        vectors = await embedder.embed(["comprobación de salud"])
        called = [execution.name for execution in result.tool_executions if execution.ok]
        dimensions = len(vectors[0]) if vectors else 0
        return {
            "estado": "ok" if "eco" in called and dimensions else "degradado",
            "proveedor": provider.name,
            "modelo": provider.chat_model,
            "modelo_embeddings": embedder.embedding_model,
            "tool_calling": "eco" in called,
            "herramientas_llamadas": called,
            "respuesta": result.answer,
            "dimensiones_embeddings": dimensions,
            "fragmentos_indexados": store.count(),
            "documentos": store.sources(),
            "error": result.error,
        }
    finally:
        await provider.aclose()
        await embedder.aclose()
