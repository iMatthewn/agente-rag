"""Construcción de las dependencias del agente.

Un solo lugar para que la CLI, la API y la demo creen exactamente el mismo sistema.
"""

from __future__ import annotations

from dataclasses import dataclass

from asistente_rag.providers.base import LLMProvider
from asistente_rag.providers.factory import build_embedding_provider
from asistente_rag.rag.store import ChromaStore

from agente_rag.agent import Agent
from agente_rag.config import Settings
from agente_rag.provider import ToolCallingProvider, build_tool_provider
from agente_rag.tools import BaseTool, default_tools


@dataclass(slots=True)
class Runtime:
    settings: Settings
    provider: ToolCallingProvider
    embedder: LLMProvider
    store: ChromaStore
    tools: list[BaseTool]
    agent: Agent

    async def aclose(self) -> None:
        await self.provider.aclose()
        await self.embedder.aclose()


def build_runtime(settings: Settings) -> Runtime:
    provider = build_tool_provider(settings)
    embedder = build_embedding_provider(settings)
    store = ChromaStore(settings.chroma_dir, settings.collection_name)
    tools = default_tools(
        data_dir=settings.data_dir,
        store=store,
        embedder=embedder,
        default_top_k=settings.top_k,
    )
    agent = Agent(provider, tools, settings)
    return Runtime(
        settings=settings,
        provider=provider,
        embedder=embedder,
        store=store,
        tools=tools,
        agent=agent,
    )


__all__ = ["Runtime", "build_runtime"]
