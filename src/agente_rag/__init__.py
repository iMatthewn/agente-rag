"""Agente documental con herramientas, estado explícito, trazas y guardrails."""

from agente_rag.agent import Agent
from agente_rag.domain import AgentEvent, AgentResult, AgentState, Citation
from agente_rag.tools import BaseTool, ToolResult

__all__ = [
    "Agent",
    "AgentEvent",
    "AgentResult",
    "AgentState",
    "BaseTool",
    "Citation",
    "ToolResult",
]

__version__ = "0.1.0"
