"""Línea base: el RAG de una sola pasada del proyecto 1.

Sirve para responder la pregunta que importa en un portafolio: ¿el agente mejora algo
medible frente a lo que ya había, o solo añade complejidad? La línea base usa el mismo
corpus, el mismo modelo y las mismas tareas; la única diferencia es que no tiene
herramientas ni bucle.
"""

from __future__ import annotations

import time
from typing import Any

from asistente_rag.providers.base import ChatMessage, LLMProvider
from asistente_rag.rag.prompts import NO_ANSWER, SYSTEM_PROMPT, build_context, build_user_prompt
from asistente_rag.rag.store import RetrievedChunk, VectorStore

from agente_rag.config import Settings
from agente_rag.domain import AgentResult, AgentState, EventKind
from agente_rag.sources import SourceRegistry
from agente_rag.trace import TraceRecorder


class BaselineAgent:
    """Adaptador con la misma interfaz que ``Agent`` para evaluar ambos igual."""

    def __init__(
        self,
        chat: LLMProvider,
        embedder: LLMProvider,
        store: VectorStore,
        settings: Settings,
    ) -> None:
        self._chat = chat
        self._embedder = embedder
        self._store = store
        self._settings = settings

    async def run(self, question: str) -> AgentResult:
        started = time.perf_counter()
        trace = TraceRecorder()
        registry = SourceRegistry()
        retrieved: list[RetrievedChunk] = []
        context = ""
        answer = ""
        error: str | None = None
        prompt_tokens = 0
        completion_tokens = 0

        try:
            trace.add(
                AgentState.INICIO,
                EventKind.INICIO,
                step=0,
                detail="petición recibida por la línea base",
            )
            vectors = await self._embedder.embed([question])
            if not vectors:
                raise RuntimeError("el proveedor de embeddings no devolvió ningún vector")
            retrieved = self._store.query(vectors[0], self._settings.top_k)

            if not retrieved:
                answer = NO_ANSWER
                trace.add(
                    AgentState.RESPONDIENDO,
                    EventKind.RESPUESTA,
                    step=1,
                    detail="sin contexto recuperado; negativa explícita",
                )
            else:
                context = build_context(retrieved)
                trace.add(
                    AgentState.PENSANDO,
                    EventKind.LLM,
                    step=1,
                    detail="generación de una sola pasada",
                    data={"fragmentos": len(retrieved)},
                )
                completion = await self._chat.complete(
                    [
                        ChatMessage.system(SYSTEM_PROMPT),
                        ChatMessage.user(build_user_prompt(question, retrieved)),
                    ],
                    temperature=self._settings.temperature,
                    max_tokens=self._settings.max_tokens,
                )
                answer = completion.text
                prompt_tokens = completion.prompt_tokens
                completion_tokens = completion.completion_tokens
                trace.add(
                    AgentState.RESPONDIENDO,
                    EventKind.RESPUESTA,
                    step=1,
                    detail="respuesta generada",
                    data={"caracteres": len(answer)},
                    latency_ms=completion.latency_ms,
                )

            trace.add(
                AgentState.TERMINADO,
                EventKind.RESPUESTA,
                step=1,
                detail="ejecución terminada",
            )
        except Exception as exc:  # Frontera de la línea base
            error = f"{type(exc).__name__}: {exc}"
            trace.add(
                AgentState.ABORTADO,
                EventKind.ERROR,
                step=1,
                detail="fallo de la línea base",
                data={"error": error},
            )

        latency_ms = (time.perf_counter() - started) * 1000
        for item in retrieved:
            registry.add_chunk(item)

        return AgentResult(
            question=question,
            answer=answer,
            citations=registry.cited(answer),
            all_sources=registry.all(),
            trace=trace.events,
            steps=1,
            tool_calls=0,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_ms=latency_ms,
            stopped_reason="respuesta" if not error else "error",
            tool_executions=[],
            context=context[: self._settings.max_context_chars],
            error=error,
        )

    def tool_definitions(self) -> list[dict[str, Any]]:
        """La línea base no expone herramientas; mantiene la interfaz para el informe."""

        return []


__all__ = ["BaselineAgent"]
