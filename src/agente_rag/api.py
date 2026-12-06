"""API HTTP del agente.

Devuelve la respuesta y la traza completa en la misma llamada. Para una demo es más
útil que un streaming: se puede inspeccionar qué herramienta se usó, con qué argumentos
y cuánto tardó. El streaming queda en la hoja de ruta.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any, Protocol

from asistente_rag.rag.store import VectorStore
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from agente_rag.config import Settings, load_settings
from agente_rag.domain import AgentResult
from agente_rag.runtime import build_runtime
from agente_rag.tools import BaseTool


class PreguntaRequest(BaseModel):
    pregunta: str = Field(min_length=1, max_length=2000)


class AgentProtocol(Protocol):
    async def run(self, question: str) -> AgentResult: ...


class FuenteResponse(BaseModel):
    n: int
    titulo: str
    fuente: str
    pagina: int | None
    fragmento: str
    distancia: float | None = None
    tipo: str = "fragmento"


class EventoResponse(BaseModel):
    secuencia: int
    estado: str
    tipo: str
    paso: int
    detalle: str
    datos: dict[str, Any]
    latencia_ms: float | None = None
    timestamp: str


class RespuestaResponse(BaseModel):
    pregunta: str
    respuesta: str
    fuentes: list[FuenteResponse]
    fuentes_disponibles: list[FuenteResponse]
    traza: list[EventoResponse]
    pasos: int
    llamadas_herramientas: int
    tokens_prompt: int
    tokens_completion: int
    tokens_totales: int
    latencia_ms: float
    motivo_fin: str
    error: str | None = None


class HerramientaResponse(BaseModel):
    nombre: str
    descripcion: str
    parametros: dict[str, Any]


class HerramientasResponse(BaseModel):
    herramientas: list[HerramientaResponse]


class DocumentosResponse(BaseModel):
    documentos: list[str]
    fragmentos: int


class SaludResponse(BaseModel):
    estado: str
    proveedor: str
    modelo: str
    modelo_embeddings: str
    fragmentos: int
    documentos: list[str]
    herramientas: list[str]


@dataclass(slots=True)
class Services:
    settings: Settings
    agent: AgentProtocol
    tools: list[BaseTool]
    store: VectorStore
    provider_name: str
    model: str
    embedding_model: str
    close: Callable[[], Awaitable[None]] | None = None

    async def aclose(self) -> None:
        if self.close is not None:
            await self.close()


ServicesFactory = Callable[[Settings], Services]


def _default_services(settings: Settings) -> Services:
    runtime = build_runtime(settings)

    async def close() -> None:
        await runtime.aclose()

    return Services(
        settings=settings,
        agent=runtime.agent,
        tools=runtime.tools,
        store=runtime.store,
        provider_name=runtime.provider.name,
        model=runtime.provider.chat_model,
        embedding_model=runtime.embedder.embedding_model,
        close=close,
    )


def create_app(
    *,
    settings: Settings | None = None,
    services_factory: ServicesFactory | None = None,
) -> FastAPI:
    """Crea la aplicación; los tests inyectan un ``services_factory`` falso."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        resolved = settings or load_settings()
        services = (services_factory or _default_services)(resolved)
        app.state.services = services
        try:
            yield
        finally:
            await services.aclose()

    app = FastAPI(
        title="Agente RAG",
        description=("Agente documental con herramientas, estado explícito, trazas y guardrails."),
        version="0.1.0",
        lifespan=lifespan,
        telemetry={"tracing": False, "metrics": False, "logs": False},
    )

    def current(request: Request) -> Services:
        resolved: Services = request.app.state.services
        return resolved

    @app.get("/salud", response_model=SaludResponse)
    def salud(request: Request) -> SaludResponse:
        services = current(request)
        return SaludResponse(
            estado="ok",
            proveedor=services.provider_name,
            modelo=services.model,
            modelo_embeddings=services.embedding_model,
            fragmentos=services.store.count(),
            documentos=services.store.sources(),
            herramientas=[tool.name for tool in services.tools],
        )

    @app.get("/documentos", response_model=DocumentosResponse)
    def documentos(request: Request) -> DocumentosResponse:
        services = current(request)
        return DocumentosResponse(
            documentos=services.store.sources(),
            fragmentos=services.store.count(),
        )

    @app.get("/herramientas", response_model=HerramientasResponse)
    def herramientas(request: Request) -> HerramientasResponse:
        services = current(request)
        return HerramientasResponse(
            herramientas=[
                HerramientaResponse(
                    nombre=tool.name,
                    descripcion=tool.description,
                    parametros=tool.definition().parameters,
                )
                for tool in services.tools
            ]
        )

    @app.post("/preguntar", response_model=RespuestaResponse)
    async def preguntar(payload: PreguntaRequest, request: Request) -> RespuestaResponse:
        services = current(request)
        result: AgentResult = await services.agent.run(payload.pregunta)
        if result.error is not None and not result.answer.strip():
            raise HTTPException(status_code=502, detail=result.error)
        return RespuestaResponse.model_validate(result.to_dict())

    return app


app = create_app()


__all__ = [
    "DocumentosResponse",
    "EventoResponse",
    "FuenteResponse",
    "HerramientaResponse",
    "HerramientasResponse",
    "PreguntaRequest",
    "RespuestaResponse",
    "SaludResponse",
    "Services",
    "create_app",
]
