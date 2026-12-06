from __future__ import annotations

from asistente_rag.rag.chunking import Chunk
from asistente_rag.rag.store import MemoryStore
from fastapi.testclient import TestClient

from agente_rag.api import Services, create_app
from agente_rag.config import Settings
from agente_rag.domain import AgentResult
from tests.fakes import FakeAgent, FakeTool, make_citation, make_result


def _store() -> MemoryStore:
    store = MemoryStore()
    store.upsert(
        [
            Chunk(
                id="c1",
                text="RAG combina recuperación.",
                source="uno.md",
                title="Documento uno",
                chunk_index=0,
            )
        ],
        [[1.0, 0.0]],
    )
    return store


def _client(
    settings: Settings,
    results: list[AgentResult],
    *,
    closed: list[bool] | None = None,
) -> TestClient:
    async def close() -> None:
        if closed is not None:
            closed.append(True)

    def factory(resolved: Settings) -> Services:
        return Services(
            settings=resolved,
            agent=FakeAgent(results),
            tools=[FakeTool(name="buscar_documentos")],
            store=_store(),
            provider_name="fake",
            model="fake-chat",
            embedding_model="fake-embed",
            close=close,
        )

    return TestClient(create_app(settings=settings, services_factory=factory))


def _result(answer: str = "La respuesta [1].", error: str | None = None) -> AgentResult:
    return make_result(
        answer,
        sources=[make_citation(1)],
        context="contexto",
        error=error,
    )


def test_salud(settings: Settings) -> None:
    with _client(settings, []) as client:
        response = client.get("/salud")
    assert response.status_code == 200
    payload = response.json()
    assert payload["estado"] == "ok"
    assert payload["proveedor"] == "fake"
    assert payload["modelo"] == "fake-chat"
    assert payload["modelo_embeddings"] == "fake-embed"
    assert payload["fragmentos"] == 1
    assert payload["documentos"] == ["uno.md"]
    assert payload["herramientas"] == ["buscar_documentos"]


def test_documentos(settings: Settings) -> None:
    with _client(settings, []) as client:
        response = client.get("/documentos")
    assert response.status_code == 200
    assert response.json() == {"documentos": ["uno.md"], "fragmentos": 1}


def test_herramientas(settings: Settings) -> None:
    with _client(settings, []) as client:
        response = client.get("/herramientas")
    assert response.status_code == 200
    tool = response.json()["herramientas"][0]
    assert tool["nombre"] == "buscar_documentos"
    assert tool["descripcion"] == "Herramienta de prueba."
    assert "properties" in tool["parametros"]


def test_preguntar(settings: Settings) -> None:
    with _client(settings, [_result()]) as client:
        response = client.post("/preguntar", json={"pregunta": "¿Qué es RAG?"})
    assert response.status_code == 200
    payload = response.json()
    assert payload["respuesta"] == "La respuesta [1]."
    assert payload["fuentes"][0]["n"] == 1
    assert payload["tokens_totales"] == 15
    assert payload["motivo_fin"] == "respuesta"
    assert payload["traza"][0]["estado"] == "pensando"


def test_preguntar_valida_longitud(settings: Settings) -> None:
    with _client(settings, []) as client:
        response = client.post("/preguntar", json={"pregunta": ""})
    assert response.status_code == 422


def test_preguntar_error_sin_respuesta(settings: Settings) -> None:
    with _client(settings, [_result("", error="proveedor caído")]) as client:
        response = client.post("/preguntar", json={"pregunta": "¿Qué es RAG?"})
    assert response.status_code == 502
    assert response.json()["detail"] == "proveedor caído"


def test_lifespan_cierra_servicios(settings: Settings) -> None:
    closed: list[bool] = []
    with _client(settings, [], closed=closed) as client:
        client.get("/salud")
    assert closed == [True]


def test_servicios_sin_close_no_falla(settings: Settings) -> None:
    from agente_rag.api import Services

    services = Services(
        settings=settings,
        agent=FakeAgent([]),
        tools=[],
        store=_store(),
        provider_name="fake",
        model="fake",
        embedding_model="fake",
    )
    import asyncio

    asyncio.run(services.aclose())


def test_app_expone_openapi() -> None:
    from agente_rag.api import app

    schema = app.openapi()
    assert "/preguntar" in schema["paths"]
    assert schema["info"]["title"] == "Agente RAG"


def test_fuente_response_admite_pagina_nula() -> None:
    from agente_rag.api import FuenteResponse

    value = FuenteResponse(
        n=1,
        titulo="A",
        fuente="a.md",
        pagina=None,
        fragmento="texto",
    )
    assert value.pagina is None
    assert value.tipo == "fragmento"
