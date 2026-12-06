from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from asistente_rag.rag.chunking import Chunk
from asistente_rag.rag.pipeline import IngestStats
from asistente_rag.rag.store import MemoryStore
from typer.testing import CliRunner

from agente_rag import cli
from agente_rag.config import Settings
from agente_rag.domain import AgentResult
from agente_rag.evaluation import ComparisonReport, Tarea, with_dataset
from agente_rag.runtime import Runtime
from tests.fakes import (
    FakeAgent,
    FakeChat,
    FakeEmbedder,
    FakeProvider,
    FakeTool,
    make_citation,
    make_result,
)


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


def _runtime(settings: Settings, results: list[AgentResult]) -> Runtime:
    return Runtime(
        settings=settings,
        provider=FakeProvider([]),
        embedder=FakeEmbedder(),
        store=_store(),
        tools=[FakeTool(name="buscar_documentos")],
        agent=FakeAgent(results),  # type: ignore[arg-type]
    )


def _result(answer: str = "La respuesta [1].", error: str | None = None) -> AgentResult:
    return make_result(
        answer,
        sources=[make_citation(1)],
        context="contexto",
        error=error,
    )


def test_ayuda() -> None:
    result = CliRunner().invoke(cli.app, ["--help"])
    assert result.exit_code == 0
    assert "Agente documental" in result.output


def test_ingerir(settings: Settings, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(cli, "_prepare", lambda: settings)
    monkeypatch.setattr(cli, "build_embedding_provider", lambda settings: FakeEmbedder())

    async def fake_ingest(
        target: Path,
        store: object,
        embedder: object,
        resolved: Settings,
        *,
        reset: bool = False,
    ) -> IngestStats:
        del store, embedder, resolved
        assert reset is True
        return IngestStats(documents=2, chunks=5, sources=["a.md", "b.md"])

    monkeypatch.setattr(cli, "ingest_path", fake_ingest)
    result = CliRunner().invoke(
        cli.app,
        ["ingerir", "--ruta", str(tmp_path), "--reiniciar"],
    )
    assert result.exit_code == 0
    assert "documentos=2" in result.output
    assert "fragmentos=5" in result.output
    assert "fuentes=2" in result.output


def test_preguntar_con_traza(
    settings: Settings, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(cli, "_prepare", lambda: settings)
    monkeypatch.setattr(cli, "build_runtime", lambda resolved: _runtime(resolved, [_result()]))
    trace_path = tmp_path / "traza.json"
    result = CliRunner().invoke(
        cli.app,
        ["preguntar", "¿Qué es RAG?", "--traza", str(trace_path), "--verbose"],
    )
    assert result.exit_code == 0
    assert "La respuesta [1]." in result.output
    assert "Fuentes citadas" in result.output
    assert "Traza" in result.output
    payload = json.loads(trace_path.read_text(encoding="utf-8"))
    assert payload["respuesta"] == "La respuesta [1]."
    assert payload["fuentes"][0]["n"] == 1


def test_preguntar_json(settings: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli, "_prepare", lambda: settings)
    monkeypatch.setattr(cli, "build_runtime", lambda resolved: _runtime(resolved, [_result()]))
    result = CliRunner().invoke(cli.app, ["preguntar", "¿Qué es RAG?", "--json"])
    assert result.exit_code == 0
    payload = json.loads(result.output)
    assert payload["motivo_fin"] == "respuesta"


def test_preguntar_sin_citas_avisa_y_falla(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli, "_prepare", lambda: settings)
    monkeypatch.setattr(
        cli,
        "build_runtime",
        lambda resolved: _runtime(resolved, [_result("", error="proveedor caído")]),
    )
    result = CliRunner().invoke(cli.app, ["preguntar", "¿Qué es RAG?"])
    assert result.exit_code == 1
    assert "error" in result.output


def test_herramientas(settings: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli, "_prepare", lambda: settings)
    monkeypatch.setattr(cli, "build_runtime", lambda resolved: _runtime(resolved, []))
    result = CliRunner().invoke(cli.app, ["herramientas"])
    assert result.exit_code == 0
    assert "buscar_documentos" in result.output
    assert "Herramienta de prueba." in result.output


def test_herramientas_json(settings: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli, "_prepare", lambda: settings)
    monkeypatch.setattr(cli, "build_runtime", lambda resolved: _runtime(resolved, []))
    result = CliRunner().invoke(cli.app, ["herramientas", "--json"])
    assert result.exit_code == 0
    payload = json.loads(result.output)
    assert payload[0]["nombre"] == "buscar_documentos"


def test_salud_ok(settings: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli, "_prepare", lambda: settings)

    async def fake_check(resolved: Settings) -> dict[str, Any]:
        del resolved
        return {"estado": "ok", "modelo": "fake"}

    monkeypatch.setattr(cli, "check_tool_calling", fake_check)
    result = CliRunner().invoke(cli.app, ["salud"])
    assert result.exit_code == 0
    assert '"estado": "ok"' in result.output


def test_salud_degradada(settings: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli, "_prepare", lambda: settings)

    async def fake_check(resolved: Settings) -> dict[str, Any]:
        del resolved
        return {"estado": "degradado"}

    monkeypatch.setattr(cli, "check_tool_calling", fake_check)
    assert CliRunner().invoke(cli.app, ["salud"]).exit_code == 1


def test_salud_con_error(settings: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli, "_prepare", lambda: settings)

    async def fake_check(resolved: Settings) -> dict[str, Any]:
        del resolved
        raise RuntimeError("sin conexión")

    monkeypatch.setattr(cli, "check_tool_calling", fake_check)
    result = CliRunner().invoke(cli.app, ["salud"])
    assert result.exit_code == 1
    assert "sin conexión" in result.output


def _golden(tmp_path: Path) -> Path:
    path = tmp_path / "tareas.yaml"
    path.write_text(
        "nombre: demo\n"
        "tareas:\n"
        "  - id: uno\n"
        "    pregunta: ¿Qué es RAG?\n"
        "    criterios:\n"
        "      contiene: [respuesta]\n",
        encoding="utf-8",
    )
    return path


def test_evaluar_seco(settings: Settings, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(cli, "_prepare", lambda: settings)
    result = CliRunner().invoke(
        cli.app,
        ["evaluar", "--seco", "--tareas", str(_golden(tmp_path))],
    )
    assert result.exit_code == 0
    assert "1 tareas" in result.output
    assert "uno" in result.output


def test_evaluar_seco_vacio(
    settings: Settings, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(cli, "_prepare", lambda: settings)
    path = tmp_path / "vacio.yaml"
    path.write_text("tareas:\n  - id: uno\n    pregunta: x\n", encoding="utf-8")
    result = CliRunner().invoke(
        cli.app,
        ["evaluar", "--seco", "--tareas", str(path), "--max-tareas", "0"],
    )
    assert result.exit_code == 1


def test_evaluar_golden_invalido(
    settings: Settings, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(cli, "_prepare", lambda: settings)
    result = CliRunner().invoke(
        cli.app,
        ["evaluar", "--tareas", str(tmp_path / "no.yaml")],
    )
    assert result.exit_code == 1
    assert "golden set inválido" in result.output


def test_evaluar_con_linea_base(
    settings: Settings, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(cli, "_prepare", lambda: settings)
    monkeypatch.setattr(
        cli,
        "build_runtime",
        lambda resolved: _runtime(resolved, [_result("La respuesta [1].")]),
    )
    monkeypatch.setattr(cli, "build_provider", lambda resolved: FakeChat(["La base [1]."]))
    output = tmp_path / "eval.json"
    result = CliRunner().invoke(
        cli.app,
        [
            "evaluar",
            "--tareas",
            str(_golden(tmp_path)),
            "--salida",
            str(output),
            "--sin-juez",
        ],
    )
    assert result.exit_code == 0, result.output
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert set(payload["sistemas"]) == {"agente", "linea_base"}
    assert payload["sistemas"]["agente"]["tareas"][0]["exito"] is True
    assert output.with_suffix(".md").exists()
    assert (tmp_path / "index.html").exists()


def test_evaluar_sin_linea_base(
    settings: Settings, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(cli, "_prepare", lambda: settings)
    monkeypatch.setattr(
        cli,
        "build_runtime",
        lambda resolved: _runtime(resolved, [_result("La respuesta [1].")]),
    )
    output = tmp_path / "eval.json"
    result = CliRunner().invoke(
        cli.app,
        [
            "evaluar",
            "--tareas",
            str(_golden(tmp_path)),
            "--salida",
            str(output),
            "--sin-linea-base",
            "--sin-juez",
        ],
    )
    assert result.exit_code == 0, result.output
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert set(payload["sistemas"]) == {"agente"}


def test_evaluar_falla(settings: Settings, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(cli, "_prepare", lambda: settings)
    monkeypatch.setattr(cli, "build_runtime", lambda resolved: _runtime(resolved, []))

    async def broken(*args: object, **kwargs: object) -> ComparisonReport:
        raise RuntimeError("evaluación rota")

    monkeypatch.setattr(cli, "run_comparison", broken)
    result = CliRunner().invoke(
        cli.app,
        ["evaluar", "--tareas", str(_golden(tmp_path)), "--sin-juez"],
    )
    assert result.exit_code == 1
    assert "evaluación rota" in result.output


def test_informe(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    data = tmp_path / "eval.json"
    data.write_text("{}", encoding="utf-8")
    output = tmp_path / "salida"
    result = CliRunner().invoke(
        cli.app,
        ["informe", "--datos", str(data), "--salida", str(output)],
    )
    assert result.exit_code == 0
    assert (output / "eval.json").exists()
    assert (output / "index.html").exists()


def test_informe_inexistente(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    result = CliRunner().invoke(
        cli.app,
        ["informe", "--datos", str(tmp_path / "no.json")],
    )
    assert result.exit_code == 1
    assert "no se pudo leer" in result.output


def test_servir(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    def fake_run(target: str, **kwargs: Any) -> None:
        captured["target"] = target
        captured.update(kwargs)

    monkeypatch.setattr(cli.uvicorn, "run", fake_run)
    result = CliRunner().invoke(cli.app, ["servir", "--puerto", "9000"])
    assert result.exit_code == 0
    assert captured["target"] == "agente_rag.api:app"
    assert captured["port"] == 9000


def test_with_dataset_es_puro(settings: Settings) -> None:
    task = Tarea(id="uno", pregunta="¿Qué es RAG?")
    from agente_rag.evaluation import GoldenSet

    golden = GoldenSet(nombre="demo", tareas=[task])
    report = ComparisonReport(
        generated_at="",
        dataset="",
        description=None,
        config={},
        systems={},
    )
    enriched = with_dataset(report, golden, dataset="x.yaml")
    assert enriched.dataset == "x.yaml"
    assert report.dataset == ""
