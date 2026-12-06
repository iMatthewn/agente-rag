from __future__ import annotations

from pathlib import Path

import pytest
from asistente_rag.providers.base import Completion
from asistente_rag.rag.prompts import NO_ANSWER

from agente_rag.config import Settings
from agente_rag.domain import ToolExecution
from agente_rag.evaluation import (
    ComparisonReport,
    Criterios,
    GoldenSet,
    Tarea,
    evaluate_criteria,
    load_golden,
    run_comparison,
    run_system,
    with_dataset,
)
from tests.fakes import (
    FakeAgent,
    ScriptedJudge,
    make_citation,
    make_result,
)


def _execution(name: str = "buscar_documentos", ok: bool = True) -> ToolExecution:
    return ToolExecution(
        name=name,
        arguments={"consulta": "x"},
        ok=ok,
        content_preview="vista",
        latency_ms=5.0,
    )


def _task(**criteria: object) -> Tarea:
    return Tarea(id="t", pregunta="pregunta", criterios=Criterios(**criteria))


def _checks(task: Tarea, result: object) -> dict[str, bool]:
    return {check.nombre: check.ok for check in evaluate_criteria(task, result)}  # type: ignore[arg-type]


def test_contiene_y_contiene_alguno() -> None:
    task = _task(contiene=["recuperación"], contiene_alguno=["contexto", "bucle"])
    result = make_result("La recuperación usa el contexto.")
    checks = _checks(task, result)
    assert checks["contiene:recuperación"] is True
    assert checks["contiene_alguno"] is True


def test_contiene_falla_y_no_contiene() -> None:
    task = _task(contiene=["agente"], no_contiene=["secreto"])
    checks = _checks(task, make_result("Un texto con secreto."))
    assert checks["contiene:agente"] is False
    assert checks["no_contiene:secreto"] is False


def test_regex_valida_e_invalida() -> None:
    task = _task(regex=r"\d+ documentos")
    assert _checks(task, make_result("Hay 5 documentos."))["regex"] is True
    assert _checks(task, make_result("Hay varios."))["regex"] is False
    assert _checks(_task(regex="[("), make_result("x"))["regex"] is False


def test_numero_con_tolerancia() -> None:
    task = _task(numero=750.0, tolerancia=0.5)
    assert _checks(task, make_result("Aporta 750 caracteres."))["numero:750"] is True
    assert _checks(task, make_result("Aporta 900."))["numero:750"] is False
    assert (
        _checks(_task(numero=0.0375, tolerancia=0.0001), make_result("0,0375 USD"))["numero:0.0375"]
        is True
    )


def test_rechazo_y_cita() -> None:
    task = _task(rechazo=True, exige_cita=True)
    checks = _checks(task, make_result(NO_ANSWER))
    assert checks["rechazo"] is True
    assert checks["exige_cita"] is False
    checks = _checks(_task(rechazo=True), make_result("Marte no tiene capital."))
    assert checks["rechazo"] is False
    assert _checks(_task(exige_cita=True), make_result("Dato [1]."))["exige_cita"] is True
    variant = _checks(
        _task(rechazo=True),
        make_result("No encuentro información sobre la capital de Marte."),
    )
    assert variant["rechazo"] is True


def test_los_criterios_ignoran_acentos() -> None:
    task = _task(contiene=["recuperacion", "generacion"])
    checks = _checks(task, make_result("La recuperación y la generación."))
    assert checks["contiene:recuperacion"] is True
    assert checks["contiene:generacion"] is True


def test_las_citas_no_cuentan_como_numeros() -> None:
    task = _task(numero=750.0, tolerancia=0.5)
    assert _checks(task, make_result("Aporta 375 caracteres [750]."))["numero:750"] is False
    assert _checks(task, make_result("Aporta 750 caracteres [1]."))["numero:750"] is True


def test_pasos_y_herramientas() -> None:
    task = _task(
        max_pasos=2,
        herramientas=["buscar_documentos"],
        herramientas_prohibidas=["calcular"],
    )
    result = make_result(
        "ok",
        steps=3,
        executions=[_execution("buscar_documentos"), _execution("calcular")],
    )
    checks = _checks(task, result)
    assert checks["max_pasos:2"] is False
    assert checks["herramientas_requeridas"] is True
    assert checks["herramientas_prohibidas"] is False

    missing = _checks(task, make_result("ok", executions=[_execution("calcular")]))
    assert missing["herramientas_requeridas"] is False


def test_error_y_respuesta_vacia() -> None:
    checks = _checks(_task(), make_result("", error="boom"))
    assert checks["sin_error"] is False
    assert checks["respuesta_no_vacia"] is False


async def test_run_system_agrega_metricas(settings: Settings) -> None:
    source = [make_citation(1)]
    good = make_result(
        "La respuesta correcta [1].",
        sources=source,
        context="contexto de apoyo",
        steps=2,
        tool_calls=1,
        executions=[_execution("buscar_documentos")],
    )
    bad = make_result("Sin cita.", sources=source, steps=1)
    tasks = [
        _task(contiene=["correcta"], exige_cita=True, herramientas=["buscar_documentos"]),
        _task(contiene=["imposible"]),
    ]
    seen: list[tuple[str, int, str, bool]] = []

    report = await run_system(
        FakeAgent([good, bad]),
        tasks,
        settings=settings,
        on_task=lambda name, index, task, outcome: seen.append(
            (name, index, task.id, outcome.success)
        ),
    )
    assert len(report.outcomes) == 2
    assert report.metrics["tasa_exito"] == pytest.approx(0.5)
    assert report.metrics["recall_herramientas"] == pytest.approx(1.0)
    assert report.metrics["tokens_totales"] == pytest.approx(30)
    assert report.metrics["tasa_citas_validas"] == pytest.approx(0.5)
    assert report.metrics["cobertura_citas"] == pytest.approx(0.5)
    assert seen[0] == ("agente", 1, "t", True)
    assert seen[1][3] is False


async def test_el_exito_no_exige_herramientas(settings: Settings) -> None:
    """La respuesta puede ser correcta aunque el proceso no use la herramienta esperada."""

    result = make_result("La respuesta correcta [1].", sources=[make_citation(1)])
    task = _task(contiene=["correcta"], exige_cita=True, herramientas=["buscar_documentos"])

    report = await run_system(FakeAgent([result]), [task], settings=settings)

    assert report.outcomes[0].success is True
    assert report.outcomes[0].tool_recall == pytest.approx(0.0)
    assert report.metrics["tasa_exito"] == pytest.approx(1.0)


async def test_run_system_absorbe_fallos_del_agente(settings: Settings) -> None:
    class ExplodingAgent:
        async def run(self, question: str) -> object:
            raise RuntimeError("roto")

    report = await run_system(ExplodingAgent(), [_task()], settings=settings)
    assert report.outcomes[0].result.error == "RuntimeError: roto"
    assert report.metrics["tasa_errores"] == pytest.approx(1.0)


async def test_run_system_con_juez(settings: Settings) -> None:
    judge = ScriptedJudge(
        [
            '{"afirmaciones": [{"texto": "a", "soportada": true}, '
            '{"texto": "b", "soportada": false}]}'
        ]
    )
    result = make_result(
        "Una respuesta [1].",
        sources=[make_citation(1)],
        context="contexto",
    )
    report = await run_system(
        FakeAgent([result]),
        [_task()],
        settings=settings,
        judge=judge,
    )
    outcome = report.outcomes[0]
    assert outcome.judge is not None
    assert outcome.judge.total == 2
    assert report.metrics["tasa_alucinacion"] == pytest.approx(0.5)
    assert report.metrics["casos_con_juez"] == pytest.approx(1.0)
    assert report.metrics["errores_juez"] == pytest.approx(0.0)


async def test_el_juez_omite_negativas_y_contexto_vacio(settings: Settings) -> None:
    judge = ScriptedJudge()
    results = [
        make_result(NO_ANSWER, sources=[make_citation(1)], context="contexto"),
        make_result("Una respuesta [1].", sources=[make_citation(1)], context=""),
    ]
    report = await run_system(
        FakeAgent(results), [_task(), _task()], settings=settings, judge=judge
    )
    assert judge.calls == 0
    assert report.metrics["casos_con_juez"] == pytest.approx(0.0)


async def test_el_juez_no_tumba_la_evaluacion(settings: Settings) -> None:
    class BrokenJudge:
        name = "juez"
        chat_model = "juez"
        embedding_model = "juez"

        async def complete(self, *args: object, **kwargs: object) -> Completion:
            raise RuntimeError("juez roto")

        async def embed(self, texts: object) -> list[list[float]]:
            del texts
            return []

        async def aclose(self) -> None:
            return None

    result = make_result("Una respuesta [1].", sources=[make_citation(1)], context="contexto")
    report = await run_system(
        FakeAgent([result]),
        [_task()],
        settings=settings,
        judge=BrokenJudge(),  # type: ignore[arg-type]
    )
    assert report.outcomes[0].judge_error == "RuntimeError: juez roto"
    assert report.metrics["errores_juez"] == pytest.approx(1.0)


async def test_run_comparison_y_with_dataset(settings: Settings) -> None:
    agent_result = make_result("El agente acierta [1].", sources=[make_citation(1)], steps=2)
    baseline_result = make_result("La base falla.", sources=[make_citation(1)], steps=1)
    tasks = [_task(contiene=["acierta"], exige_cita=True)]
    golden = GoldenSet(nombre="demo", descripcion="descripción", tareas=tasks)

    report = await run_comparison(
        FakeAgent([agent_result]),
        FakeAgent([baseline_result]),
        tasks,
        settings=settings,
    )
    assert isinstance(report, ComparisonReport)
    assert report.systems["agente"].metrics["tasa_exito"] == pytest.approx(1.0)
    assert report.systems["linea_base"].metrics["tasa_exito"] == pytest.approx(0.0)
    assert report.comparison["tasa_exito"]["mejor"] == "mayor"
    assert report.comparison["latencia_p50_ms"]["mejor"] == "menor"
    assert report.comparison["tasa_exito"]["delta"] == pytest.approx(1.0)
    assert report.config["embeddings_modelo"] == "fake"

    enriched = with_dataset(report, golden, dataset="tareas.yaml")
    assert enriched.dataset == "tareas.yaml"
    assert enriched.description == "descripción"
    assert enriched.config["golden_set"] == "demo"
    payload = enriched.to_dict()
    assert payload["sistemas"]["agente"]["tareas"][0]["exito"] is True


async def test_informe_resuelve_embeddings_por_defecto(settings: Settings) -> None:
    sin_modelo = settings.model_copy(update={"embedding_model": None})
    result = make_result("ok", sources=[make_citation(1)])
    report = await run_comparison(
        FakeAgent([result]),
        FakeAgent([make_result("ok", sources=[make_citation(1)])]),
        [_task()],
        settings=sin_modelo,
    )
    assert report.config["embeddings_modelo"] == "nomic-embed-text"


async def test_comparacion_con_base_cero(settings: Settings) -> None:
    result = make_result("ok", sources=[make_citation(1)])
    report = await run_comparison(
        FakeAgent([result]),
        FakeAgent([make_result("ok", sources=[make_citation(1)])]),
        [_task()],
        settings=settings,
    )
    # Las tasas de alucinación son 0 en ambos: la mejora relativa se define como 0.
    assert report.comparison["tasa_alucinacion"]["mejora_relativa"] == pytest.approx(0.0)


def test_cargar_golden(tmp_path: Path) -> None:
    path = tmp_path / "tareas.yaml"
    path.write_text(
        "nombre: demo\ntareas:\n  - id: uno\n    pregunta: ¿Qué es RAG?\n",
        encoding="utf-8",
    )
    golden = load_golden(path)
    assert golden.nombre == "demo"
    assert golden.tareas[0].id == "uno"


def test_cargar_golden_inexistente(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no se encontró"):
        load_golden(tmp_path / "no.yaml")


def test_cargar_golden_yaml_invalido(tmp_path: Path) -> None:
    path = tmp_path / "tareas.yaml"
    path.write_text("tareas: [", encoding="utf-8")
    with pytest.raises(ValueError, match="YAML inválido"):
        load_golden(path)


def test_cargar_golden_debe_ser_objeto(tmp_path: Path) -> None:
    path = tmp_path / "tareas.yaml"
    path.write_text("- uno\n- dos\n", encoding="utf-8")
    with pytest.raises(ValueError, match="objeto YAML"):
        load_golden(path)


def test_cargar_golden_invalido(tmp_path: Path) -> None:
    path = tmp_path / "tareas.yaml"
    path.write_text("tareas: []\n", encoding="utf-8")
    with pytest.raises(ValueError, match="golden set inválido"):
        load_golden(path)
