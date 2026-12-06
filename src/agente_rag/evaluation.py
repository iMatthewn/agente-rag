"""Evaluación del agente frente a la línea base RAG.

El informe responde tres preguntas separadas:

1. ¿La tarea se cumplió? (criterios deterministas sobre la respuesta)
2. ¿Se eligieron bien las herramientas? (recall y precisión)
3. ¿La respuesta está respaldada? (citas y juez de fidelidad)

La línea base usa el mismo corpus, modelo y tareas, sin herramientas ni bucle. Es la
comparación honesta: si el agente no mejora, el README lo dirá.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

import yaml
from asistente_rag.evaluation.metrics import mean, normalize, percentile
from asistente_rag.providers.base import LLMProvider
from evaluacion_rag.citations import (
    citation_coverage,
    citation_validity,
    invalid_citations,
)
from evaluacion_rag.judge import JudgeVerdict, judge_answer
from pydantic import BaseModel, Field, ValidationError

from agente_rag.config import Settings
from agente_rag.domain import AgentResult, EventKind
from agente_rag.sources import extract_citations, fold, is_refusal

_NUMBER = re.compile(r"-?\d{1,3}(?:\.\d{3})+(?:,\d+)?|-?\d+(?:[.,]\d+)?")


def _normalize(text: str) -> str:
    """Normaliza sin acentos: el modelo escribe «recuperación», el criterio no."""

    return normalize(fold(text))


class Criterios(BaseModel):
    """Criterios deterministas de éxito, sin depender del juez."""

    contiene: list[str] = Field(default_factory=list)
    contiene_alguno: list[str] = Field(default_factory=list)
    no_contiene: list[str] = Field(default_factory=list)
    regex: str | None = None
    numero: float | None = None
    tolerancia: float = Field(default=0.01, ge=0)
    rechazo: bool = False
    exige_cita: bool = False
    max_pasos: int | None = Field(default=None, ge=1)
    herramientas: list[str] = Field(default_factory=list)
    herramientas_prohibidas: list[str] = Field(default_factory=list)


class Tarea(BaseModel):
    id: str
    pregunta: str = Field(min_length=1)
    criterios: Criterios = Field(default_factory=Criterios)
    notas: str | None = None


class GoldenSet(BaseModel):
    nombre: str = "agente"
    descripcion: str | None = None
    tareas: list[Tarea] = Field(min_length=1)


def load_golden(path: Path) -> GoldenSet:
    """Carga el golden set YAML con errores legibles en español."""

    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ValueError(f"no se encontró el golden set: {path}") from exc
    except yaml.YAMLError as exc:
        raise ValueError(f"YAML inválido en {path}: {exc}") from exc

    if not isinstance(raw, dict):
        raise ValueError("el golden set debe ser un objeto YAML con la clave 'tareas'")
    try:
        return GoldenSet.model_validate(raw)
    except ValidationError as exc:
        raise ValueError(f"golden set inválido: {exc}") from exc


class RunnableAgent(Protocol):
    async def run(self, question: str) -> AgentResult: ...


@dataclass(frozen=True, slots=True)
class CriteriaCheck:
    nombre: str
    ok: bool
    detalle: str = ""
    grupo: str = "respuesta"

    def to_dict(self) -> dict[str, Any]:
        return {
            "nombre": self.nombre,
            "ok": self.ok,
            "detalle": self.detalle,
            "grupo": self.grupo,
        }


@dataclass(frozen=True, slots=True)
class TaskOutcome:
    task: Tarea
    result: AgentResult
    success: bool
    checks: list[CriteriaCheck]
    tool_recall: float
    tool_precision: float
    called_tools: list[str]
    unexpected_tools: list[str]
    citation_validity: float
    citation_coverage: float
    invalid_citations: list[int]
    cost_usd: float
    judge: JudgeVerdict | None = None
    judge_error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.task.id,
            "pregunta": self.task.pregunta,
            "notas": self.task.notas,
            "exito": self.success,
            "criterios": [check.to_dict() for check in self.checks],
            "metricas": {
                "recall_herramientas": self.tool_recall,
                "precision_herramientas": self.tool_precision,
                "herramientas_llamadas": self.called_tools,
                "herramientas_inesperadas": self.unexpected_tools,
                "validez_citas": self.citation_validity,
                "cobertura_citas": self.citation_coverage,
                "citas_invalidas": self.invalid_citations,
                "pasos": self.result.steps,
                "llamadas_herramientas": self.result.tool_calls,
                "latencia_ms": round(self.result.latency_ms, 1),
                "tokens_prompt": self.result.prompt_tokens,
                "tokens_completion": self.result.completion_tokens,
                "tokens_totales": self.result.total_tokens,
                "coste_usd": self.cost_usd,
            },
            "juez": None if self.judge is None else _judge_dict(self.judge),
            "error_juez": self.judge_error,
            "resultado": self.result.to_dict(),
        }


@dataclass(frozen=True, slots=True)
class SystemReport:
    name: str
    outcomes: list[TaskOutcome]
    metrics: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "nombre": self.name,
            "metricas": self.metrics,
            "tareas": [outcome.to_dict() for outcome in self.outcomes],
        }


@dataclass(frozen=True, slots=True)
class ComparisonReport:
    generated_at: str
    dataset: str
    description: str | None
    config: dict[str, Any]
    systems: dict[str, SystemReport]
    comparison: dict[str, dict[str, Any]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "generado_en": self.generated_at,
            "dataset": self.dataset,
            "descripcion": self.description,
            "configuracion": self.config,
            "sistemas": {name: report.to_dict() for name, report in self.systems.items()},
            "comparacion": self.comparison,
        }


ProgressCallback = Callable[[str, int, Tarea, TaskOutcome], None]

_HIGHER_IS_BETTER = {
    "tasa_exito",
    "recall_herramientas",
    "precision_herramientas",
    "tasa_citas_validas",
    "cobertura_citas",
    "tasa_soporte",
}
_LOWER_IS_BETTER = {
    "latencia_p50_ms",
    "latencia_p95_ms",
    "latencia_media_ms",
    "tokens_totales",
    "coste_usd",
    "tasa_alucinacion",
}


def _judge_dict(verdict: JudgeVerdict) -> dict[str, Any]:
    return {
        "afirmaciones": [
            {"texto": claim.text, "soportada": claim.supported} for claim in verdict.claims
        ],
        "tasa_alucinacion": verdict.hallucination_rate,
        "tasa_soporte": verdict.support_rate,
        "error": verdict.error,
        "latencia_ms": round(verdict.latency_ms, 1),
        "tokens_totales": verdict.total_tokens,
    }


def _parse_number(token: str) -> float:
    """Interpreta coma decimal y punto de miles sin ambigüedad innecesaria."""

    if token.count(".") > 1:
        return float(token.replace(".", "").replace(",", "."))
    if "," in token:
        return float(token.replace(".", "").replace(",", "."))
    integer, _, fraction = token.partition(".")
    if fraction and len(fraction) == 3 and integer not in {"0", "-0", ""}:
        return float(integer + fraction)
    return float(token)


def _numbers(text: str) -> list[float]:
    # Las citas [1] no son datos de la respuesta: no deben satisfacer un número.
    without_citations = re.sub(r"\[\d+\]", " ", text)
    values: list[float] = []
    for match in _NUMBER.findall(without_citations):
        try:
            values.append(_parse_number(match))
        except ValueError:
            continue
    return values


def evaluate_criteria(task: Tarea, result: AgentResult) -> list[CriteriaCheck]:
    """Convierte los criterios declarativos en comprobaciones explícitas."""

    criteria = task.criterios
    answer = _normalize(result.answer)
    checks: list[CriteriaCheck] = []

    for phrase in criteria.contiene:
        checks.append(
            CriteriaCheck(
                nombre=f"contiene:{phrase}",
                ok=_normalize(phrase) in answer,
                detalle="" if _normalize(phrase) in answer else "no aparece en la respuesta",
            )
        )

    if criteria.contiene_alguno:
        found = [phrase for phrase in criteria.contiene_alguno if _normalize(phrase) in answer]
        checks.append(
            CriteriaCheck(
                nombre="contiene_alguno",
                ok=bool(found),
                detalle=", ".join(found) if found else "ninguna alternativa aparece",
            )
        )

    for phrase in criteria.no_contiene:
        present = _normalize(phrase) in answer
        checks.append(
            CriteriaCheck(
                nombre=f"no_contiene:{phrase}",
                ok=not present,
                detalle="aparece y no debería" if present else "",
            )
        )

    if criteria.regex:
        try:
            matched = (
                re.search(fold(criteria.regex), fold(result.answer), re.IGNORECASE) is not None
            )
            detail = "" if matched else "el patrón no coincide"
        except re.error as exc:
            matched = False
            detail = f"regex inválida: {exc}"
        checks.append(CriteriaCheck(nombre="regex", ok=matched, detalle=detail))

    if criteria.numero is not None:
        values = _numbers(result.answer)
        number_ok = any(abs(value - criteria.numero) <= criteria.tolerancia for value in values)
        checks.append(
            CriteriaCheck(
                nombre=f"numero:{criteria.numero:g}",
                ok=number_ok,
                detalle=f"números detectados: {values}" if not number_ok else "",
            )
        )

    if criteria.rechazo:
        refused = is_refusal(result.answer)
        checks.append(
            CriteriaCheck(
                nombre="rechazo",
                ok=refused,
                detalle="" if refused else "no usó la negativa explícita",
            )
        )

    if criteria.exige_cita:
        cited = bool(extract_citations(result.answer))
        checks.append(
            CriteriaCheck(
                nombre="exige_cita",
                ok=cited,
                detalle="" if cited else "la respuesta no incluye ninguna cita [n]",
            )
        )

    if criteria.max_pasos is not None:
        checks.append(
            CriteriaCheck(
                nombre=f"max_pasos:{criteria.max_pasos}",
                ok=result.steps <= criteria.max_pasos,
                detalle=f"pasos={result.steps}",
                grupo="proceso",
            )
        )

    if criteria.herramientas:
        called = {execution.name for execution in result.tool_executions if execution.ok}
        missing = [name for name in criteria.herramientas if name not in called]
        checks.append(
            CriteriaCheck(
                nombre="herramientas_requeridas",
                ok=not missing,
                detalle=f"faltaron: {', '.join(missing)}" if missing else "",
                grupo="proceso",
            )
        )

    if criteria.herramientas_prohibidas:
        used = {execution.name for execution in result.tool_executions}
        forbidden = [name for name in criteria.herramientas_prohibidas if name in used]
        checks.append(
            CriteriaCheck(
                nombre="herramientas_prohibidas",
                ok=not forbidden,
                detalle=f"se usaron: {', '.join(forbidden)}" if forbidden else "",
            )
        )

    checks.append(
        CriteriaCheck(
            nombre="sin_error",
            ok=result.error is None,
            detalle=result.error or "",
        )
    )
    checks.append(
        CriteriaCheck(
            nombre="respuesta_no_vacia",
            ok=bool(result.answer.strip()),
            detalle="" if result.answer.strip() else "respuesta vacía",
        )
    )
    return checks


def _tool_metrics(
    task: Tarea,
    result: AgentResult,
) -> tuple[float, float, list[str], list[str]]:
    called = [execution.name for execution in result.tool_executions if execution.ok]
    expected = set(task.criterios.herramientas)
    called_set = set(called)

    recall = len(expected & called_set) / len(expected) if expected else 1.0
    precision = (
        len(expected & called_set) / len(called) if called else (1.0 if not expected else 0.0)
    )

    unexpected = sorted(called_set - expected)
    return recall, precision, called, unexpected


def _cost(result: AgentResult, settings: Settings) -> float:
    return (
        result.prompt_tokens / 1_000_000 * settings.price_input_per_million
        + result.completion_tokens / 1_000_000 * settings.price_output_per_million
    )


async def _judge_outcome(
    judge: LLMProvider | None,
    task: Tarea,
    result: AgentResult,
) -> tuple[JudgeVerdict | None, str | None]:
    if judge is None or not result.answer.strip() or not result.context.strip():
        return None, None
    if is_refusal(result.answer):
        return None, None
    try:
        verdict = await judge_answer(judge, task.pregunta, result.context, result.answer)
    except Exception as exc:  # El juez no debe tumbar la evaluación
        return None, f"{type(exc).__name__}: {exc}"
    return verdict, verdict.error


def _failed_result(question: str, error: str) -> AgentResult:
    return AgentResult(
        question=question,
        answer="",
        citations=[],
        all_sources=[],
        trace=[],
        steps=0,
        tool_calls=0,
        prompt_tokens=0,
        completion_tokens=0,
        latency_ms=0.0,
        stopped_reason="error",
        error=error,
    )


async def run_system(
    agent: RunnableAgent,
    tasks: Sequence[Tarea],
    *,
    settings: Settings,
    judge: LLMProvider | None = None,
    name: str = "agente",
    on_task: ProgressCallback | None = None,
) -> SystemReport:
    """Ejecuta todas las tareas contra un sistema y agrega sus métricas."""

    outcomes: list[TaskOutcome] = []
    for index, task in enumerate(tasks, start=1):
        try:
            result = await agent.run(task.pregunta)
        except Exception as exc:  # Defensa extra si un agente no cumple el contrato
            result = _failed_result(task.pregunta, f"{type(exc).__name__}: {exc}")

        checks = evaluate_criteria(task, result)
        tool_recall, tool_precision, called, unexpected = _tool_metrics(task, result)
        n_sources = len(result.all_sources)
        verdict, judge_error = await _judge_outcome(judge, task, result)

        outcome = TaskOutcome(
            task=task,
            result=result,
            # El éxito mide la respuesta. El uso de herramientas es una métrica de
            # proceso aparte: así la línea base no se penaliza dos veces por no tenerlas.
            success=all(check.ok for check in checks if check.grupo != "proceso"),
            checks=checks,
            tool_recall=tool_recall,
            tool_precision=tool_precision,
            called_tools=called,
            unexpected_tools=unexpected,
            citation_validity=citation_validity(result.answer, n_sources),
            citation_coverage=citation_coverage(result.answer, n_sources),
            invalid_citations=invalid_citations(result.answer, n_sources),
            cost_usd=_cost(result, settings),
            judge=verdict,
            judge_error=judge_error,
        )
        outcomes.append(outcome)
        if on_task is not None:
            on_task(name, index, task, outcome)

    return SystemReport(name=name, outcomes=outcomes, metrics=_aggregate(outcomes, settings))


def _aggregate(outcomes: Sequence[TaskOutcome], settings: Settings) -> dict[str, float]:
    if not outcomes:
        return {}

    answers = [outcome.result for outcome in outcomes]
    judgeable = [
        outcome for outcome in outcomes if outcome.judge is not None and outcome.judge.total > 0
    ]
    citable = [
        outcome
        for outcome in outcomes
        if not is_refusal(outcome.result.answer) and outcome.result.all_sources
    ]

    return {
        "tasa_exito": mean([float(outcome.success) for outcome in outcomes]),
        "recall_herramientas": mean([outcome.tool_recall for outcome in outcomes]),
        "precision_herramientas": mean([outcome.tool_precision for outcome in outcomes]),
        "pasos_media": mean([float(result.steps) for result in answers]),
        "herramientas_media": mean([float(result.tool_calls) for result in answers]),
        "latencia_p50_ms": percentile([result.latency_ms for result in answers], 50),
        "latencia_p95_ms": percentile([result.latency_ms for result in answers], 95),
        "latencia_media_ms": mean([result.latency_ms for result in answers]),
        "tokens_prompt": float(sum(result.prompt_tokens for result in answers)),
        "tokens_completion": float(sum(result.completion_tokens for result in answers)),
        "tokens_totales": float(sum(result.total_tokens for result in answers)),
        "coste_usd": sum(outcome.cost_usd for outcome in outcomes),
        "tasa_errores": mean([float(result.error is not None) for result in answers]),
        "tasa_abortos": mean([float(result.stopped_reason != "respuesta") for result in answers]),
        "tasa_guardrails": mean(
            [
                float(any(event.kind == EventKind.GUARDRAIL for event in result.trace))
                for result in answers
            ]
        ),
        "tasa_rechazos": mean([float(is_refusal(result.answer)) for result in answers]),
        "tasa_citas_validas": mean([outcome.citation_validity for outcome in citable]),
        "cobertura_citas": mean([outcome.citation_coverage for outcome in citable]),
        "tasa_alucinacion": mean(
            [outcome.judge.hallucination_rate for outcome in judgeable if outcome.judge]
        ),
        "tasa_soporte": mean(
            [outcome.judge.support_rate for outcome in judgeable if outcome.judge]
        ),
        "casos_con_juez": float(len(judgeable)),
        "errores_juez": float(
            sum(
                1
                for outcome in outcomes
                if outcome.judge_error
                or (outcome.judge is not None and outcome.judge.error is not None)
            )
        ),
        "precio_entrada_por_millon": settings.price_input_per_million,
        "precio_salida_por_millon": settings.price_output_per_million,
    }


def _compare(agent: SystemReport, baseline: SystemReport) -> dict[str, dict[str, Any]]:
    comparison: dict[str, dict[str, Any]] = {}
    for metric in sorted(_HIGHER_IS_BETTER | _LOWER_IS_BETTER):
        agent_value = agent.metrics.get(metric, 0.0)
        baseline_value = baseline.metrics.get(metric, 0.0)
        higher_is_better = metric in _HIGHER_IS_BETTER
        if baseline_value == 0:
            relative = 0.0
        elif higher_is_better:
            relative = (agent_value - baseline_value) / baseline_value
        else:
            relative = (baseline_value - agent_value) / baseline_value
        comparison[metric] = {
            "agente": agent_value,
            "linea_base": baseline_value,
            "delta": agent_value - baseline_value,
            "mejora_relativa": relative,
            "mejor": "mayor" if higher_is_better else "menor",
        }
    return comparison


def embedding_model_name(settings: Settings) -> str:
    """Nombre efectivo del modelo de embeddings, igual que el proveedor.

    ``settings.embedding_model`` puede venir vacío porque el proveedor elige un
    valor por defecto; el informe debe mostrar el que se usó de verdad.
    """

    if settings.embedding_model:
        return settings.embedding_model
    provider = settings.embedding_provider or settings.llm_provider
    return "nomic-embed-text" if provider.value == "ollama" else "text-embedding-3-small"


async def run_comparison(
    agent: RunnableAgent,
    baseline: RunnableAgent,
    tasks: Sequence[Tarea],
    *,
    settings: Settings,
    judge: LLMProvider | None = None,
    on_task: ProgressCallback | None = None,
) -> ComparisonReport:
    """Ejecuta agente y línea base sobre las mismas tareas."""

    agent_report = await run_system(
        agent,
        tasks,
        settings=settings,
        judge=judge,
        name="agente",
        on_task=on_task,
    )
    baseline_report = await run_system(
        baseline,
        tasks,
        settings=settings,
        judge=judge,
        name="linea_base",
        on_task=on_task,
    )
    return ComparisonReport(
        generated_at=datetime.now(UTC).isoformat(),
        dataset="",
        description=None,
        config={
            "proveedor": settings.llm_provider.value,
            "modelo": settings.llm_model,
            "embeddings_proveedor": (settings.embedding_provider or settings.llm_provider).value,
            "embeddings_modelo": embedding_model_name(settings),
            "top_k": settings.top_k,
            "temperatura": settings.temperature,
            "max_pasos": settings.max_steps,
            "max_herramientas": settings.max_tool_calls,
            "juez": judge is not None,
            "juez_modelo": settings.judge_model or settings.llm_model,
        },
        systems={"agente": agent_report, "linea_base": baseline_report},
        comparison=_compare(agent_report, baseline_report),
    )


def with_dataset(
    report: ComparisonReport,
    golden: GoldenSet,
    *,
    dataset: str,
) -> ComparisonReport:
    """Completa los metadatos del informe sin mutar el original."""

    return ComparisonReport(
        generated_at=report.generated_at,
        dataset=dataset,
        description=golden.descripcion,
        config={**report.config, "golden_set": golden.nombre},
        systems=report.systems,
        comparison=report.comparison,
    )


__all__ = [
    "ComparisonReport",
    "CriteriaCheck",
    "Criterios",
    "GoldenSet",
    "ProgressCallback",
    "SystemReport",
    "Tarea",
    "TaskOutcome",
    "embedding_model_name",
    "evaluate_criteria",
    "load_golden",
    "run_comparison",
    "run_system",
    "with_dataset",
]
