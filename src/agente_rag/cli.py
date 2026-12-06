"""Interfaz de línea de comandos del agente."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any

import typer
import uvicorn
from asistente_rag.logging import configure_logging
from asistente_rag.providers.factory import build_embedding_provider, build_provider
from asistente_rag.rag.pipeline import IngestStats, ingest_path
from asistente_rag.rag.store import ChromaStore
from rich.console import Console
from rich.table import Table

from agente_rag.baseline import BaselineAgent
from agente_rag.config import Settings, load_settings
from agente_rag.domain import AgentResult
from agente_rag.evaluation import (
    ComparisonReport,
    GoldenSet,
    TaskOutcome,
    embedding_model_name,
    load_golden,
    run_comparison,
    run_system,
    with_dataset,
)
from agente_rag.health import check_tool_calling
from agente_rag.provider import build_judge_provider
from agente_rag.report import publish
from agente_rag.runtime import build_runtime

app = typer.Typer(
    name="agente-rag",
    help="Agente documental con herramientas, trazas y guardrails.",
    no_args_is_help=True,
)
console = Console(safe_box=True)


def _prepare() -> Settings:
    settings = load_settings()
    configure_logging(settings.log_level, json_logs=settings.log_json)
    return settings


def _store(settings: Settings) -> ChromaStore:
    return ChromaStore(settings.chroma_dir, settings.collection_name)


@app.command()
def ingerir(
    ruta: Annotated[
        Path | None,
        typer.Option("--ruta", "-r", help="Archivo o carpeta con documentos."),
    ] = None,
    reiniciar: Annotated[
        bool,
        typer.Option("--reiniciar", help="Borra el índice antes de indexar."),
    ] = False,
) -> None:
    """Indexa documentos Markdown, de texto o PDF en la base vectorial."""

    settings = _prepare()
    target = ruta or settings.data_dir
    embedder = build_embedding_provider(settings)
    store = _store(settings)

    async def _run() -> IngestStats:
        try:
            return await ingest_path(
                target,
                store,
                embedder,
                settings,
                reset=reiniciar,
            )
        finally:
            await embedder.aclose()

    stats = asyncio.run(_run())
    typer.echo(f"documentos={stats.documents}")
    typer.echo(f"fragmentos={stats.chunks}")
    typer.echo(f"fuentes={len(stats.sources)}")


def _print_answer(result: AgentResult) -> None:
    typer.echo(result.answer)
    if result.citations:
        typer.echo("\nFuentes citadas:", err=True)
        for source in result.citations:
            page = f", página {source.page}" if source.page is not None else ""
            typer.echo(
                f"  [{source.n}] {source.title} ({source.source}{page})",
                err=True,
            )
    elif result.all_sources:
        typer.echo(
            f"\n[aviso] el modelo no citó ninguna de las {len(result.all_sources)} "
            "fuentes disponibles",
            err=True,
        )
    typer.echo(
        f"\n[pasos={result.steps} herramientas={result.tool_calls} "
        f"latencia={result.latency_ms:.0f}ms tokens={result.total_tokens} "
        f"fin={result.stopped_reason}]",
        err=True,
    )
    if result.error:
        typer.echo(f"[error] {result.error}", err=True)


@app.command()
def preguntar(
    pregunta: Annotated[str, typer.Argument(help="Pregunta para el agente.")],
    traza: Annotated[
        Path | None,
        typer.Option("--traza", "-t", help="Escribe el resultado completo, con la traza."),
    ] = None,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Imprime el resultado completo como JSON."),
    ] = False,
    verbose: Annotated[
        bool,
        typer.Option("--verbose", "-v", help="Muestra cada evento de la traza."),
    ] = False,
) -> None:
    """Responde una pregunta usando herramientas y deja una traza auditable."""

    settings = _prepare()
    runtime = build_runtime(settings)

    async def _run() -> AgentResult:
        try:
            return await runtime.agent.run(pregunta)
        finally:
            await runtime.aclose()

    result = asyncio.run(_run())

    if json_output:
        typer.echo(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
    else:
        _print_answer(result)

    if verbose:
        typer.echo("\nTraza:", err=True)
        for event in result.trace:
            latency = f" ({event.latency_ms:.0f} ms)" if event.latency_ms is not None else ""
            typer.echo(
                f"  #{event.sequence} {event.state.value}/{event.kind.value} "
                f"paso={event.step} {event.detail}{latency}",
                err=True,
            )

    if traza is not None:
        traza.parent.mkdir(parents=True, exist_ok=True)
        traza.write_text(
            json.dumps(result.to_dict(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        typer.echo(f"\nTraza escrita en {traza}", err=True)

    if result.error and not result.answer.strip():
        raise typer.Exit(code=1)


@app.command()
def herramientas(
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Imprime las definiciones como JSON."),
    ] = False,
) -> None:
    """Lista las herramientas y sus esquemas de argumentos."""

    settings = _prepare()
    runtime = build_runtime(settings)

    try:
        definitions = [
            {
                "nombre": tool.name,
                "descripcion": tool.description,
                "parametros": tool.definition().parameters,
            }
            for tool in runtime.tools
        ]
    finally:
        asyncio.run(runtime.aclose())

    if json_output:
        typer.echo(json.dumps(definitions, ensure_ascii=False, indent=2))
        return

    for definition in definitions:
        typer.echo(f"\n{definition['nombre']}")
        typer.echo(f"  {definition['descripcion']}")
        raw_parameters = definition["parametros"]
        parameters = (
            raw_parameters.get("properties", {}) if isinstance(raw_parameters, dict) else {}
        )
        if parameters:
            typer.echo(f"  parámetros: {', '.join(parameters)}")


@app.command()
def salud() -> None:
    """Comprueba proveedor, tool calling, embeddings e índice."""

    settings = _prepare()
    try:
        result = asyncio.run(check_tool_calling(settings))
    except Exception as exc:  # Frontera de la CLI
        typer.echo(f"la comprobación de salud falló: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(json.dumps(result, ensure_ascii=False, indent=2))
    if result["estado"] != "ok":
        raise typer.Exit(code=1)


def _dry_run(golden: GoldenSet, settings: Settings, path: Path) -> None:
    console.print(f"[bold]{len(golden.tareas)} tareas[/bold] en {path}")
    console.print(
        f"modelo={settings.llm_model} embeddings={settings.embedding_model or '—'} "
        f"max_pasos={settings.max_steps} max_herramientas={settings.max_tool_calls}"
    )
    for task in golden.tareas:
        tools = ", ".join(task.criterios.herramientas) or "libre"
        console.print(f"  · {task.id}: {task.pregunta} [herramientas: {tools}]")


def _print_comparison(report: ComparisonReport) -> None:
    agent = report.systems["agente"].metrics
    table = Table(title="Resumen del agente")
    table.add_column("Métrica")
    table.add_column("Valor", justify="right")
    rows = [
        ("Éxito", f"{agent.get('tasa_exito', 0) * 100:.1f} %"),
        ("Recall herramientas", f"{agent.get('recall_herramientas', 0) * 100:.1f} %"),
        ("Precisión herramientas", f"{agent.get('precision_herramientas', 0) * 100:.1f} %"),
        ("Citas válidas", f"{agent.get('tasa_citas_validas', 0) * 100:.1f} %"),
        ("Alucinación", f"{agent.get('tasa_alucinacion', 0) * 100:.1f} %"),
        ("Latencia p50", f"{agent.get('latencia_p50_ms', 0) / 1000:.2f} s"),
        ("Latencia p95", f"{agent.get('latencia_p95_ms', 0) / 1000:.2f} s"),
        ("Tokens", f"{agent.get('tokens_totales', 0):.0f}"),
        (
            "Coste",
            "local" if agent.get("coste_usd", 0) == 0 else f"${agent.get('coste_usd', 0):.4f}",
        ),
    ]
    for label, value in rows:
        table.add_row(label, value)
    console.print(table)

    baseline = report.systems.get("linea_base")
    if baseline is not None:
        table = Table(title="Agente frente a línea base")
        table.add_column("Métrica")
        table.add_column("Agente", justify="right")
        table.add_column("Línea base", justify="right")
        table.add_column("Mejora", justify="right")
        for metric, label in [
            ("tasa_exito", "Éxito"),
            ("latencia_p50_ms", "Latencia p50"),
            ("tokens_totales", "Tokens"),
        ]:
            agent_value = agent.get(metric, 0)
            base_value = baseline.metrics.get(metric, 0)
            delta = report.comparison.get(metric, {}).get("mejora_relativa", 0.0)
            if metric == "tasa_exito":
                agent_text = f"{agent_value * 100:.1f} %"
                base_text = f"{base_value * 100:.1f} %"
            elif metric == "latencia_p50_ms":
                agent_text = f"{agent_value / 1000:.2f} s"
                base_text = f"{base_value / 1000:.2f} s"
            else:
                agent_text = f"{agent_value:.0f}"
                base_text = f"{base_value:.0f}"
            table.add_row(label, agent_text, base_text, f"{delta * 100:+.1f} %")
        console.print(table)


@app.command()
def evaluar(
    tareas: Annotated[
        Path,
        typer.Option("--tareas", "-t", help="Golden set YAML."),
    ] = Path("configs/tareas.yaml"),
    salida: Annotated[
        Path,
        typer.Option("--salida", "-o", help="Informe JSON de salida."),
    ] = Path("reports/eval.json"),
    max_tareas: Annotated[
        int | None,
        typer.Option("--max-tareas", help="Limita el número de tareas."),
    ] = None,
    sin_juez: Annotated[
        bool,
        typer.Option("--sin-juez", help="Desactiva el juez de fidelidad."),
    ] = False,
    sin_linea_base: Annotated[
        bool,
        typer.Option("--sin-linea-base", help="No ejecuta el RAG de una sola pasada."),
    ] = False,
    seco: Annotated[
        bool,
        typer.Option("--seco", help="Muestra las tareas sin llamar a ningún modelo."),
    ] = False,
) -> None:
    """Ejecuta el golden set, compara con la línea base y publica el informe."""

    settings = _prepare()
    try:
        golden = load_golden(tareas)
    except ValueError as exc:
        console.print(f"[red]golden set inválido:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    selected = golden.tareas[:max_tareas] if max_tareas is not None else golden.tareas
    if not selected:
        console.print("[red]el golden set no contiene tareas[/red]")
        raise typer.Exit(code=1)
    if seco:
        _dry_run(golden.model_copy(update={"tareas": selected}), settings, tareas)
        return

    runtime = build_runtime(settings)
    baseline_chat = None if sin_linea_base else build_provider(settings)
    judge = None if sin_juez or not settings.judge else build_judge_provider(settings)

    def on_task(name: str, index: int, task: Any, outcome: TaskOutcome) -> None:
        mark = "[green]OK[/green]" if outcome.success else "[red]FALLO[/red]"
        console.print(
            f"  {mark} {index:>2}/{len(selected)} [{name}] {task.id} "
            f"({outcome.result.steps} pasos, {outcome.result.latency_ms:.0f} ms)"
        )

    async def _run() -> ComparisonReport:
        try:
            if sin_linea_base or baseline_chat is None:
                system = await run_system(
                    runtime.agent,
                    selected,
                    settings=settings,
                    judge=judge,
                    name="agente",
                    on_task=on_task,
                )
                report = ComparisonReport(
                    generated_at=datetime.now(UTC).isoformat(),
                    dataset="",
                    description=None,
                    config={
                        "proveedor": settings.llm_provider.value,
                        "modelo": settings.llm_model,
                        "embeddings_modelo": embedding_model_name(settings),
                        "top_k": settings.top_k,
                        "temperatura": settings.temperature,
                        "max_pasos": settings.max_steps,
                        "max_herramientas": settings.max_tool_calls,
                        "juez": judge is not None,
                    },
                    systems={"agente": system},
                )
            else:
                baseline = BaselineAgent(
                    baseline_chat,
                    runtime.embedder,
                    runtime.store,
                    settings,
                )
                report = await run_comparison(
                    runtime.agent,
                    baseline,
                    selected,
                    settings=settings,
                    judge=judge,
                    on_task=on_task,
                )
            return with_dataset(report, golden, dataset=str(tareas))
        finally:
            await runtime.aclose()
            if baseline_chat is not None:
                await baseline_chat.aclose()
            if judge is not None:
                await judge.aclose()

    try:
        report = asyncio.run(_run())
    except Exception as exc:  # Frontera de la CLI
        console.print(f"[red]la evaluación falló:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    payload = report.to_dict()
    paths = publish(payload, salida)
    _print_comparison(report)
    console.print(f"\nJSON: [cyan]{paths[0]}[/cyan]")
    console.print(f"Markdown: [cyan]{paths[1]}[/cyan]")
    console.print(f"HTML: [cyan]{paths[2]}[/cyan]")


@app.command()
def informe(
    datos: Annotated[
        Path,
        typer.Option("--datos", "-d", help="Informe JSON generado por la evaluación."),
    ] = Path("reports/eval.json"),
    salida: Annotated[
        Path,
        typer.Option("--salida", "-o", help="Carpeta donde publicar Markdown y HTML."),
    ] = Path("reports"),
) -> None:
    """Regenera Markdown y HTML desde un informe JSON."""

    from agente_rag.report import load_payload

    try:
        payload = load_payload(datos)
    except ValueError as exc:
        console.print(f"[red]no se pudo leer el informe:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    paths = publish(payload, salida / "eval.json")
    console.print(f"Markdown: [cyan]{paths[1]}[/cyan]")
    console.print(f"HTML: [cyan]{paths[2]}[/cyan]")


@app.command()
def servir(
    host: Annotated[str, typer.Option(help="Interfaz de red.")] = "127.0.0.1",
    puerto: Annotated[int, typer.Option("--puerto", "-p", help="Puerto HTTP.")] = 8000,
) -> None:
    """Levanta la API con Uvicorn."""

    uvicorn.run("agente_rag.api:app", host=host, port=puerto)


if __name__ == "__main__":
    app()
