"""Informes: JSON como fuente de verdad, Markdown para leer y HTML para publicar.

El HTML es autocontenido (CSS y datos embebidos), así que funciona en GitHub Pages sin
assets externos ni un servidor. La traza completa de cada tarea viaja dentro del informe:
quien lea un resultado puede ver qué herramienta se llamó y cuánto tardó.
"""

from __future__ import annotations

import html
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

_COMPARISON_ORDER = [
    ("tasa_exito", "Éxito de tarea", "pct"),
    ("recall_herramientas", "Recall de herramientas", "pct"),
    ("precision_herramientas", "Precisión de herramientas", "pct"),
    ("tasa_citas_validas", "Citas válidas", "pct"),
    ("cobertura_citas", "Cobertura de citas", "pct"),
    ("tasa_alucinacion", "Alucinación (juez)", "pct"),
    ("latencia_p50_ms", "Latencia p50", "ms"),
    ("latencia_p95_ms", "Latencia p95", "ms"),
    ("tokens_totales", "Tokens totales", "int"),
    ("coste_usd", "Coste", "usd"),
]


def write_json(payload: Mapping[str, Any], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return path


def load_payload(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ValueError(f"no se encontró el informe: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"JSON inválido en {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError("el informe debe ser un objeto JSON")
    return payload


def _systems(payload: Mapping[str, Any]) -> Mapping[str, Any]:
    systems = payload.get("sistemas", {})
    return systems if isinstance(systems, Mapping) else {}


def _tasks(system: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    tasks = system.get("tareas", [])
    if not isinstance(tasks, list):
        return []
    return [task for task in tasks if isinstance(task, Mapping)]


def _metrics(system: Mapping[str, Any]) -> Mapping[str, Any]:
    metrics = system.get("metricas", {})
    return metrics if isinstance(metrics, Mapping) else {}


def _number(value: object) -> float:
    if isinstance(value, (int, float, str)) and not isinstance(value, bool):
        try:
            return float(value)
        except (TypeError, ValueError):
            return 0.0
    return 0.0


def _fmt_pct(value: object) -> str:
    return f"{_number(value) * 100:.1f} %".replace(".", ",")


def _fmt_ms(value: object) -> str:
    """Formatea una duración sin ambigüedad: en segundos a partir de 1 s."""

    milliseconds = _number(value)
    if milliseconds >= 1000:
        return f"{milliseconds / 1000:.1f} s".replace(".", ",")
    return f"{milliseconds:.0f} ms"


def _fmt_int(value: object) -> str:
    return f"{_number(value):,.0f}".replace(",", ".")


def _fmt_usd(value: object) -> str:
    amount = _number(value)
    return "local" if amount == 0 else f"${amount:.4f}".replace(".", ",")


def _fmt_metric(value: object, kind: str) -> str:
    if kind == "pct":
        return _fmt_pct(value)
    if kind == "ms":
        return _fmt_ms(value)
    if kind == "usd":
        return _fmt_usd(value)
    return _fmt_int(value)


def _fmt_signed_pct(value: object) -> str:
    amount = _number(value) * 100
    sign = "+" if amount >= 0 else ""
    return f"{sign}{amount:.1f} %".replace(".", ",")


def _status(value: object) -> str:
    return "sí" if bool(value) else "no"


def _comparison_rows(payload: Mapping[str, Any]) -> list[tuple[str, str, str, str, str, str]]:
    comparison = payload.get("comparacion", {})
    if not isinstance(comparison, Mapping):
        return []
    rows: list[tuple[str, str, str, str, str, str]] = []
    for key, label, kind in _COMPARISON_ORDER:
        raw = comparison.get(key)
        if not isinstance(raw, Mapping):
            continue
        agent = _fmt_metric(raw.get("agente"), kind)
        baseline = _fmt_metric(raw.get("linea_base"), kind)
        relative = _number(raw.get("mejora_relativa"))
        relative_text = "—" if _number(raw.get("linea_base")) == 0 else _fmt_signed_pct(relative)
        direction = "mejor" if relative > 0 else ("peor" if relative < 0 else "igual")
        mejor = str(raw.get("mejor", "mayor"))
        rows.append((label, agent, baseline, relative_text, direction, mejor))
    return rows


def _system_names(payload: Mapping[str, Any]) -> list[str]:
    names = list(_systems(payload))
    preferred = [name for name in ("agente", "linea_base") if name in names]
    return preferred + [name for name in names if name not in preferred]


def write_markdown(payload: Mapping[str, Any], path: Path) -> Path:
    config = payload.get("configuracion", {})
    config = config if isinstance(config, Mapping) else {}
    lines: list[str] = [
        "# Informe del agente RAG",
        "",
        f"- **Generado:** {payload.get('generado_en', '—')}",
        f"- **Golden set:** {payload.get('dataset', '—')}",
        f"- **Modelo:** {config.get('modelo', '—')} ({config.get('proveedor', '—')})",
        f"- **Embeddings:** {config.get('embeddings_modelo', '—')}",
        f"- **Top k:** {config.get('top_k', '—')}",
        f"- **Máximo de pasos:** {config.get('max_pasos', '—')}",
        "",
    ]

    rows = _comparison_rows(payload)
    if rows:
        lines.extend(
            [
                "## Agente frente a línea base",
                "",
                "| Métrica | Agente | Línea base | Mejora | Dirección |",
                "| --- | ---: | ---: | ---: | :---: |",
            ]
        )
        for label, agent, baseline, relative, direction, mejor in rows:
            lines.append(f"| {label} | {agent} | {baseline} | {relative} | {direction} ({mejor}) |")
        lines.append("")

    for name in _system_names(payload):
        system = _systems(payload)[name]
        if not isinstance(system, Mapping):
            continue
        metrics = _metrics(system)
        lines.extend(
            [
                f"## Sistema: {name}",
                "",
                f"- Éxito: **{_fmt_pct(metrics.get('tasa_exito'))}** "
                f"({_fmt_int(metrics.get('tokens_totales'))} tokens, "
                f"{_fmt_ms(metrics.get('latencia_p50_ms'))} p50)",
                f"- Herramientas: recall {_fmt_pct(metrics.get('recall_herramientas'))}, "
                f"precisión {_fmt_pct(metrics.get('precision_herramientas'))}",
                f"- Citas: validez {_fmt_pct(metrics.get('tasa_citas_validas'))}, "
                f"cobertura {_fmt_pct(metrics.get('cobertura_citas'))}",
                f"- Alucinación del juez: {_fmt_pct(metrics.get('tasa_alucinacion'))}",
                "",
                "| Tarea | Éxito | Herramientas | Pasos | Latencia | Tokens | Juez |",
                "| --- | :---: | --- | ---: | ---: | ---: | ---: |",
            ]
        )
        for task in _tasks(system):
            task_metrics = task.get("metricas", {})
            task_metrics = task_metrics if isinstance(task_metrics, Mapping) else {}
            judge = task.get("juez")
            judge_value = "—"
            if isinstance(judge, Mapping):
                judge_value = _fmt_pct(judge.get("tasa_alucinacion"))
            tools_text = (
                ", ".join(str(item) for item in task_metrics.get("herramientas_llamadas", []))
                or "—"
            )
            lines.append(
                f"| `{task.get('id', '—')}` | {_status(task.get('exito'))} | "
                f"{tools_text} | "
                f"{task_metrics.get('pasos', '—')} | "
                f"{_fmt_ms(task_metrics.get('latencia_ms'))} | "
                f"{_fmt_int(task_metrics.get('tokens_totales'))} | {judge_value} |"
            )
        lines.append("")

        lines.append("### Detalle por tarea")
        lines.append("")
        for task in _tasks(system):
            result = task.get("resultado", {})
            result = result if isinstance(result, Mapping) else {}
            lines.extend(
                [
                    f"#### `{task.get('id', '—')}`",
                    "",
                    f"**Pregunta:** {task.get('pregunta', '—')}",
                    "",
                    f"**Respuesta:** {result.get('respuesta', '—')}",
                    "",
                ]
            )
            if result.get("error"):
                lines.append(f"**Error:** {result.get('error')}")
                lines.append("")
            checks = task.get("criterios", [])
            if isinstance(checks, list):
                passed = [
                    str(check.get("nombre"))
                    for check in checks
                    if isinstance(check, Mapping) and check.get("ok")
                ]
                failed = [
                    str(check.get("nombre"))
                    for check in checks
                    if isinstance(check, Mapping)
                    and not _is_process_check(check)
                    and not check.get("ok")
                ]
                process = [
                    str(check.get("nombre"))
                    for check in checks
                    if isinstance(check, Mapping)
                    and _is_process_check(check)
                    and not check.get("ok")
                ]
                lines.append(f"**Criterios superados:** {', '.join(passed) or '-'}")
                if failed:
                    lines.append(f"**Criterios fallidos:** {', '.join(failed)}")
                if process:
                    lines.append(
                        f"**Proceso no cumplido:** {', '.join(process)} "
                        "(no afecta al éxito de la respuesta)"
                    )
                lines.append("")
            sources = result.get("fuentes", [])
            if isinstance(sources, list) and sources:
                lines.append("**Fuentes citadas:**")
                lines.append("")
                for source in sources:
                    if isinstance(source, Mapping):
                        page = (
                            f", página {source.get('pagina')}"
                            if source.get("pagina") is not None
                            else ""
                        )
                        lines.append(
                            f"- [{source.get('n', '—')}] {source.get('titulo', '—')} "
                            f"({source.get('fuente', '—')}{page})"
                        )
                lines.append("")

    lines.extend(
        [
            "---",
            "",
            "El JSON completo, con las trazas de cada tarea, es la fuente de verdad de "
            "este informe. Las tasas de citas excluyen las negativas explícitas y las "
            "tareas sin fuentes recuperadas.",
            "",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


_CSS = """
:root { color-scheme: light; --bg:#f7f8fb; --card:#ffffff; --ink:#172033;
  --muted:#64708a; --line:#e3e7f0; --accent:#2f5bea; --ok:#0f8a5f; --bad:#c0392b;
  --warn:#b7791f; }
* { box-sizing:border-box; }
body { margin:0; background:var(--bg); color:var(--ink);
  font:16px/1.55 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif; }
main { max-width:1180px; margin:0 auto; padding:40px 20px 72px; }
header { border-bottom:1px solid var(--line); padding-bottom:24px; margin-bottom:28px; }
h1 { margin:0 0 8px; font-size:clamp(28px,4vw,44px); letter-spacing:-.02em; }
h2 { margin:36px 0 12px; font-size:24px; }
h3 { margin:26px 0 8px; font-size:19px; }
p { margin:8px 0; }
.sub { color:var(--muted); margin:0; }
.meta { display:flex; flex-wrap:wrap; gap:8px; margin-top:16px; }
.chip { background:var(--card); border:1px solid var(--line); border-radius:999px;
  padding:5px 11px; font-size:13px; color:var(--muted); }
.cards { display:grid; grid-template-columns:repeat(auto-fit,minmax(165px,1fr)); gap:12px; }
.card { background:var(--card); border:1px solid var(--line); border-radius:14px;
  padding:16px; box-shadow:0 1px 2px rgb(23 32 51 / 4%); }
.card .label { color:var(--muted); font-size:12px; text-transform:uppercase;
  letter-spacing:.06em; }
.card .value { font-size:26px; font-weight:700; margin-top:6px; letter-spacing:-.02em; }
.card .hint { color:var(--muted); font-size:12px; margin-top:4px; }
table { width:100%; border-collapse:collapse; background:var(--card);
  border:1px solid var(--line); border-radius:12px; overflow:hidden; }
th,td { text-align:left; padding:10px 12px; border-bottom:1px solid var(--line);
  vertical-align:top; font-size:14px; }
th { background:#f0f3fa; color:var(--muted); font-weight:600; }
tr:last-child td { border-bottom:0; }
.num { text-align:right; font-variant-numeric:tabular-nums; }
.badge { display:inline-block; border-radius:999px; padding:2px 9px;
  font-size:12px; font-weight:600; }
.badge.ok { background:#e5f6ee; color:var(--ok); }
.badge.bad { background:#fdecea; color:var(--bad); }
.badge.warn { background:#fdf3e2; color:var(--warn); }
.answer { background:var(--card); border:1px solid var(--line); border-left:4px solid
  var(--accent); border-radius:10px; padding:14px 16px; margin:10px 0; white-space:pre-wrap; }
.sources { margin:8px 0 0; padding-left:20px; color:var(--muted); font-size:14px; }
.criteria { display:flex; flex-wrap:wrap; gap:6px; margin:10px 0; }
.criterion { font-size:12px; border-radius:999px; padding:3px 9px;
  border:1px solid var(--line); background:var(--card); }
.criterion.ok { border-color:#b9e6d2; color:var(--ok); }
.criterion.bad { border-color:#f3c4be; color:var(--bad); }
.criterion.proc { border-style:dashed; color:var(--muted); }
details { background:var(--card); border:1px solid var(--line); border-radius:12px;
  padding:12px 14px; margin:14px 0; }
summary { cursor:pointer; font-weight:600; }
.timeline { list-style:none; margin:14px 0 0; padding:0; border-left:2px solid var(--line); }
.event { position:relative; padding:8px 0 8px 18px; border-bottom:1px dashed var(--line); }
.event:last-child { border-bottom:0; }
.event::before { content:""; position:absolute; left:-6px; top:15px; width:10px;
  height:10px; border-radius:50%; background:var(--accent); }
.event.guardrail::before { background:var(--warn); }
.event.error::before { background:var(--bad); }
.event.respuesta::before { background:var(--ok); }
.event .head { display:flex; flex-wrap:wrap; gap:7px; align-items:baseline; }
.seq { color:var(--muted); font-variant-numeric:tabular-nums; font-size:12px; }
.state, .kind { font-size:12px; border-radius:999px; padding:1px 8px;
  background:#eef2ff; color:var(--accent); }
.kind { background:#f1f3f7; color:var(--muted); }
.detail { font-size:14px; }
.latency { color:var(--muted); font-size:12px; margin-left:auto; }
pre { margin:8px 0 0; padding:10px; background:#0f172a; color:#dbe4ff;
  border-radius:8px; overflow:auto; font-size:12px; }
.grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(280px,1fr)); gap:14px; }
.note { color:var(--muted); font-size:13px; }
footer { margin-top:40px; border-top:1px solid var(--line); padding-top:18px;
  color:var(--muted); font-size:13px; }
@media (max-width:640px) { th,td { padding:8px; font-size:13px; } }
"""


def _escape(value: object) -> str:
    return html.escape("" if value is None else str(value))


def _render_cards(payload: Mapping[str, Any]) -> str:
    agent = _systems(payload).get("agente")
    if not isinstance(agent, Mapping):
        return ""
    metrics = _metrics(agent)
    cards = [
        ("Éxito de tarea", _fmt_pct(metrics.get("tasa_exito")), "criterios deterministas"),
        (
            "Recall de herramientas",
            _fmt_pct(metrics.get("recall_herramientas")),
            "herramientas esperadas encontradas",
        ),
        (
            "Citas válidas",
            _fmt_pct(metrics.get("tasa_citas_validas")),
            "respuestas con fuentes citadas",
        ),
        (
            "Alucinación",
            _fmt_pct(metrics.get("tasa_alucinacion")),
            "afirmaciones sin respaldo (juez)",
        ),
        ("Latencia p50", _fmt_ms(metrics.get("latencia_p50_ms")), "extremo a extremo"),
        ("Tokens", _fmt_int(metrics.get("tokens_totales")), "prompt + completion"),
    ]
    return (
        '<div class="cards">'
        + "".join(
            f'<div class="card"><div class="label">{_escape(label)}</div>'
            f'<div class="value">{_escape(value)}</div>'
            f'<div class="hint">{_escape(hint)}</div></div>'
            for label, value, hint in cards
        )
        + "</div>"
    )


def _render_comparison(payload: Mapping[str, Any]) -> str:
    rows = _comparison_rows(payload)
    if not rows:
        return ""
    body = []
    for label, agent, baseline, relative, direction, mejor in rows:
        css = "ok" if direction == "mejor" else ("bad" if direction == "peor" else "warn")
        body.append(
            "<tr>"
            f"<td>{_escape(label)}</td>"
            f'<td class="num">{_escape(agent)}</td>'
            f'<td class="num">{_escape(baseline)}</td>'
            f'<td class="num"><span class="badge {css}">{_escape(relative)}</span></td>'
            f'<td>{_escape(direction)} <span class="note">({_escape(mejor)} es mejor)</span></td>'
            "</tr>"
        )
    return (
        "<h2>Agente frente a línea base</h2>"
        '<p class="note">La línea base es el RAG de una sola pasada del proyecto 1, con '
        "el mismo corpus, modelo y tareas. La mejora relativa ya tiene en cuenta si un "
        "valor más alto o más bajo es mejor.</p>"
        '<table><thead><tr><th>Métrica</th><th class="num">Agente</th>'
        '<th class="num">Línea base</th><th class="num">Mejora</th>'
        "<th>Dirección</th></tr></thead><tbody>" + "".join(body) + "</tbody></table>"
    )


def _render_task_table(system: Mapping[str, Any]) -> str:
    rows = []
    for task in _tasks(system):
        metrics = task.get("metricas", {})
        metrics = metrics if isinstance(metrics, Mapping) else {}
        judge = task.get("juez")
        judge_text = "—"
        if isinstance(judge, Mapping):
            judge_text = _fmt_pct(judge.get("tasa_alucinacion"))
        tools = ", ".join(str(item) for item in metrics.get("herramientas_llamadas", []))
        ok = bool(task.get("exito"))
        rows.append(
            "<tr>"
            f"<td><code>{_escape(task.get('id'))}</code></td>"
            f'<td><span class="badge {"ok" if ok else "bad"}">'
            f"{'sí' if ok else 'no'}</span></td>"
            f"<td>{_escape(tools or '—')}</td>"
            f'<td class="num">{_escape(metrics.get("pasos", "—"))}</td>'
            f'<td class="num">{_fmt_ms(metrics.get("latencia_ms"))}</td>'
            f'<td class="num">{_fmt_int(metrics.get("tokens_totales"))}</td>'
            f'<td class="num">{_escape(judge_text)}</td>'
            "</tr>"
        )
    return (
        "<table><thead><tr><th>Tarea</th><th>Éxito</th><th>Herramientas</th>"
        '<th class="num">Pasos</th><th class="num">Latencia</th>'
        '<th class="num">Tokens</th><th class="num">Juez</th></tr></thead><tbody>'
        + "".join(rows)
        + "</tbody></table>"
    )


def _is_process_check(check: Mapping[str, Any]) -> bool:
    """Compatible con JSON antiguos que aún no incluían el campo ``grupo``."""

    if check.get("grupo") == "proceso":
        return True
    name = str(check.get("nombre", ""))
    return name == "herramientas_requeridas" or name.startswith("max_pasos:")


def _render_criteria(task: Mapping[str, Any]) -> str:
    checks = task.get("criterios", [])
    if not isinstance(checks, list):
        return ""
    chips = []
    for check in checks:
        if not isinstance(check, Mapping):
            continue
        ok = bool(check.get("ok"))
        process = _is_process_check(check)
        detail = str(check.get("detalle") or "")
        title = f' title="{_escape(detail)}"' if detail else ""
        style = "proc" if process else ("ok" if ok else "bad")
        mark = "P" if process else ("✓" if ok else "✗")
        chips.append(
            f'<span class="criterion {style}"{title}>{mark} {_escape(check.get("nombre"))}</span>'
        )
    return '<div class="criteria">' + "".join(chips) + "</div>"


def _render_sources(result: Mapping[str, Any]) -> str:
    sources = result.get("fuentes", [])
    if not isinstance(sources, list) or not sources:
        return '<p class="note">Sin fuentes citadas.</p>'
    items = []
    for source in sources:
        if not isinstance(source, Mapping):
            continue
        page = f", página {source.get('pagina')}" if source.get("pagina") is not None else ""
        items.append(
            f"<li>[{_escape(source.get('n'))}] {_escape(source.get('titulo'))} "
            f'<span class="note">({_escape(source.get("fuente"))}{_escape(page)})</span></li>'
        )
    return '<ul class="sources">' + "".join(items) + "</ul>"


def _render_trace(result: Mapping[str, Any]) -> str:
    trace = result.get("traza", [])
    if not isinstance(trace, list) or not trace:
        return ""
    events = []
    for event in trace:
        if not isinstance(event, Mapping):
            continue
        kind = str(event.get("tipo", ""))
        latency = (
            f'<span class="latency">{_fmt_ms(event.get("latencia_ms"))}</span>'
            if event.get("latencia_ms") is not None
            else ""
        )
        data = event.get("datos", {})
        data_json = json.dumps(data, ensure_ascii=False, indent=2) if data else ""
        pre = f"<pre>{_escape(data_json)}</pre>" if data_json else ""
        events.append(
            f'<li class="event {_escape(kind)}">'
            f'<div class="head"><span class="seq">#{_escape(event.get("secuencia"))}</span>'
            f'<span class="state">{_escape(event.get("estado"))}</span>'
            f'<span class="kind">{_escape(kind)}</span>'
            f'<span class="detail">{_escape(event.get("detalle"))}</span>'
            f"{latency}</div>{pre}</li>"
        )
    return (
        f"<details><summary>Traza · {len(events)} eventos</summary>"
        '<ol class="timeline">' + "".join(events) + "</ol></details>"
    )


def _render_task_detail(task: Mapping[str, Any]) -> str:
    result = task.get("resultado", {})
    result = result if isinstance(result, Mapping) else {}
    notes = task.get("notas")
    notes_html = f'<p class="note">Nota: {_escape(notes)}</p>' if notes else ""
    error = result.get("error")
    error_html = f'<p><span class="badge bad">error</span> {_escape(error)}</p>' if error else ""
    return (
        f"<h3><code>{_escape(task.get('id'))}</code> · "
        f"{_escape(task.get('pregunta'))}</h3>"
        f"{notes_html}{error_html}"
        f"{_render_criteria(task)}"
        f'<div class="answer">{_escape(result.get("respuesta", "—"))}</div>'
        f"{_render_sources(result)}"
        f"{_render_trace(result)}"
    )


def _render_system(payload: Mapping[str, Any], name: str) -> str:
    system = _systems(payload).get(name)
    if not isinstance(system, Mapping):
        return ""
    metrics = _metrics(system)
    summary = (
        f'<p class="note">Éxito {_fmt_pct(metrics.get("tasa_exito"))} · '
        f"Latencia p50 {_fmt_ms(metrics.get('latencia_p50_ms'))} · "
        f"Latencia p95 {_fmt_ms(metrics.get('latencia_p95_ms'))} · "
        f"Tokens {_fmt_int(metrics.get('tokens_totales'))} · "
        f"Coste {_fmt_usd(metrics.get('coste_usd'))}</p>"
    )
    details = "".join(_render_task_detail(task) for task in _tasks(system))
    return (
        f"<h2>Sistema: {_escape(name)}</h2>{summary}{_render_task_table(system)}"
        f"<h3>Detalle y trazas</h3>{details}"
    )


def write_html(payload: Mapping[str, Any], output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    config = payload.get("configuracion", {})
    config = config if isinstance(config, Mapping) else {}
    systems = "".join(_render_system(payload, name) for name in _system_names(payload))
    document = f"""<!doctype html>
<html lang="es">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Agente RAG · Informe de evaluación</title>
<style>{_CSS}</style>
</head>
<body>
<main>
<header>
<h1>Agente RAG</h1>
<p class="sub">Herramientas, estado explícito, trazas y guardrails sobre el corpus del RAG.</p>
<div class="meta">
<span class="chip">Golden set: {_escape(payload.get("dataset", "—"))}</span>
<span class="chip">Modelo: {_escape(config.get("modelo", "—"))}</span>
<span class="chip">Embeddings: {_escape(config.get("embeddings_modelo", "—"))}</span>
<span class="chip">Top k: {_escape(config.get("top_k", "—"))}</span>
<span class="chip">Máx. pasos: {_escape(config.get("max_pasos", "—"))}</span>
<span class="chip">Generado: {_escape(payload.get("generado_en", "—"))}</span>
</div>
</header>
{_render_cards(payload)}
{_render_comparison(payload)}
{systems}
<footer>
<p>El JSON completo es la fuente de verdad. Las tasas de citas excluyen negativas
explícitas y tareas sin fuentes. El juez es un modelo local: puede tener sesgo al
evaluar respuestas de su misma familia.</p>
</footer>
</main>
</body>
</html>
"""
    path = output_dir / "index.html"
    path.write_text(document, encoding="utf-8")
    (output_dir / ".nojekyll").write_text("", encoding="utf-8")
    return path


def publish(payload: Mapping[str, Any], json_path: Path) -> list[Path]:
    """Escribe JSON, Markdown y HTML a partir del mismo payload."""

    write_json(payload, json_path)
    markdown = write_markdown(payload, json_path.with_suffix(".md"))
    html_path = write_html(payload, json_path.parent)
    return [json_path, markdown, html_path]


__all__ = [
    "load_payload",
    "publish",
    "write_html",
    "write_json",
    "write_markdown",
]
