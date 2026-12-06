"""Demo pública del agente con trazas grabadas.

No llama a ningún modelo: reproduce las ejecuciones reales guardadas en
``reports/eval.json``. Se puede desplegar en Streamlit Community Cloud sin
claves, sin GPU y sin coste. El modo en vivo, con Ollama, vive en
``app_streamlit.py``.

Ejecutar en local:

    uv run streamlit run demo/app.py
"""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "reports" / "eval.json"

st.set_page_config(page_title="Agente RAG · demo", page_icon="🧭", layout="wide")


@st.cache_data(show_spinner=False)
def load_report() -> dict[str, Any]:
    return json.loads(DATA.read_text(encoding="utf-8"))


def pct(value: object) -> str:
    try:
        return f"{float(value) * 100:.1f} %".replace(".", ",")
    except (TypeError, ValueError):
        return "—"


def seconds(value: object) -> str:
    try:
        milliseconds = float(value)
    except (TypeError, ValueError):
        return "—"
    if milliseconds >= 1000:
        return f"{milliseconds / 1000:.1f} s".replace(".", ",")
    return f"{milliseconds:.0f} ms"


def integer(value: object) -> str:
    try:
        return f"{int(value):,}".replace(",", ".")
    except (TypeError, ValueError):
        return "—"


def chips(criteria: list[dict[str, Any]]) -> None:
    parts: list[str] = []
    for criterion in criteria:
        name = html.escape(str(criterion.get("nombre", "")))
        detail = html.escape(str(criterion.get("detalle") or ""))
        if criterion.get("grupo") == "proceso":
            background, color, mark = "#e5e7eb", "#4b5563", "⚙"
        elif criterion.get("ok"):
            background, color, mark = "#dcfce7", "#166534", "✓"
        else:
            background, color, mark = "#fee2e2", "#991b1b", "✗"
        parts.append(
            f"<span title='{detail}' style='display:inline-block;margin:0 6px 6px 0;"
            f"padding:4px 9px;border-radius:999px;background:{background};color:{color};"
            f"font-size:0.82rem'>{mark} {name}</span>"
        )
    st.markdown("".join(parts), unsafe_allow_html=True)


def render_task(task: dict[str, Any]) -> None:
    result = task.get("resultado") or {}
    metrics = task.get("metricas") or {}
    success = bool(task.get("exito"))

    st.subheader("Pregunta")
    st.markdown(f"**{task.get('pregunta', '—')}**")

    label = "Tarea superada" if success else "Tarea no superada"
    color = "#166534" if success else "#991b1b"
    background = "#dcfce7" if success else "#fee2e2"
    st.markdown(
        f"<span style='display:inline-block;padding:5px 12px;border-radius:999px;"
        f"background:{background};color:{color};font-weight:600'>{label}</span>",
        unsafe_allow_html=True,
    )

    st.subheader("Respuesta")
    st.markdown(result.get("respuesta") or "_Sin respuesta_")

    columns = st.columns(4)
    columns[0].metric("Pasos", integer(result.get("pasos", metrics.get("pasos"))))
    columns[1].metric(
        "Herramientas", integer(result.get("llamadas_herramientas", metrics.get("herramientas")))
    )
    columns[2].metric("Latencia", seconds(result.get("latencia_ms", metrics.get("latencia_ms"))))
    columns[3].metric(
        "Tokens", integer(result.get("tokens_totales", metrics.get("tokens_totales")))
    )

    criteria = task.get("criterios") or []
    if criteria:
        st.subheader("Criterios")
        chips(criteria)

    sources = result.get("fuentes") or []
    if sources:
        st.subheader("Fuentes citadas")
        for source in sources:
            page = f", página {source['pagina']}" if source.get("pagina") else ""
            title = (
                f"[{source.get('n')}] {source.get('titulo', '')} — {source.get('fuente', '')}{page}"
            )
            with st.expander(title):
                st.write(source.get("fragmento", ""))
                if source.get("distancia") is not None:
                    st.caption(f"distancia: {float(source['distancia']):.4f}")

    events = result.get("traza") or []
    if events:
        st.subheader("Traza")
        st.caption("Cada fila es una transición real; no es una reconstrucción.")
        st.dataframe(
            [
                {
                    "#": event.get("secuencia"),
                    "estado": event.get("estado"),
                    "tipo": event.get("tipo"),
                    "detalle": event.get("detalle"),
                    "latencia": seconds(event.get("latencia_ms")),
                    "datos": json.dumps(event.get("datos") or {}, ensure_ascii=False),
                }
                for event in events
            ],
            width="stretch",
            hide_index=True,
        )

    with st.expander("Ver el resultado completo en JSON"):
        st.json(result)


def render_comparison(payload: dict[str, Any], task_id: str) -> None:
    systems = payload.get("sistemas") or {}
    agent_task = next(
        (task for task in systems.get("agente", {}).get("tareas", []) if task.get("id") == task_id),
        None,
    )
    baseline_task = next(
        (
            task
            for task in systems.get("linea_base", {}).get("tareas", [])
            if task.get("id") == task_id
        ),
        None,
    )
    if not agent_task or not baseline_task:
        return

    st.subheader("Misma tarea, línea base RAG")
    left, right = st.columns(2)
    with left:
        st.markdown("**Agente**")
        st.markdown(agent_task.get("resultado", {}).get("respuesta") or "_Sin respuesta_")
        st.caption(
            f"Éxito: {'sí' if agent_task.get('exito') else 'no'} · "
            f"{integer(agent_task.get('resultado', {}).get('pasos'))} pasos · "
            f"{seconds(agent_task.get('resultado', {}).get('latencia_ms'))}"
        )
    with right:
        st.markdown("**Línea base (una pasada)**")
        st.markdown(baseline_task.get("resultado", {}).get("respuesta") or "_Sin respuesta_")
        st.caption(
            f"Éxito: {'sí' if baseline_task.get('exito') else 'no'} · "
            f"{integer(baseline_task.get('resultado', {}).get('pasos'))} pasos · "
            f"{seconds(baseline_task.get('resultado', {}).get('latencia_ms'))}"
        )


def main() -> None:
    st.title("Agente RAG · demo con trazas reales")
    st.caption(
        "Estas respuestas se grabaron ejecutando el agente contra "
        "`llama3.1:8b` y `nomic-embed-text`. La demo no llama a un modelo: "
        "reproduce las trazas, así que es reproducible, gratuita y no necesita claves."
    )

    if not DATA.exists():
        st.error(f"No se encontró el informe en `{DATA}`. Genera uno con `agente-rag evaluar`.")
        st.stop()

    payload = load_report()
    systems = payload.get("sistemas") or {}
    tasks = systems.get("agente", {}).get("tareas", [])
    if not tasks:
        st.error("El informe no contiene tareas del agente.")
        st.stop()

    st.sidebar.header("Tarea")
    task_id = st.sidebar.selectbox(
        "Elige una ejecución",
        [task["id"] for task in tasks],
        format_func=lambda value: value,
    )
    st.sidebar.caption(
        f"Modelo: `{payload.get('configuracion', {}).get('modelo', '—')}` · "
        f"Embeddings: `{payload.get('configuracion', {}).get('embeddings_modelo', '—')}`"
    )
    st.sidebar.divider()
    st.sidebar.markdown(
        "**Modo en vivo**\n\n"
        "Para preguntas nuevas, ejecuta `uv run streamlit run app_streamlit.py` "
        "con Ollama en tu máquina."
    )

    task = next(task for task in tasks if task["id"] == task_id)
    render_task(task)
    st.divider()
    render_comparison(payload, task_id)

    comparison = payload.get("comparacion") or {}
    with st.expander("Comparación global agente vs línea base"):
        rows = []
        for key, label in (
            ("tasa_exito", "Éxito de tarea"),
            ("recall_herramientas", "Recall de herramientas"),
            ("precision_herramientas", "Precisión de herramientas"),
            ("tasa_citas_validas", "Citas válidas"),
            ("cobertura_citas", "Cobertura de citas"),
            ("tasa_alucinacion", "Alucinación (juez)"),
        ):
            item = comparison.get(key) or {}
            rows.append(
                {
                    "métrica": label,
                    "agente": pct(item.get("agente")),
                    "línea base": pct(item.get("linea_base")),
                }
            )
        st.dataframe(rows, width="stretch", hide_index=True)

    st.caption(
        "El agente es de solo lectura: las herramientas no escriben archivos ni llaman a "
        "servicios externos. El informe completo está en la página de GitHub Pages."
    )


main()
