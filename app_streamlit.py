"""Demo interactiva del agente.

Muestra lo que un chatbot normal oculta: la traza, las herramientas elegidas y el
coste en pasos. Se ejecuta con ``uv run streamlit run app_streamlit.py``.
"""

from __future__ import annotations

import asyncio

import streamlit as st

from agente_rag.config import load_settings
from agente_rag.domain import AgentResult
from agente_rag.runtime import build_runtime

st.set_page_config(
    page_title="Agente RAG",
    page_icon="🧭",
    layout="wide",
)

st.title("Agente RAG")
st.caption(
    "Herramientas, estado explícito y trazas sobre el corpus del proyecto 1. "
    "Pregunta algo que requiera buscar, leer o calcular."
)

settings = load_settings()

with st.sidebar:
    st.subheader("Configuración")
    st.write(f"**Modelo:** `{settings.llm_model}`")
    st.write(f"**Embeddings:** `{settings.embedding_model or 'heredado'}`")
    st.write(f"**Máx. pasos:** {settings.max_steps}")
    st.write(f"**Máx. herramientas:** {settings.max_tool_calls}")
    st.divider()
    st.subheader("Herramientas")
    for name, description in [
        ("buscar_documentos", "Recupera fragmentos con citas."),
        ("listar_documentos", "Muestra el corpus disponible."),
        ("leer_documento", "Lee un documento completo."),
        ("estadisticas_corpus", "Cuenta documentos y caracteres."),
        ("calcular", "Aritmética segura, sin eval."),
    ]:
        st.markdown(f"**`{name}`**  \n{description}")
    st.divider()
    st.caption("Todo es local por defecto. El informe de evaluación está en `reports/index.html`.")

examples = [
    "¿Qué es RAG y qué problema resuelve?",
    "¿Qué mide Recall@k y qué mide MRR?",
    "Si un fragmento mide 900 caracteres y el solapamiento es 150, "
    "¿cuántos caracteres nuevos aporta cada fragmento después del primero?",
    "¿Cuántos documentos y fragmentos hay en el corpus?",
    "¿Qué documento del corpus tiene más caracteres?",
]
example = st.selectbox("Ejemplos", ["—", *examples])
default_question = "" if example == "—" else example
question = st.text_area(
    "Pregunta",
    value=default_question,
    height=90,
    placeholder="Escribe una pregunta sobre los documentos…",
)

if st.button("Ejecutar agente", type="primary", disabled=not question.strip()):
    runtime = build_runtime(settings)

    async def _run() -> AgentResult:
        try:
            return await runtime.agent.run(question)
        finally:
            await runtime.aclose()

    with st.spinner("Pensando, buscando y comprobando…"):
        try:
            result = asyncio.run(_run())
        except Exception as exc:  # Frontera de la demo
            st.error(f"El agente falló: {exc}")
            st.stop()

    if result.error:
        st.warning(result.error)

    st.subheader("Respuesta")
    st.markdown(result.answer or "_Sin respuesta_")

    if result.citations:
        st.subheader("Fuentes citadas")
        for source in result.citations:
            page = f", página {source.page}" if source.page is not None else ""
            with st.expander(f"[{source.n}] {source.title} — {source.source}{page}"):
                st.write(source.excerpt)
                if source.distance is not None:
                    st.caption(f"distancia coseno: {source.distance:.4f}")
    elif result.all_sources:
        st.info(
            f"El modelo no citó ninguna de las {len(result.all_sources)} fuentes "
            "disponibles. Revisa la traza."
        )

    columns = st.columns(5)
    columns[0].metric("Pasos", result.steps)
    columns[1].metric("Herramientas", result.tool_calls)
    columns[2].metric("Latencia", f"{result.latency_ms / 1000:.2f} s")
    columns[3].metric("Tokens", result.total_tokens)
    columns[4].metric("Fin", result.stopped_reason)

    if result.tool_executions:
        st.subheader("Herramientas ejecutadas")
        st.dataframe(
            [
                {
                    "herramienta": execution.name,
                    "ok": execution.ok,
                    "latencia_ms": round(execution.latency_ms, 1),
                    "argumentos": execution.arguments,
                    "error": execution.error,
                }
                for execution in result.tool_executions
            ],
            use_container_width=True,
            hide_index=True,
        )

    st.subheader("Traza")
    st.caption("Cada evento es una transición de estado real, no una reconstrucción.")
    for event in result.trace:
        label = f"#{event.sequence} · {event.state.value} · {event.kind.value} · {event.detail}"
        with st.expander(label):
            if event.data:
                st.json(event.data)
            if event.latency_ms is not None:
                st.caption(f"Latencia: {event.latency_ms:.0f} ms")
            st.caption(event.timestamp)

st.divider()
st.caption(
    "El agente es de solo lectura: las herramientas no modifican archivos ni llaman a "
    "servicios externos. La calculadora usa un AST con lista blanca, nunca eval."
)
