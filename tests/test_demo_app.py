from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "demo" / "app.py"


def test_la_demo_grabada_renderiza_las_trece_tareas() -> None:
    app = AppTest.from_file(str(APP))
    app.run(timeout=60)

    assert not app.exception
    assert app.title[0].value == "Agente RAG · demo con trazas reales"
    assert len(app.selectbox[0].options) == 13
    assert any(header.value == "Pregunta" for header in app.subheader)
    assert any(header.value == "Traza" for header in app.subheader)


def test_la_demo_grabada_cambia_de_tarea_sin_errores() -> None:
    app = AppTest.from_file(str(APP))
    app.run(timeout=60)

    last_task = app.selectbox[0].options[-1]
    app.selectbox[0].select(last_task).run(timeout=60)

    assert not app.exception
    assert app.selectbox[0].value == last_task
    assert any("línea base" in header.value.lower() for header in app.subheader)
