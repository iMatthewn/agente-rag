from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from agente_rag.report import (
    load_payload,
    publish,
    write_html,
    write_json,
    write_markdown,
)


def _payload() -> dict[str, Any]:
    source = {
        "n": 1,
        "titulo": "Documento uno",
        "fuente": "uno.md",
        "pagina": 3,
        "fragmento": "RAG combina recuperación.",
        "distancia": 0.1234,
        "tipo": "fragmento",
    }
    trace = [
        {
            "secuencia": 1,
            "estado": "inicio",
            "tipo": "inicio",
            "paso": 0,
            "detalle": "petición recibida",
            "datos": {"caracteres": 10},
            "latencia_ms": None,
            "timestamp": "2026-01-01T00:00:00+00:00",
        },
        {
            "secuencia": 2,
            "estado": "observando",
            "tipo": "guardrail",
            "paso": 1,
            "detalle": "llamada repetida",
            "datos": {},
            "latencia_ms": 12.3,
            "timestamp": "2026-01-01T00:00:01+00:00",
        },
    ]
    task = {
        "id": "uno",
        "pregunta": "¿Qué es RAG?",
        "notas": "nota de la tarea",
        "exito": True,
        "criterios": [
            {"nombre": "contiene:rag", "ok": True, "detalle": ""},
            {"nombre": "exige_cita", "ok": False, "detalle": "faltó la cita"},
        ],
        "metricas": {
            "recall_herramientas": 1.0,
            "precision_herramientas": 1.0,
            "herramientas_llamadas": ["buscar_documentos"],
            "herramientas_inesperadas": [],
            "validez_citas": 1.0,
            "cobertura_citas": 1.0,
            "citas_invalidas": [],
            "pasos": 2,
            "llamadas_herramientas": 1,
            "latencia_ms": 1234.5,
            "tokens_prompt": 100,
            "tokens_completion": 20,
            "tokens_totales": 120,
            "coste_usd": 0.0,
        },
        "juez": {"tasa_alucinacion": 0.25, "tasa_soporte": 0.75},
        "error_juez": None,
        "resultado": {
            "pregunta": "¿Qué es RAG?",
            "respuesta": "RAG combina recuperación y generación [1].",
            "fuentes": [source],
            "fuentes_disponibles": [source],
            "traza": trace,
            "pasos": 2,
            "llamadas_herramientas": 1,
            "tokens_prompt": 100,
            "tokens_completion": 20,
            "tokens_totales": 120,
            "latencia_ms": 1234.5,
            "motivo_fin": "respuesta",
            "error": None,
        },
    }
    failed_task = {
        "id": "dos",
        "pregunta": "¿Otra?",
        "notas": None,
        "exito": False,
        "criterios": [],
        "metricas": {
            "recall_herramientas": 0.0,
            "precision_herramientas": 0.0,
            "herramientas_llamadas": [],
            "pasos": 1,
            "latencia_ms": 50.0,
            "tokens_totales": 5,
        },
        "juez": None,
        "error_juez": None,
        "resultado": {
            "pregunta": "¿Otra?",
            "respuesta": "",
            "fuentes": [],
            "fuentes_disponibles": [],
            "traza": [],
            "pasos": 1,
            "latencia_ms": 50.0,
            "motivo_fin": "error",
            "error": "fallo simulado",
        },
    }
    system = {"nombre": "agente", "metricas": {}, "tareas": [task, failed_task]}
    system["metricas"] = {
        "tasa_exito": 0.5,
        "recall_herramientas": 0.5,
        "precision_herramientas": 0.5,
        "tasa_citas_validas": 1.0,
        "cobertura_citas": 0.5,
        "tasa_alucinacion": 0.25,
        "latencia_p50_ms": 1234.5,
        "latencia_p95_ms": 2000.0,
        "tokens_totales": 125.0,
        "coste_usd": 0.0,
    }
    baseline = {
        "nombre": "linea_base",
        "metricas": {
            "tasa_exito": 0.0,
            "latencia_p50_ms": 800.0,
            "tokens_totales": 100.0,
            "coste_usd": 0.0123,
        },
        "tareas": [],
    }
    return {
        "generado_en": "2026-01-01T00:00:00+00:00",
        "dataset": "configs/tareas.yaml",
        "descripcion": "demo",
        "configuracion": {
            "modelo": "llama3.1:8b",
            "proveedor": "ollama",
            "embeddings_modelo": "nomic-embed-text",
            "top_k": 4,
            "max_pasos": 8,
        },
        "sistemas": {"agente": system, "linea_base": baseline},
        "comparacion": {
            "tasa_exito": {
                "agente": 0.5,
                "linea_base": 0.0,
                "delta": 0.5,
                "mejora_relativa": 0.0,
                "mejor": "mayor",
            },
            "latencia_p50_ms": {
                "agente": 1234.5,
                "linea_base": 800.0,
                "delta": 434.5,
                "mejora_relativa": -0.543,
                "mejor": "menor",
            },
            "tokens_totales": {
                "agente": 125.0,
                "linea_base": 100.0,
                "delta": 25.0,
                "mejora_relativa": -0.25,
                "mejor": "menor",
            },
            "coste_usd": {
                "agente": 0.0,
                "linea_base": 0.0123,
                "delta": -0.0123,
                "mejora_relativa": 1.0,
                "mejor": "menor",
            },
        },
    }


def test_round_trip_json(tmp_path: Path) -> None:
    path = write_json(_payload(), tmp_path / "sub" / "informe.json")
    loaded = load_payload(path)
    assert loaded["dataset"] == "configs/tareas.yaml"


def test_load_payload_inexistente(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no se encontró"):
        load_payload(tmp_path / "no.json")


def test_load_payload_json_invalido(tmp_path: Path) -> None:
    path = tmp_path / "malo.json"
    path.write_text("{no json", encoding="utf-8")
    with pytest.raises(ValueError, match="JSON inválido"):
        load_payload(path)


def test_load_payload_debe_ser_objeto(tmp_path: Path) -> None:
    path = tmp_path / "lista.json"
    path.write_text("[1, 2, 3]", encoding="utf-8")
    with pytest.raises(ValueError, match="objeto JSON"):
        load_payload(path)


def test_markdown_contiene_secciones(tmp_path: Path) -> None:
    path = write_markdown(_payload(), tmp_path / "informe.md")
    text = path.read_text(encoding="utf-8")
    assert "# Informe del agente RAG" in text
    assert "## Agente frente a línea base" in text
    assert "## Sistema: agente" in text
    assert "### Detalle por tarea" in text
    assert "#### `uno`" in text
    assert "Documento uno" in text
    assert "Criterios fallidos" in text
    assert "fallo simulado" in text
    assert "1,2 s" in text


def test_formato_duracion_sin_ambiguedad() -> None:
    from agente_rag.report import _fmt_ms, _fmt_pct, _fmt_signed_pct, _fmt_usd

    assert _fmt_ms(850) == "850 ms"
    assert _fmt_ms(7539.0) == "7,5 s"
    assert _fmt_ms(None) == "0 ms"
    assert _fmt_pct(1.0) == "100,0 %"
    assert _fmt_signed_pct(0.857) == "+85,7 %"
    assert _fmt_usd(0.0375) == "$0,0375"


def test_html_es_autocontenido(tmp_path: Path) -> None:
    path = write_html(_payload(), tmp_path)
    text = path.read_text(encoding="utf-8")
    assert "<!doctype html>" in text
    assert "Agente frente a línea base" in text
    assert "Traza · 2 eventos" in text
    assert "RAG combina recuperación y generación" in text
    assert "<style>" in text
    assert (tmp_path / ".nojekyll").exists()


def test_publish_escribe_tres_formatos(tmp_path: Path) -> None:
    paths = publish(_payload(), tmp_path / "informe.json")
    assert [path.name for path in paths] == ["informe.json", "informe.md", "index.html"]
    assert all(path.exists() for path in paths)


def test_payload_vacio_no_falla(tmp_path: Path) -> None:
    markdown = write_markdown({}, tmp_path / "vacio.md")
    html = write_html({}, tmp_path)
    assert "# Informe del agente RAG" in markdown.read_text(encoding="utf-8")
    assert "<!doctype html>" in html.read_text(encoding="utf-8")


def test_payload_con_tipos_inesperados_no_falla(tmp_path: Path) -> None:
    payload: dict[str, Any] = {
        "sistemas": "no es un mapa",
        "comparacion": [],
        "configuracion": "tampoco",
    }
    markdown = write_markdown(payload, tmp_path / "raro.md")
    html = write_html(payload, tmp_path)
    assert "# Informe del agente RAG" in markdown.read_text(encoding="utf-8")
    assert "<!doctype html>" in html.read_text(encoding="utf-8")

    nested: dict[str, Any] = {
        "sistemas": {
            "agente": {"tareas": "no", "metricas": None},
            "linea_base": {"tareas": [None, {"id": "x", "metricas": "no"}], "metricas": []},
        },
        "comparacion": {"tasa_exito": {"agente": "x", "linea_base": None}},
    }
    write_markdown(nested, tmp_path / "anidado.md")
    write_html(nested, tmp_path)
