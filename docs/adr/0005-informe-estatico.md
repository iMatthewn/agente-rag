# ADR 0005 — Informe HTML estático en GitHub Pages

## Contexto

Una demo interactiva con Streamlit requiere un servidor y una clave de modelo. Para que
cualquiera pueda revisar los resultados sin instalar nada, hace falta una página pública.

## Decisión

Generar un `index.html` autocontenido desde el mismo JSON de evaluación. Sin CSS externo, sin
JavaScript, sin llamadas a un modelo. El workflow de Pages publica la carpeta `reports/`.

La demo interactiva vive aparte (`app_streamlit.py`) y se ejecuta en local.

## Consecuencias

- La página carga rápido y no se rompe si el proveedor cambia.
- Las trazas completas quedan embebidas en el HTML (`<details>` por tarea).
- Regenerar el informe es un comando: `agente-rag informe --datos reports/eval.json`.
- El HTML y el Markdown salen del mismo JSON; no hay dos verdades.
