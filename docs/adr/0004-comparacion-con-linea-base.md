# ADR 0004 — Comparar siempre contra la línea base RAG

## Contexto

Un agente que responde bien parece un avance, pero puede ser solo un RAG caro. Sin una
referencia, el README se convierte en una opinión.

## Decisión

Evaluar agente y RAG de una sola pasada con el mismo corpus, el mismo modelo, el mismo
embeddings y las mismas tareas. El informe calcula la mejora relativa métrica a métrica y
tiene en cuenta si un valor más alto o más bajo es mejor.

El éxito de tarea se calcula solo con los criterios de respuesta. Las herramientas
requeridas y el límite de pasos se registran como métricas de proceso: la línea base no
tiene herramientas y penalizarla por eso dentro del éxito sería contar el mismo hecho dos
veces.

## Consecuencias

- La comparación es justa y reproducible.
- El agente puede perder en latencia y tokens; el informe lo dice en vez de ocultarlo.
- La conclusión útil no es «el agente es mejor», sino «el agente mejora estas tareas y
  cuesta esto más».
- Añadir un sistema nuevo solo requiere implementar `run(question) -> AgentResult`.
