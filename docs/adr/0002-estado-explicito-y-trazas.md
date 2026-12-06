# ADR 0002 — Estado explícito y traza como dato del producto

## Contexto

Un agente puede fallar de formas que un chatbot no: elige una herramienta equivocada, repite
una búsqueda, agota el presupuesto o responde sin citar. Un log de texto no basta para
explicar qué pasó ni para evaluarlo.

## Decisión

Modelar el bucle como una máquina de estados (`inicio`, `pensando`, `ejecutando`,
`observando`, `respondiendo`, `terminado`, `abortado`) y emitir un evento inmutable en cada
transición. La traza viaja dentro del resultado, se serializa en el JSON y se muestra en la
demo y en el informe.

## Consecuencias

- La traza no es un extra: es lo que permite auditar la respuesta.
- Los tests pueden comprobar transiciones y guardrails sin leer logs.
- El resultado crece en tamaño, pero el coste es despreciable frente a los tokens.
- La secuencia, el estado y el tipo son datos, no texto formateado; se pueden filtrar.
