# ADR 0001 — Tool calling nativo en lugar de ReAct en texto

## Contexto

El proyecto 1 expone una llamada de chat de un solo turno. Un agente necesita que el modelo
pida herramientas y reciba el resultado. Hay dos formas habituales: parsear un formato de
texto tipo ReAct (`Pensamiento: ... Acción: ...`) o usar el *tool calling* nativo del
proveedor.

## Decisión

Usar *tool calling* nativo sobre la API compatible con OpenAI. El modelo devuelve
`tool_calls` estructuradas con `id`, `name` y `arguments`; el bucle las valida y responde con
el mismo `tool_call_id`.

## Consecuencias

- No hay que parsear texto libre ni tolerar formatos rotos.
- Los argumentos se validan con Pydantic antes de ejecutar nada.
- El proyecto queda atado a modelos que soportan la función. En las pruebas locales,
  `llama3.1:8b` y `qwen3.5:9b` la soportan; `qwen2.5-coder:7b` escribe el JSON como texto y
  no sirve como agente principal.
- `agente-rag salud` comprueba el soporte real antes de declarar que todo está bien.
