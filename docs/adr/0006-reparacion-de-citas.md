# ADR 0006 — Reparación de citas antes de cerrar

## Contexto

En las pruebas reales con `llama3.1:8b`, el modelo usó `buscar_documentos`, recibió
fragmentos numerados y aun así respondió sin ninguna cita. El prompt lo pedía, pero no lo
cumplía de forma consistente. Sin citas, la respuesta no es auditable y la métrica de citas
cae aunque el contenido sea correcto.

## Decisión

Antes de cerrar, si hubo fuentes en el registro y la respuesta no contiene ningún `[n]`, el
agente hace un turno extra sin herramientas para reescribir la misma respuesta con citas.
La instrucción incluye la lista de fuentes disponibles y prohíbe añadir datos nuevos.

No se aplica cuando la respuesta es la negativa explícita, cuando no hubo fuentes o cuando
la respuesta ya cita.

## Consecuencias

- Mejora la tasa de citas y la auditabilidad sin cambiar el contenido.
- Añade una llamada al modelo en los casos en que el modelo olvida citar.
- La traza muestra la reparación como un evento `llm` dentro de `respondiendo`.
- Si la reparación devuelve texto vacío, se conserva la respuesta original.
