# ADR 0003 — Herramientas de solo lectura

## Contexto

Un agente con acceso a escritura, red o shell puede hacer daño real. La demo pública no
necesita modificar archivos, enviar correos ni ejecutar comandos para demostrar el bucle.

## Decisión

Las cinco herramientas son de solo lectura sobre el corpus local:

- `buscar_documentos` y `estadisticas_corpus` consultan el índice.
- `listar_documentos` y `leer_documento` leen `data/raw`.
- `calcular` evalúa aritmética con un AST y una lista blanca, sin `eval`.

`leer_documento` resuelve la ruta y rechaza cualquier intento de salir del directorio de
documentos. `calcular` limita el exponente, la longitud de la expresión y las funciones
permitidas.

## Consecuencias

- La superficie de ataque se reduce a la lectura del corpus y a un cálculo puro.
- La demo se puede publicar sin autenticación ni permisos especiales.
- Si en el futuro se añade una herramienta con efectos, deberá pasar por confirmación
  humana y por un ADR nuevo.
