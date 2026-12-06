# Arquitectura del agente

Este documento explica cómo se organiza el proyecto por dentro: el bucle, las herramientas,
los guardrails, la traza y la evaluación. El README cuenta el resultado; aquí está el porqué
de cada pieza y dónde vive en el código.

## Vista general

```mermaid
flowchart LR
    U[Pregunta] --> CLI[CLI / API / Streamlit]
    CLI --> A[Agent]
    A -->|mensajes + definiciones| LLM[Modelo con tool calling]
    LLM -->|tool_calls| A
    A -->|valida argumentos| T[Herramientas]
    T -->|observación + citas| A
    A -->|traza| TR[(TraceRecorder)]
    A -->|respuesta| U
    T --> S[(ChromaStore)]
    T --> C[(data/raw)]
    T --> CAL[Calculadora AST]
```

El agente no implementa un protocolo nuevo: usa *tool calling* nativo sobre una API
compatible con OpenAI. Ollama, OpenRouter y OpenAI comparten ese contrato, así que el mismo
bucle funciona con los tres.

## Componentes

| Módulo | Responsabilidad |
| --- | --- |
| `config.py` | Hereda la configuración del RAG y añade límites del bucle, juez y precios. |
| `domain.py` | Estados, eventos, citas, ejecuciones y resultado final inmutables. |
| `trace.py` | Asigna secuencia y timestamp a cada evento. |
| `provider.py` | Cliente de chat con herramientas y normalización de `tool_calls`. |
| `tools.py` | Cinco herramientas de solo lectura con esquema Pydantic. |
| `guardrails.py` | Presupuesto, validación, claves canónicas y repeticiones. |
| `agent.py` | Máquina de estados, bucle, cierre forzado y reparación de citas. |
| `sources.py` | Registro estable de fuentes citables entre llamadas. |
| `baseline.py` | RAG de una sola pasada, con la misma interfaz que el agente. |
| `evaluation.py` | Criterios, métricas, juez y comparación. |
| `report.py` | JSON, Markdown y HTML autocontenido. |
| `api.py` | FastAPI: salud, documentos, herramientas y pregunta. |
| `cli.py` | `ingerir`, `preguntar`, `herramientas`, `salud`, `evaluar`, `informe`, `servir`. |
| `health.py` | Comprobación real de tool calling con una herramienta de eco. |
| `runtime.py` | Construcción única de dependencias para CLI, API y demo. |

## El bucle

```mermaid
stateDiagram-v2
    [*] --> inicio
    inicio --> pensando: pregunta válida
    pensando --> ejecutando: tool_calls
    pensando --> respondiendo: respuesta final
    ejecutando --> observando: herramienta ejecutada
    observando --> pensando: siguiente paso
    pensando --> abortado: límite de pasos o herramientas
    abortado --> respondiendo: cierre sin herramientas
    respondiendo --> terminado
    inicio --> abortado: guardrail
```

Cada vuelta hace tres cosas:

1. Envía el historial y las definiciones de herramientas al modelo.
2. Si hay `tool_calls`, valida la lista blanca, los argumentos y el presupuesto; ejecuta y
   devuelve la observación con el mismo `tool_call_id`.
3. Si no hay llamadas, la respuesta es final. Antes de cerrar, si hubo fuentes y la
   respuesta no cita ninguna, se pide una reescritura con citas (un turno extra sin
   herramientas).

El bucle tiene dos finales no felices: `max_pasos` y `max_herramientas`. En ambos casos se
hace un último turno sin herramientas para no dejar al usuario sin respuesta. Si ese turno
tampoco produce texto, se usa la negativa explícita `NO_ANSWER`.

## Herramientas

| Herramienta | Entrada | Por qué existe |
| --- | --- | --- |
| `buscar_documentos` | `consulta`, `top_k` | Recuperación semántica con citas `[n]`. |
| `listar_documentos` | — | El corpus como dato, no como texto inventado. |
| `leer_documento` | `fuente`, `max_caracteres` | Lectura dirigida cuando la búsqueda no basta. |
| `estadisticas_corpus` | — | Conteos y documento más largo sin contar a mano. |
| `calcular` | `expresion` | Aritmética exacta con AST y lista blanca, sin `eval`. |

Todas son de solo lectura. `leer_documento` resuelve la ruta y rechaza cualquier intento de
salir del directorio de documentos. `calcular` solo admite números, operadores y funciones
matemáticas de una lista blanca, con límite de exponente y longitud.

## Guardrails

| Guardrail | Dónde | Efecto |
| --- | --- | --- |
| Pregunta no vacía y acotada | `guardrails.validate_question` | Evita prompts vacíos o gigantes. |
| Lista blanca de herramientas | `agent.run` | Una herramienta inventada devuelve error, no se ejecuta. |
| Esquema Pydantic | `tools.BaseTool.validate` | Argumentos tipados y con límites. |
| Presupuesto de llamadas | `guardrails.CallBudget` | Corta el coste y la latencia. |
| Timeout por herramienta | `asyncio.wait_for` | Una herramienta lenta no bloquea el bucle. |
| Llamadas repetidas | `guardrails.RepeatedCalls` | Reutiliza la observación anterior. |
| Cierre forzado | `Agent._finalize` | Siempre hay una respuesta o una negativa. |
| Reparación de citas | `Agent._repair_citations` | Si hubo fuentes y no se citaron, se reescribe. |
| Inyección de prompt | `SYSTEM_PROMPT` | Los documentos se tratan como datos no confiables. |

## Traza

Un evento tiene `secuencia`, `estado`, `tipo`, `paso`, `detalle`, `datos`, `latencia_ms` y
`timestamp`. Los tipos permiten filtrar sin leer el texto: `inicio`, `llm`, `herramienta`,
`observacion`, `guardrail`, `respuesta` y `error`. La traza se serializa dentro del resultado
y del informe; no es un log que se pierde.

## Evaluación

La comparación usa el mismo corpus, el mismo modelo y las mismas tareas para el agente y
para el RAG de una sola pasada. Las métricas se separan en tres grupos:

- **Tarea**: criterios deterministas sobre la respuesta (`contiene`, `regex`, `numero`,
  `rechazo`, `exige_cita`). `max_pasos` y las herramientas requeridas se registran como
  comprobaciones de proceso, pero no deciden el éxito: la línea base no tiene herramientas
  y sería una comparación tramposa.
- **Herramientas**: recall y precisión de las herramientas que se esperaba usar.
- **Respuesta**: validez y cobertura de citas, latencia, tokens, coste y, opcionalmente,
  fidelidad con un juez local.

El juez solo recibe pregunta, contexto y respuesta. No ve la traza ni las herramientas, para
no contaminar su veredicto. Sus errores se registran y no tumban la evaluación.

## Informe

`evaluation.ComparisonReport` es la fuente de verdad. `report.publish` escribe tres vistas
del mismo objeto:

- `eval.json`: todo, incluidas las trazas de cada tarea.
- `eval.md`: lectura rápida y diff legible en git.
- `index.html`: página autocontenida para GitHub Pages, sin assets externos ni servidor.

## Decisiones y límites

Las decisiones están en `docs/adr/`. Los límites conocidos: el agente es local por defecto,
el juez puede tener sesgo de familia, el corpus es pequeño y la demo no hace streaming. El
README y el informe dicen lo que falta en vez de esconderlo.
