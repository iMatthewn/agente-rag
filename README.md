# agente-rag

Agente documental con **herramientas**, **estado explícito**, **trazas** y **guardrails**
sobre el corpus del proyecto [asistente-rag](https://github.com/iMatthewn/asistente-rag).

[![CI](https://github.com/iMatthewn/agente-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/iMatthewn/agente-rag/actions/workflows/ci.yml)
[![Pages](https://github.com/iMatthewn/agente-rag/actions/workflows/pages.yml/badge.svg)](https://github.com/iMatthewn/agente-rag/actions/workflows/pages.yml)
[![Licencia: MIT](https://img.shields.io/badge/licencia-MIT-blue.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/python-3.12-3776ab.svg)](https://www.python.org/)

> **Informe público:** <https://imatthewn.github.io/agente-rag/>

## Qué demuestra

Un RAG de una sola pasada recupera una vez y genera. Un agente puede buscar varias veces,
leer un documento concreto, contar el corpus o calcular un resultado antes de responder. Este
proyecto implementa ese salto con *tool calling* nativo, sin parsear texto libre, y lo mide
contra la línea base RAG con las mismas tareas y el mismo modelo.

La pregunta del portafolio no es «¿puedo hacer un agente?», sino **«¿mejora algo medible y a
qué coste?»**. El informe responde con éxito de tarea, recall de herramientas, validez de
citas, latencia y tokens.

## El problema

Un chatbot documental falla en tareas que necesitan más de una acción:

- «¿Cuántos documentos hay y cuál es el más largo?» requiere enumerar y comparar.
- «900 caracteres con 150 de solape, ¿cuántos son nuevos?» requiere calcular.
- «Lee el documento 04 y dime las tres palancas de latencia» requiere lectura dirigida.
- «Si la evidencia no alcanza, no inventes» requiere una negativa explícita.

Un RAG de una pasada no tiene dónde hacer esas acciones. Un agente sí, pero necesita límites:
sin presupuesto, un modelo puede encadenar llamadas hasta agotar la factura.

## Arquitectura

```mermaid
flowchart LR
    U[Pregunta] --> A[Agent]
    A -->|mensajes + tools| LLM[Modelo]
    LLM -->|tool_calls| A
    A -->|valida y ejecuta| T[Herramientas]
    T -->|observación + citas| A
    A -->|cada transición| TR[(Traza)]
    A -->|respuesta| U
    T --> D[(Corpus)]
```

El bucle es una máquina de estados pequeña:

```text
inicio → pensando → (ejecutando → observando)* → respondiendo → terminado
                                   ↘ abortado (max_pasos / max_herramientas)
```

Detalle completo en [docs/arquitectura.md](docs/arquitectura.md).

### Herramientas

| Herramienta | Qué hace |
| --- | --- |
| `buscar_documentos` | Búsqueda semántica con citas `[n]` estables. |
| `listar_documentos` | Enumera el corpus con título y tamaño. |
| `leer_documento` | Lee un documento completo, confinado a `data/raw`. |
| `estadisticas_corpus` | Cuenta documentos, fragmentos y caracteres. |
| `calcular` | Aritmética exacta con AST y lista blanca; nunca `eval`. |

### Guardrails

- `max_steps=8` y `max_tool_calls=12`.
- Lista blanca de herramientas y validación Pydantic de argumentos.
- Timeout por herramienta y detección de llamadas repetidas.
- Cierre forzado sin herramientas al agotar el presupuesto.
- Documentos tratados como datos no confiables frente a inyección de prompt.
- Reparación de citas: si hubo fuentes y la respuesta no cita, se reescribe una vez.

## Evaluación

El golden set tiene **13 tareas** que separan lo que un RAG puede hacer de lo que necesita
herramientas: definición, componentes, métricas, dos cálculos, listado, conteos, documento
más largo, lectura dirigida, una tarea multi-herramienta, una negativa y un intento de
inyección.

Se ejecutan dos sistemas con el mismo corpus (`data/raw`), el mismo modelo
(`llama3.1:8b` vía Ollama) y los mismos embeddings (`nomic-embed-text`):

1. **Agente**: bucle con herramientas y guardrails.
2. **Línea base**: el RAG de una sola pasada del proyecto 1.

<!-- RESULTADOS:INICIO -->
### Resultados

Barrido del 5 de diciembre de 2026 con `llama3.1:8b`, `nomic-embed-text`, `top_k=4` y
13 tareas. El agente resuelve **13/13**; la línea base, **7/13**.

| Métrica | Agente | Línea base | Lectura |
| --- | ---: | ---: | --- |
| Éxito de tarea | **100,0 %** | 53,8 % | +46,2 puntos |
| Recall de herramientas | **100,0 %** | 7,7 % | El agente usa la herramienta esperada en todas las tareas. |
| Precisión de herramientas | **96,2 %** | 7,7 % | Una tarea encadena `estadisticas_corpus` y `listar_documentos`. |
| Citas válidas | **100,0 %** | 100,0 % | Ninguna cita apunta a una fuente inexistente. |
| Cobertura de citas | 66,4 % | **87,0 %** | El agente responde más corto y cita menos frases de relleno. |
| Alucinación (juez) | **15,8 %** | 20,6 % | Menos afirmaciones sin respaldo. |
| Latencia p50 | **5,2 s** | 5,7 s | La mediana no se degrada. |
| Latencia p95 | 24,1 s | **11,7 s** | Dos respuestas largas con reparación de citas. |
| Tokens totales | 31.427 | **14.402** | 2,2 veces más: cada paso es una llamada al modelo. |
| Coste | local | local | 0 USD con Ollama. |

**Dónde gana el agente.** Las seis tareas que la línea base falla son las que necesitan
más de una acción: listar el corpus, contar documentos y fragmentos, comparar tamaños,
resolver dos cálculos en una pregunta y leer el documento 05 para definir un agente. La
línea base acierta las que caben en una pasada: componentes del flujo RAG, métricas de
recuperación, los dos cálculos, la lectura dirigida, la negativa y la inyección.

**Dónde paga el precio.** El agente gasta 2,2 veces más tokens y su p95 duplica al de la
línea base. La latencia p50, en cambio, queda igual o algo mejor porque muchas tareas se
resuelven en un solo paso. La cobertura de citas baja: respuestas más concisas tienen
menos frases que citar, aunque la validez de las citas sigue en el 100 %.

**Lectura honesta.** El agente no es «mejor» en abstracto: es mejor cuando la tarea pide
acciones y peor cuando se mide densidad de citas o coste. El informe completo, con la
traza de cada tarea, está en [`reports/index.html`](reports/index.html) y en
[docs/resultados](docs/resultados/README.md).
<!-- RESULTADOS:FIN -->

### Reproducir la evaluación

```bash
ollama pull llama3.1:8b
ollama pull nomic-embed-text
uv sync
uv run agente-rag ingerir
uv run agente-rag evaluar --salida reports/eval.json
```

El comando escribe `reports/eval.json`, `reports/eval.md` y `reports/index.html`. El JSON es
la fuente de verdad e incluye la traza completa de cada tarea.

## Demo

![Traza real del agente](docs/demo.gif)

El GIF se genera desde una traza real (`docs/traza-demo.json`) con `make gif`; no es una
reconstrucción ni un mockup.

- **Informe estático:** <https://imatthewn.github.io/agente-rag/>

### Demo con trazas grabadas (sin Ollama)

[![Desplegar en Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://share.streamlit.io/deploy?repository=https://github.com/iMatthewn/agente-rag&branch=main&mainModule=demo/app.py)

```bash
uv run streamlit run demo/app.py
```

Reproduce las 13 ejecuciones reales del informe y se puede publicar en Streamlit Community
Cloud sin claves ni backend. Instrucciones en [demo/README.md](demo/README.md). No finge
tener un modelo detrás: enseña respuestas, herramientas, citas y latencia reales.

### Demo en vivo (Ollama local)

```bash
uv run streamlit run app_streamlit.py
```

Permite preguntas nuevas, pero necesita tu propio Ollama.

## Cómo ejecutar

### Requisitos

- Python 3.12 y [uv](https://docs.astral.sh/uv/)
- [Ollama](https://ollama.com/) con `llama3.1:8b` y `nomic-embed-text`

```bash
git clone https://github.com/iMatthewn/agente-rag.git
cd agente-rag
cp .env.example .env
uv sync

ollama pull llama3.1:8b
ollama pull nomic-embed-text

uv run agente-rag ingerir
uv run agente-rag salud
uv run agente-rag preguntar "¿Qué mide Recall@k y qué mide MRR?" --verbose
```

### API

```bash
uv run agente-rag servir
```

| Endpoint | Método | Qué devuelve |
| --- | --- | --- |
| `/salud` | GET | Proveedor, modelo, índice y herramientas. |
| `/documentos` | GET | Documentos y número de fragmentos. |
| `/herramientas` | GET | Definiciones y esquemas de las herramientas. |
| `/preguntar` | POST | Respuesta, fuentes, traza y métricas de la ejecución. |

```bash
curl -X POST http://localhost:8000/preguntar \
  -H "Content-Type: application/json" \
  -d '{"pregunta": "¿Qué es RAG?"}'
```

### Docker

```bash
docker compose up --build
```

El `compose.yaml` levanta Ollama, descarga `nomic-embed-text` y `llama3.1:8b`, indexa el
corpus y arranca la API. La primera vez tarda lo que tarden los modelos; después quedan en
volúmenes. El corpus se monta en solo lectura y el índice vectorial vive en un volumen.

### Comandos

| Comando | Para qué |
| --- | --- |
| `agente-rag ingerir` | Indexa `data/raw` en Chroma. |
| `agente-rag preguntar "..."` | Ejecuta el agente; `--traza` guarda el JSON. |
| `agente-rag herramientas` | Lista herramientas y esquemas. |
| `agente-rag salud` | Comprueba tool calling, embeddings e índice. |
| `agente-rag evaluar` | Golden set, línea base e informe. |
| `agente-rag informe` | Regenera Markdown/HTML desde un JSON. |
| `agente-rag servir` | Levanta la API con Uvicorn. |

## Estructura

```text
agente-rag/
├── src/agente_rag/
│   ├── agent.py          # bucle, estados, guardrails y reparación de citas
│   ├── tools.py          # cinco herramientas y esquemas
│   ├── provider.py       # tool calling compatible con OpenAI
│   ├── evaluation.py     # criterios, métricas y comparación
│   ├── report.py         # JSON, Markdown y HTML autocontenido
│   ├── api.py            # FastAPI
│   └── cli.py            # Typer
├── configs/tareas.yaml   # golden set de 13 tareas
├── data/raw/             # corpus del proyecto 1 + documento de agentes
├── docs/                 # arquitectura, ADRs y traza de la demo
├── demo/app.py           # demo pública con trazas grabadas, sin Ollama
├── reports/              # informe generado y página de Pages
├── scripts/demo_gif.py   # GIF de la demo a partir de una traza real
├── tests/                # 170+ tests offline
├── app_streamlit.py
├── Dockerfile
└── compose.yaml
```

## Decisiones

Las decisiones están documentadas en [docs/adr](docs/adr/):

1. [Tool calling nativo](docs/adr/0001-tool-calling-nativo.md) en lugar de ReAct en texto.
2. [Estado explícito y traza](docs/adr/0002-estado-explicito-y-trazas.md) como dato del producto.
3. [Herramientas de solo lectura](docs/adr/0003-herramientas-solo-lectura.md).
4. [Comparación con la línea base](docs/adr/0004-comparacion-con-linea-base.md).
5. [Informe estático](docs/adr/0005-informe-estatico.md) en GitHub Pages.
6. [Reparación de citas](docs/adr/0006-reparacion-de-citas.md) antes de cerrar.

## Calidad

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run pytest --cov=agente_rag --cov-report=term-missing
```

La CI ejecuta lint, formato, tipos, tests con cobertura mínima del 85 %, barrido en seco del
golden set y build + smoke test de la imagen Docker. Los tests son offline: usan dobles del
proveedor, del juez y del índice, así que no necesitan Ollama ni red.

## Limitaciones

- El corpus es pequeño (5 documentos, 19 fragmentos): sirve para comparar, no para medir
  conocimiento general.
- El agente es local por defecto. OpenRouter y OpenAI están soportados, pero la comparación
  publicada usa Ollama para que sea reproducible sin coste.
- El juez es un modelo local de la misma familia que el agente; puede tener sesgo. Sus
  errores se registran y no tumban la evaluación.
- No hay streaming en la API. La traza se devuelve al final.
- La demo en vivo necesita Ollama. La demo con trazas grabadas no necesita nada, pero no
  responde preguntas nuevas.
- El GIF de la demo dura ~45 s y sale de una traza real; el vídeo narrado de dos minutos
  queda pendiente.

## Roadmap

- Streaming de la respuesta y de la traza por SSE.
- Herramienta de comparación entre documentos.
- Evaluación con un segundo modelo y con un proveedor de pago.
- Backend público de solo lectura con cuota para preguntas nuevas en vivo.

## Licencia

MIT. Ver [LICENSE](LICENSE).
