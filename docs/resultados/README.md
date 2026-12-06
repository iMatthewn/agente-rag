# Resultados de la evaluación

El informe completo está en [`reports/index.html`](../../reports/index.html) y en la página
pública <https://imatthewn.github.io/agente-rag/>. El JSON
[`reports/eval.json`](../../reports/eval.json) es la fuente de verdad: incluye la traza de
cada tarea.

## Qué se mide

| Grupo | Métrica | Cómo se calcula |
| --- | --- | --- |
| Tarea | `tasa_exito` | Pasan todas las comprobaciones de la respuesta (`contiene`, `regex`, `numero`, `rechazo`, `exige_cita`). |
| Herramientas | `recall_herramientas` | Herramientas esperadas que se llamaron. |
| Herramientas | `precision_herramientas` | Herramientas llamadas que se esperaban. |
| Respuesta | `tasa_citas_validas` | Citas que apuntan a una fuente existente. |
| Respuesta | `cobertura_citas` | Frases con al menos una cita válida. |
| Fidelidad | `tasa_alucinacion` | Afirmaciones sin respaldo según el juez. |
| Coste | latencia, tokens, `coste_usd` | Medidos por ejecución; local = 0 USD. |

Las tasas de citas excluyen negativas explícitas y tareas sin fuentes recuperadas, porque
penalizar una negativa correcta por no citar sería un error de medición.

El éxito de tarea mide la respuesta, no el proceso. Si el agente acierta sin usar la
herramienta esperada, la tarea cuenta como éxito y el fallo aparece en
`recall_herramientas`. Así la línea base, que no tiene herramientas, no se penaliza dos
veces por el mismo motivo.

## Último barrido

5 de diciembre de 2026, `llama3.1:8b`, `nomic-embed-text`, `top_k=4`, 13 tareas:

- Agente: **100,0 %** de éxito, 100,0 % de recall, 96,2 % de precisión, p50 5,2 s.
- Línea base: **53,8 %** de éxito, 7,7 % de recall, 7,7 % de precisión, p50 5,7 s.
- Citas válidas: 100,0 % en ambos; cobertura 66,4 % frente a 87,0 %.
- Alucinación del juez: 15,8 % frente a 20,6 %, con 1 error de juez registrado.
- Coste: 31.427 tokens frente a 14.402; 0 USD en local.

Los números exactos y la traza de cada tarea están en `reports/eval.json`.

## Metodología

1. Se indexan los 5 documentos de `data/raw` con `nomic-embed-text`.
2. Se ejecutan las 13 tareas del golden set contra el agente y contra la línea base.
3. Cada tarea se evalúa con criterios deterministas. El juez solo añade la tasa de
   fidelidad y nunca decide el éxito.
4. Se agregan las métricas y se calcula la mejora relativa, teniendo en cuenta la dirección
   de cada métrica.
5. Se publican JSON, Markdown y HTML desde el mismo objeto.

## Cómo regenerarlo

```bash
uv run agente-rag ingerir
uv run agente-rag evaluar --salida reports/eval.json
uv run agente-rag informe --datos reports/eval.json --salida reports
```

## Lectura honesta

El agente no gana en todas las métricas. Cada paso extra es una llamada al modelo: la
latencia y los tokens suben. La conclusión útil está en la intersección entre éxito y coste:
qué tareas requieren herramientas y cuánto cuesta esa diferencia.
