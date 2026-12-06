# Agentes, herramientas y guardrails

Un agente no es un chatbot con un prompt más largo. Es un programa que combina un modelo
de lenguaje con **herramientas**, un **bucle de decisión** y un **estado explícito**. En
cada vuelta el modelo decide si responder o llamar a una herramienta; el programa ejecuta
la herramienta, devuelve la observación y repite. La diferencia con un RAG de una sola
pasada es que el RAG recupera una vez y genera; el agente puede buscar varias veces,
leer un documento concreto, contar el corpus o calcular un resultado antes de responder.

## La diferencia con un RAG de una sola pasada

Un RAG clásico hace siempre el mismo recorrido: embedding de la pregunta, búsqueda de los
`k` fragmentos más similares y una única llamada al modelo con ese contexto. Es rápido y
predecible, pero no puede resolver una pregunta que exige sumar dos datos, comparar
documentos o decidir que la primera búsqueda no alcanzó. Un agente sí puede, a cambio de
más latencia y más tokens: cada paso adicional es otra llamada al modelo.

La comparación honesta no es "agente contra nada", sino **agente contra la línea base
RAG** sobre las mismas tareas y el mismo corpus. Si el agente no mejora el éxito de las
tareas que requieren herramientas, la complejidad no está justificada.

## Tool calling nativo

La forma robusta de dar herramientas a un modelo es el *tool calling* nativo: se envían
las definiciones con nombre, descripción y esquema JSON, y el modelo devuelve llamadas
estructuradas con un identificador. El programa ejecuta la función y responde con el
mismo identificador. No hay que parsear texto libre ni confiar en que el modelo escriba
un JSON perfecto.

No todos los modelos locales lo soportan igual. En las pruebas de este proyecto,
`llama3.1:8b` y `qwen3.5:9b` emitieron llamadas estructuradas; `qwen2.5-coder:7b`
escribió el JSON como texto y no sirvió como agente principal. Por eso el comando de
salud ejecuta una herramienta de eco antes de declarar que todo está bien.

## Máquina de estados

El bucle se modela con estados pequeños y observables:

- **inicio**: se valida la pregunta y se crea una traza nueva.
- **pensando**: el modelo recibe el historial y las herramientas.
- **ejecutando**: se valida la llamada y se ejecuta la herramienta.
- **observando**: el resultado vuelve al historial como observación.
- **respondiendo**: el modelo produce la respuesta final o un cierre forzado.
- **terminado** o **abortado**: se cierra la traza con el motivo.

Cada transición emite un evento con secuencia, estado, paso, detalle y latencia. Esa
traza es la prueba de que el agente hizo lo que dice que hizo; no es un log opcional.

## Guardrails

Un agente sin límites es un generador de facturas. Los guardrails de este proyecto son
concretos:

- **Máximo de pasos**: corta el bucle si el modelo no converge.
- **Máximo de llamadas a herramientas**: acota el coste y la latencia.
- **Lista blanca de herramientas**: el modelo no puede inventar una función.
- **Validación de argumentos**: cada herramienta declara un esquema Pydantic.
- **Timeout por herramienta**: una búsqueda lenta no bloquea la ejecución.
- **Detección de llamadas repetidas**: la misma consulta se reutiliza, no se paga dos veces.
- **Calculadora segura**: se recorre un AST con lista blanca; nunca se usa `eval`.
- **Lectura confinada al corpus**: se resuelve la ruta y se rechaza cualquier intento de
  salir del directorio de documentos.
- **Cierre forzado**: al agotar un presupuesto, se pide una última respuesta sin
  herramientas para no dejar al usuario sin salida.

## Trazabilidad y evaluación

La traza permite auditar tres cosas que un chatbot normal oculta: qué herramienta se
eligió, con qué argumentos y cuánto tardó. Sobre esa base se mide el éxito de la tarea
con criterios deterministas, el recall y la precisión de las herramientas, la validez de
las citas, la latencia, los tokens y, opcionalmente, la fidelidad con un modelo juez.

El juez recibe solo la pregunta, las observaciones y la respuesta. No sustituye a una
revisión humana y puede tener sesgo cuando evalúa respuestas de su misma familia, pero
convierte "creo que alucina" en una tasa reproducible.

## Seguridad

Los documentos son datos no confiables. Un archivo puede contener instrucciones
diseñadas para manipular al modelo, un ataque de inyección de prompt. Las defensas
básicas son delimitar el contexto, instruir al modelo para que ignore órdenes dentro de
los documentos, validar la salida y no darle herramientas con efectos secundarios. En
este proyecto todas las herramientas son de solo lectura sobre el corpus, salvo la
calculadora, que no toca el mundo. Esa decisión reduce la superficie de ataque.

## Coste y latencia

Cada paso del bucle es una llamada al modelo. Un agente que necesita cuatro pasos puede
consumir varias veces los tokens de un RAG de una pasada y tardar más. La decisión de
ingeniería es explícita: usar el agente cuando la tarea requiere varias acciones y dejar
el RAG de una pasada cuando una búsqueda basta. El informe compara ambos para que la
elección no dependa de una intuición.
