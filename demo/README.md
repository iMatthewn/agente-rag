# Demo pública sin Ollama

`demo/app.py` reproduce las ejecuciones reales guardadas en `reports/eval.json`. No llama a
ningún modelo, no usa claves y no cuesta nada. Es la demo que se puede publicar.

## Ejecutar en local

```bash
uv run streamlit run demo/app.py
```

No hace falta tener Ollama ni el índice vectorial.

## Publicar en Streamlit Community Cloud

1. Entra en <https://share.streamlit.io> con la cuenta de GitHub.
2. **New app** → repositorio `iMatthewn/agente-rag` → rama `main`.
3. Main file path: `demo/app.py`.
4. **Deploy**. No hay que configurar secretos.

Streamlit instala `demo/requirements.txt` (solo `streamlit`). Si la plataforma ignorara ese
archivo, copia su contenido a un `requirements.txt` en la raíz del repositorio.

Cuando la app esté publicada, añade la URL al README principal y a este documento.

## Por qué no hay preguntas nuevas

Responder preguntas nuevas exige un modelo. El modo en vivo está en `app_streamlit.py` y
usa Ollama local; publicarlo requeriría un backend con GPU o una API de pago. La demo con
trazas grabadas enseña el producto real —herramientas, estados, citas y latencia— sin
fingir que hay un modelo detrás.
