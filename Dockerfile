FROM python:3.12-slim

# git es necesario para instalar los proyectos 1 y 2 como dependencias.
RUN apt-get update \
    && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /app

COPY pyproject.toml uv.lock ./
COPY src ./src
COPY configs ./configs
COPY data ./data
COPY app_streamlit.py README.md ./

RUN uv sync --frozen --no-dev

RUN useradd --create-home --uid 10001 app \
    && chown -R app:app /app

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OLLAMA_BASE_URL="http://host.docker.internal:11434/v1" \
    APP_ENV=production

USER app

EXPOSE 8000

ENTRYPOINT ["agente-rag"]
CMD ["servir", "--host", "0.0.0.0", "--puerto", "8000"]
