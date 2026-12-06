.PHONY: instalar lint tipos test cobertura seco ingerir evaluar demo demo-grabada gif api docker

instalar:
	uv sync

lint:
	uv run ruff check .
	uv run ruff format --check .

tipos:
	uv run mypy

test:
	uv run pytest

cobertura:
	uv run pytest --cov=agente_rag --cov-report=term-missing

seco:
	uv run agente-rag evaluar --seco

ingerir:
	uv run agente-rag ingerir

evaluar:
	uv run agente-rag evaluar

demo:
	uv run streamlit run app_streamlit.py

demo-grabada:
	uv run streamlit run demo/app.py

gif:
	uv run python scripts/demo_gif.py --traza docs/traza-demo.json --salida docs/demo.gif

api:
	uv run agente-rag servir

docker:
	docker compose up --build
