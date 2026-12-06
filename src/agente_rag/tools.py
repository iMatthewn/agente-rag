"""Herramientas del agente.

Todas son de solo lectura sobre el corpus, salvo la calculadora, que no toca el mundo.
Esa decisión reduce la superficie de ataque: un documento con instrucciones maliciosas
no puede borrar archivos ni llamar a una API externa.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

from asistente_rag.providers.base import LLMProvider
from asistente_rag.rag.documents import Document, load_documents
from asistente_rag.rag.store import VectorStore
from pydantic import BaseModel, Field

from agente_rag.calculator import CalculatorError, format_number, safe_calculate
from agente_rag.domain import Citation
from agente_rag.provider import ToolDefinition
from agente_rag.sources import SourceRegistry

_TEXT_SUFFIXES = {".md", ".markdown", ".txt"}


class ToolError(RuntimeError):
    """Fallo controlado de una herramienta; se convierte en observación."""


@dataclass(frozen=True, slots=True)
class ToolResult:
    content: str
    citations: list[Citation] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


class BaseTool(ABC):
    """Contrato mínimo: nombre, descripción, esquema y ejecución."""

    name: str
    description: str
    args_model: type[BaseModel]

    def definition(self) -> ToolDefinition:
        schema = self.args_model.model_json_schema()
        schema.pop("title", None)
        return ToolDefinition(
            name=self.name,
            description=self.description,
            parameters=schema,
        )

    def validate(self, raw: Mapping[str, Any]) -> BaseModel:
        return self.args_model.model_validate(raw)

    @abstractmethod
    async def run(self, args: BaseModel, registry: SourceRegistry) -> ToolResult:
        """Ejecuta la herramienta con argumentos ya validados."""


class BuscarArgs(BaseModel):
    consulta: str = Field(
        min_length=2,
        max_length=500,
        description="Texto o pregunta que se buscará en el corpus.",
    )
    top_k: int = Field(
        default=4,
        ge=1,
        le=10,
        description="Número de fragmentos a recuperar. Usa 4 por defecto.",
    )


class ListarArgs(BaseModel):
    """Sin argumentos: lista todos los documentos del corpus."""


class LeerArgs(BaseModel):
    fuente: str = Field(
        min_length=1,
        max_length=300,
        description="Ruta relativa del documento, tal como aparece en listar_documentos.",
    )
    max_caracteres: int = Field(
        default=4000,
        ge=200,
        le=20_000,
        description=(
            "Máximo de caracteres a devolver. El corpus es pequeño: deja el valor por "
            "defecto (4000) o usa 8000 para leer el documento completo; no lo reduzcas "
            "salvo que el documento sea muy largo."
        ),
    )


class EstadisticasArgs(BaseModel):
    """Sin argumentos: devuelve conteos y tamaños del corpus."""


class CalcularArgs(BaseModel):
    expresion: str = Field(
        min_length=1,
        max_length=200,
        description="Expresión aritmética con números, paréntesis y + - * / // % **.",
    )


def _title_from_text(text: str, fallback: str) -> str:
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            candidate = stripped.lstrip("#").strip()
            if candidate:
                return candidate
    return fallback


def _load_text_documents(path: Path) -> list[Document]:
    """Carga el corpus sin romper la herramienta si aún está vacío."""

    if not path.exists():
        return []
    try:
        return load_documents(path)
    except (FileNotFoundError, ValueError):
        return []


class BuscarDocumentosTool(BaseTool):
    """Recupera fragmentos relevantes y les asigna una cita estable."""

    def __init__(
        self,
        store: VectorStore,
        embedder: LLMProvider,
        *,
        default_top_k: int = 4,
    ) -> None:
        self.name = "buscar_documentos"
        self.description = (
            "Busca fragmentos relevantes en el corpus documental. Devuelve cada "
            "fragmento con un número de cita entre corchetes, por ejemplo [2]."
        )
        self.args_model = BuscarArgs
        self._store = store
        self._embedder = embedder
        self._default_top_k = default_top_k

    async def run(self, args: BaseModel, registry: SourceRegistry) -> ToolResult:
        parsed = cast(BuscarArgs, args)
        vectors = await self._embedder.embed([parsed.consulta])
        if not vectors:
            raise ToolError("el proveedor de embeddings no devolvió ningún vector")

        top_k = parsed.top_k or self._default_top_k
        retrieved = self._store.query(vectors[0], top_k)
        if not retrieved:
            return ToolResult(
                content=(
                    f"No se encontraron fragmentos para «{parsed.consulta}». "
                    "Prueba con otras palabras o revisa si el corpus está indexado."
                )
            )

        blocks: list[str] = []
        citations: list[Citation] = []
        for item in retrieved:
            citation = registry.add_chunk(item)
            citations.append(citation)
            page = f", página {citation.page}" if citation.page is not None else ""
            blocks.append(
                f"[{citation.n}] {citation.title} ({citation.source}{page})\n{item.chunk.text}"
            )

        return ToolResult(
            content=(
                f"Resultados para «{parsed.consulta}» "
                f"({len(retrieved)} fragmentos):\n\n" + "\n\n".join(blocks)
            ),
            citations=citations,
            metadata={"top_k": top_k, "fragmentos": len(retrieved)},
        )


class ListarDocumentosTool(BaseTool):
    """Lista las fuentes disponibles sin recuperar contenido."""

    def __init__(self, data_dir: Path, store: VectorStore | None = None) -> None:
        self.name = "listar_documentos"
        self.description = (
            "Lista todos los documentos del corpus con su ruta, título y tamaño. "
            "Úsala cuando necesites saber qué fuentes existen. Al responder, nombra cada "
            "documento por el nombre de archivo que devuelve esta herramienta."
        )
        self.args_model = ListarArgs
        self._data_dir = data_dir
        self._store = store

    async def run(self, args: BaseModel, registry: SourceRegistry) -> ToolResult:
        del args, registry
        documents = _load_text_documents(self._data_dir)
        if not documents:
            return ToolResult(content="No hay documentos disponibles en el corpus.")

        lines = [
            f"- {document.source} — {document.title} ({len(document.text)} caracteres)"
            for document in documents
        ]
        fragments = (
            f" y {self._store.count()} fragmentos indexados" if self._store is not None else ""
        )
        header = f"El corpus tiene {len(documents)} documentos{fragments}."
        return ToolResult(
            content=f"{header}\nDocumentos disponibles:\n" + "\n".join(lines),
            metadata={"documentos": len(documents)},
        )


class LeerDocumentoTool(BaseTool):
    """Lee un documento completo, con protección contra rutas fuera del corpus."""

    def __init__(self, data_dir: Path) -> None:
        self.name = "leer_documento"
        self.description = (
            "Lee el texto completo de un documento del corpus. Acepta la ruta "
            "relativa que devuelve listar_documentos. Úsala para revisar un documento "
            "concreto cuando la búsqueda no alcance. Deja max_caracteres en su valor por "
            "defecto (4000) para leerlo entero."
        )
        self.args_model = LeerArgs
        self._data_dir = data_dir

    async def run(self, args: BaseModel, registry: SourceRegistry) -> ToolResult:
        parsed = cast(LeerArgs, args)
        root = self._data_dir.resolve()
        candidate = (root / parsed.fuente).resolve()

        if not candidate.is_relative_to(root):
            raise ToolError("la ruta solicitada queda fuera del corpus")
        if candidate.suffix.lower() not in _TEXT_SUFFIXES:
            raise ToolError("solo se pueden leer documentos de texto del corpus")
        if not candidate.is_file():
            raise ToolError(f"no existe el documento: {parsed.fuente}")

        text = candidate.read_text(encoding="utf-8", errors="replace")
        source = candidate.relative_to(root).as_posix()
        title = _title_from_text(text, candidate.stem)
        citation = registry.add_document(title=title, source=source, text=text)

        body = text[: parsed.max_caracteres]
        truncated = len(text) > len(body)
        suffix = "\n\n[documento truncado por tamaño]" if truncated else ""
        return ToolResult(
            content=(
                f"[{citation.n}] {title} ({source})\n"
                f"Documento completo, {len(text)} caracteres.\n\n{body}{suffix}"
            ),
            citations=[citation],
            metadata={"caracteres": len(text), "truncado": truncated},
        )


class EstadisticasCorpusTool(BaseTool):
    """Conteos y tamaños; evita leer todos los documentos uno por uno."""

    def __init__(self, data_dir: Path, store: VectorStore) -> None:
        self.name = "estadisticas_corpus"
        self.description = (
            "Devuelve cuántos documentos y fragmentos hay en el corpus, el total de "
            "caracteres y cuál es el documento más largo. Al responder, incluye todas "
            "las cifras y el nombre de archivo del documento más largo. No necesitas "
            "listar_documentos después: esta herramienta ya resume el corpus."
        )
        self.args_model = EstadisticasArgs
        self._data_dir = data_dir
        self._store = store

    async def run(self, args: BaseModel, registry: SourceRegistry) -> ToolResult:
        del args, registry
        documents = _load_text_documents(self._data_dir)
        if not documents:
            return ToolResult(content="El corpus está vacío.")

        total = sum(len(document.text) for document in documents)
        longest = max(documents, key=lambda document: len(document.text))
        content = (
            f"El corpus tiene {len(documents)} documentos y {self._store.count()} fragmentos "
            f"indexados. El documento más largo es {longest.source} "
            f"({len(longest.text)} caracteres). Caracteres totales: {total}."
        )
        return ToolResult(
            content=content,
            metadata={
                "documentos": len(documents),
                "caracteres": total,
                "mas_largo": longest.source,
            },
        )


class CalcularTool(BaseTool):
    """Aritmética segura, sin ``eval`` y sin acceso al entorno."""

    def __init__(self) -> None:
        self.name = "calcular"
        self.description = (
            "Calcula una expresión aritmética. Úsala para cualquier operación "
            "numérica: no hagas los cálculos mentalmente. La expresión debe reflejar "
            "exactamente las cantidades del enunciado; si un precio es por millón, "
            "incluye la división entre 1.000.000."
        )
        self.args_model = CalcularArgs

    async def run(self, args: BaseModel, registry: SourceRegistry) -> ToolResult:
        del registry
        parsed = cast(CalcularArgs, args)
        try:
            value = safe_calculate(parsed.expresion)
        except CalculatorError as exc:
            raise ToolError(str(exc)) from exc
        return ToolResult(
            content=f"{parsed.expresion} = {format_number(value)}",
            metadata={"resultado": value},
        )


def default_tools(
    *,
    data_dir: Path,
    store: VectorStore,
    embedder: LLMProvider,
    default_top_k: int = 4,
) -> list[BaseTool]:
    """Las cinco herramientas que ve el modelo."""

    return [
        BuscarDocumentosTool(store, embedder, default_top_k=default_top_k),
        ListarDocumentosTool(data_dir, store),
        LeerDocumentoTool(data_dir),
        EstadisticasCorpusTool(data_dir, store),
        CalcularTool(),
    ]


__all__ = [
    "BaseTool",
    "BuscarDocumentosTool",
    "CalcularTool",
    "EstadisticasCorpusTool",
    "LeerDocumentoTool",
    "ListarDocumentosTool",
    "ToolError",
    "ToolResult",
    "default_tools",
]
