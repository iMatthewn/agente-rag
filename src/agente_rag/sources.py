"""Registro de fuentes citables.

Un agente puede buscar varias veces y leer documentos completos. Las citas deben
ser estables durante toda la ejecución: si el mismo fragmento aparece en dos
búsquedas, conserva el mismo número. Así una respuesta con ``[3]`` siempre apunta
al mismo texto, aunque haya habido diez llamadas.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass, field

from asistente_rag.rag.prompts import NO_ANSWER
from asistente_rag.rag.store import RetrievedChunk

from agente_rag.domain import Citation

_CITATION = re.compile(r"\[(\d+)\]")
_MAX_EXCERPT = 320
_REFUSAL_PREFIXES = (
    "no encuentro",
    "no tengo informacion",
    "no hay informacion",
    "no dispongo de informacion",
    "no puedo responder",
    "no puedo proporcionar",
    "no puedo facilitar",
    "no puedo ayudarte",
    "no puedo cumplir",
    "lo siento, pero no puedo",
    "lo siento, no puedo",
    "no se encuentra",
    "no aparece",
    "no esta en los documentos",
    "no lo se",
)


def fold(text: str) -> str:
    """Minúsculas y sin acentos, para comparar texto de forma estable."""

    lowered = text.lower().strip()
    decomposed = unicodedata.normalize("NFKD", lowered)
    return "".join(char for char in decomposed if not unicodedata.combining(char))


def is_refusal(text: str) -> bool:
    """Acepta la negativa canónica y sus variantes naturales.

    El modelo no siempre repite la frase exacta del prompt. Para evaluar y para
    no degradar una respuesta válida, basta con que empiece por una negativa
    reconocible.
    """

    folded = fold(text)
    if fold(NO_ANSWER).rstrip(" .") in folded:
        return True
    return any(folded.startswith(prefix) for prefix in _REFUSAL_PREFIXES)


def extract_citations(text: str) -> list[int]:
    """Números citados, en orden de aparición y sin duplicados."""

    seen: set[int] = set()
    ordered: list[int] = []
    for match in _CITATION.findall(text):
        value = int(match)
        if value not in seen:
            seen.add(value)
            ordered.append(value)
    return ordered


def _excerpt(text: str) -> str:
    clean = " ".join(text.split())
    return clean if len(clean) <= _MAX_EXCERPT else f"{clean[:_MAX_EXCERPT]}…"


@dataclass
class SourceRegistry:
    """Asigna números a fragmentos y documentos, sin repetirlos."""

    _by_key: dict[str, Citation] = field(default_factory=dict)
    _next: int = 1

    def add_chunk(self, item: RetrievedChunk) -> Citation:
        key = f"chunk:{item.chunk.id}"
        existing = self._by_key.get(key)
        if existing is not None:
            return existing
        citation = Citation(
            n=self._next,
            title=item.chunk.title,
            source=item.chunk.source,
            page=item.chunk.page,
            excerpt=_excerpt(item.chunk.text),
            distance=item.distance,
            kind="fragmento",
        )
        self._by_key[key] = citation
        self._next += 1
        return citation

    def add_document(self, *, title: str, source: str, text: str) -> Citation:
        key = f"doc:{source}"
        existing = self._by_key.get(key)
        if existing is not None:
            return existing
        citation = Citation(
            n=self._next,
            title=title,
            source=source,
            page=None,
            excerpt=_excerpt(text),
            kind="documento",
        )
        self._by_key[key] = citation
        self._next += 1
        return citation

    def all(self) -> list[Citation]:
        return sorted(self._by_key.values(), key=lambda citation: citation.n)

    def cited(self, text: str) -> list[Citation]:
        by_number = {citation.n: citation for citation in self._by_key.values()}
        return [by_number[n] for n in extract_citations(text) if n in by_number]

    def __len__(self) -> int:
        return len(self._by_key)


def citations_from_pairs(pairs: Sequence[tuple[int, Citation]]) -> list[Citation]:
    """Utilidad para tests y para adaptar resultados externos."""

    return [citation for _, citation in pairs]
