"""Ports (interfaces) between the application service and infrastructure adapters."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence

from .domain import MaterialRecord, SearchFilters


@dataclass(frozen=True, slots=True)
class VectorHit:
    """Internal hit returned by a vector store adapter."""

    material_code: str
    score: float
    similarity: float
    record: MaterialRecord


class VectorStore(Protocol):
    """Persistence port for material vectors and payloads."""

    def ensure_collection(self) -> None: ...

    def upsert_materials(
        self,
        records: Sequence[MaterialRecord],
        vectors: Sequence[Sequence[float]],
    ) -> int: ...

    def search(
        self,
        *,
        query_text: str,
        query_vector: Sequence[float],
        limit: int = 10,
        filters: SearchFilters | None = None,
    ) -> list[VectorHit]: ...

    def get_by_code(self, material_code: str) -> MaterialRecord | None: ...

    def delete_materials(self, material_codes: Sequence[str]) -> int: ...

    def count(self) -> int: ...