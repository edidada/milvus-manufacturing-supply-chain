"""In-process reference implementation of the VectorStore port.

It mirrors the Milvus adapter semantics closely enough for application logic and
unit tests: scalar pre-filtering, dense cosine recall, lexical recall and RRF
fusion (k=60). It is used by the offline CLI mode and by CI, so no Milvus server
is ever required locally.
"""

from __future__ import annotations

from typing import Sequence

from .domain import MaterialRecord, SearchFilters
from .embeddings import cosine_similarity, extract_lexical_tokens
from .ports import VectorHit

RRF_K = 60


class InMemoryVectorStore:
    """Dictionary-backed VectorStore with Milvus-compatible RRF fusion."""

    def __init__(self) -> None:
        self._items: dict[str, tuple[MaterialRecord, tuple[float, ...]]] = {}
        self._ensured = False

    def ensure_collection(self) -> None:
        self._ensured = True

    def upsert_materials(
        self,
        records: Sequence[MaterialRecord],
        vectors: Sequence[Sequence[float]],
    ) -> int:
        if len(records) != len(vectors):
            raise ValueError("records and vectors must have the same length")
        for record, vector in zip(records, vectors, strict=True):
            self._items[record.material_code] = (
                record,
                tuple(float(component) for component in vector),
            )
        return len(records)

    def search(
        self,
        *,
        query_text: str,
        query_vector: Sequence[float],
        limit: int = 10,
        filters: SearchFilters | None = None,
    ) -> list[VectorHit]:
        if limit <= 0:
            raise ValueError("limit must be positive")
        if not query_text or not query_text.strip():
            raise ValueError("query_text must not be blank")

        candidates = [
            (code, record, vector)
            for code, (record, vector) in self._items.items()
            if _matches(record, filters)
        ]
        if not candidates:
            return []

        query_tokens = set(extract_lexical_tokens(query_text))

        dense_scores: dict[str, float] = {}
        for code, _record, vector in candidates:
            dense_scores[code] = cosine_similarity(query_vector, vector)
        dense_ranking = sorted(dense_scores, key=lambda code: (-dense_scores[code], code))

        lexical_overlap: dict[str, int] = {}
        for code, record, _vector in candidates:
            overlap = len(query_tokens.intersection(extract_lexical_tokens(record.description)))
            if overlap > 0:
                lexical_overlap[code] = overlap
        lexical_ranking = sorted(lexical_overlap, key=lambda code: (-lexical_overlap[code], code))

        fused: dict[str, float] = {}
        for rank, code in enumerate(dense_ranking, start=1):
            fused[code] = fused.get(code, 0.0) + 1.0 / (RRF_K + rank)
        for rank, code in enumerate(lexical_ranking, start=1):
            fused[code] = fused.get(code, 0.0) + 1.0 / (RRF_K + rank)

        records_by_code = {code: record for code, record, _vector in candidates}
        ordered_codes = sorted(fused, key=lambda code: (-fused[code], code))[:limit]
        return [
            VectorHit(
                material_code=code,
                score=fused[code],
                similarity=dense_scores[code],
                record=records_by_code[code],
            )
            for code in ordered_codes
        ]

    def get_by_code(self, material_code: str) -> MaterialRecord | None:
        item = self._items.get(material_code)
        return item[0] if item is not None else None

    def delete_materials(self, material_codes: Sequence[str]) -> int:
        removed = 0
        for code in material_codes:
            if code in self._items:
                del self._items[code]
                removed += 1
        return removed

    def count(self) -> int:
        return len(self._items)


def _matches(record: MaterialRecord, filters: SearchFilters | None) -> bool:
    if filters is None:
        return True
    if filters.category is not None and record.category != filters.category:
        return False
    if filters.compatible_model is not None and filters.compatible_model not in record.compatible_models:
        return False
    if filters.statuses is not None and record.lifecycle_status not in filters.statuses:
        return False
    if filters.exclude_material_code is not None and record.material_code == filters.exclude_material_code:
        return False
    return True