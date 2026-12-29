"""Milvus adapter for the VectorStore port.

Collection design (industrial hybrid retrieval):

* ``description_dense``  FLOAT_VECTOR indexed by HNSW with COSINE metric for semantic recall.
* ``description_sparse`` SPARSE_FLOAT_VECTOR generated server-side by the built-in
  BM25 function over ``description`` (Chinese analyzer) for lexical/part-number recall.
* ``description_dense`` and ``description_sparse`` results are fused with ``RRFRanker(k=60)``.
* Scalar fields (``category``, ``lifecycle_status``, ``compatible_models``) are used for
  pre-filtering with ``==``, ``in``, ``!=`` and ``ARRAY_CONTAINS`` expressions.

The Milvus client is injected into the constructor so tests can exercise the adapter
with a fake client; :meth:`MilvusVectorStore.from_settings` is the only place that
opens a real network connection.
"""

from __future__ import annotations

import threading
from typing import Any, Sequence

from pymilvus import (
    AnnSearchRequest,
    DataType,
    Function,
    FunctionType,
    MilvusClient,
    RRFRanker,
)

from .config import Settings
from .domain import (
    CODE_PATTERN,
    LastAction,
    LifecycleStatus,
    MaterialRecord,
    SearchFilters,
)
from .embeddings import cosine_similarity
from .ports import VectorHit

DENSE_FIELD = "description_dense"
SPARSE_FIELD = "description_sparse"
RRF_K = 60
HNSW_EF_SEARCH = 128
MAX_STRING_LITERAL_LENGTH = 256

OUTPUT_FIELDS: tuple[str, ...] = (
    "material_code",
    "description",
    "category",
    "compatible_models",
    "supplier_code",
    "lifecycle_status",
    "last_action",
    "buyer_note",
)


class MilvusVectorStore:
    """VectorStore implementation backed by a Milvus collection."""

    def __init__(
        self,
        client: MilvusClient,
        *,
        collection_name: str,
        embedding_dim: int,
    ) -> None:
        if not collection_name or len(collection_name) > 255:
            raise ValueError("collection_name must be a non-empty string of at most 255 characters")
        if isinstance(embedding_dim, bool) or not isinstance(embedding_dim, int) or embedding_dim < 8:
            raise ValueError("embedding_dim must be an integer >= 8")
        self._client = client
        self._collection_name = collection_name
        self._embedding_dim = embedding_dim
        self._lock = threading.Lock()
        self._ensured = False

    @classmethod
    def from_settings(cls, settings: Settings) -> "MilvusVectorStore":
        """Create a store from settings; this is the only method that contacts Milvus."""

        client = MilvusClient(
            uri=settings.milvus_uri,
            token=settings.milvus_token,
            user=settings.milvus_user,
            password=settings.milvus_password,
            db_name=settings.milvus_db_name,
        )
        return cls(
            client,
            collection_name=settings.collection_name,
            embedding_dim=settings.embedding_dim,
        )

    @property
    def collection_name(self) -> str:
        return self._collection_name

    def ensure_collection(self) -> None:
        if self._ensured:
            return
        with self._lock:
            if self._ensured:
                return
            if not self._client.has_collection(self._collection_name):
                self._client.create_collection(
                    collection_name=self._collection_name,
                    schema=self._build_schema(),
                    index_params=self._build_index_params(),
                    consistency_level="Strong",
                )
            self._client.load_collection(self._collection_name)
            self._ensured = True

    def _build_schema(self) -> Any:
        schema = MilvusClient.create_schema(auto_id=False, enable_dynamic_field=False)
        schema.add_field(
            field_name="material_code",
            datatype=DataType.VARCHAR,
            is_primary=True,
            max_length=64,
        )
        schema.add_field(
            field_name="description",
            datatype=DataType.VARCHAR,
            max_length=1024,
            enable_analyzer=True,
            analyzer_params={"type": "chinese"},
        )
        schema.add_field(field_name="category", datatype=DataType.VARCHAR, max_length=64)
        schema.add_field(
            field_name="compatible_models",
            datatype=DataType.ARRAY,
            element_type=DataType.VARCHAR,
            max_capacity=32,
            max_length=64,
        )
        schema.add_field(field_name="supplier_code", datatype=DataType.VARCHAR, max_length=64)
        schema.add_field(field_name="lifecycle_status", datatype=DataType.VARCHAR, max_length=16)
        schema.add_field(field_name="last_action", datatype=DataType.VARCHAR, max_length=32)
        schema.add_field(field_name="buyer_note", datatype=DataType.VARCHAR, max_length=1024)
        schema.add_field(
            field_name=DENSE_FIELD,
            datatype=DataType.FLOAT_VECTOR,
            dim=self._embedding_dim,
        )
        schema.add_field(field_name=SPARSE_FIELD, datatype=DataType.SPARSE_FLOAT_VECTOR)
        schema.add_function(
            Function(
                name="description_bm25",
                function_type=FunctionType.BM25,
                input_field_names=["description"],
                output_field_names=[SPARSE_FIELD],
            )
        )
        return schema

    def _build_index_params(self) -> Any:
        index_params = MilvusClient.prepare_index_params()
        index_params.add_index(
            field_name=DENSE_FIELD,
            index_name="description_dense_hnsw",
            index_type="HNSW",
            metric_type="COSINE",
            params={"M": 16, "efConstruction": 200},
        )
        index_params.add_index(
            field_name=SPARSE_FIELD,
            index_name="description_sparse_bm25",
            index_type="SPARSE_INVERTED_INDEX",
            metric_type="BM25",
            params={"inverted_index_algo": "DAAT_MAXSCORE"},
        )
        index_params.add_index(
            field_name="category",
            index_name="category_inverted",
            index_type="INVERTED",
        )
        index_params.add_index(
            field_name="lifecycle_status",
            index_name="lifecycle_status_inverted",
            index_type="INVERTED",
        )
        return index_params

    def upsert_materials(
        self,
        records: Sequence[MaterialRecord],
        vectors: Sequence[Sequence[float]],
    ) -> int:
        if len(records) != len(vectors):
            raise ValueError("records and vectors must have the same length")
        if not records:
            return 0
        self.ensure_collection()
        rows: list[dict[str, Any]] = []
        for record, vector in zip(records, vectors, strict=True):
            if len(vector) != self._embedding_dim:
                raise ValueError(
                    f"vector dimension mismatch for {record.material_code}: "
                    f"expected {self._embedding_dim}, got {len(vector)}"
                )
            rows.append(
                {
                    "material_code": record.material_code,
                    "description": record.description,
                    "category": record.category,
                    "compatible_models": list(record.compatible_models),
                    "supplier_code": record.supplier_code,
                    "lifecycle_status": record.lifecycle_status.value,
                    "last_action": record.last_action.value,
                    "buyer_note": record.buyer_note,
                    DENSE_FIELD: [float(component) for component in vector],
                    # SPARSE_FIELD is generated server-side by the BM25 function.
                }
            )
        result = self._client.upsert(collection_name=self._collection_name, data=rows)
        if isinstance(result, dict):
            return int(result.get("upsert_count", len(rows)))
        return len(rows)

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
        if len(query_vector) != self._embedding_dim:
            raise ValueError(
                f"query vector dimension mismatch: expected {self._embedding_dim}, "
                f"got {len(query_vector)}"
            )
        self.ensure_collection()
        expression = build_filter_expression(filters)

        dense_request = AnnSearchRequest(
            data=[[float(component) for component in query_vector]],
            anns_field=DENSE_FIELD,
            param={"metric_type": "COSINE", "params": {"ef": HNSW_EF_SEARCH}},
            limit=limit,
            expr=expression or None,
        )
        sparse_request = AnnSearchRequest(
            data=[query_text],
            anns_field=SPARSE_FIELD,
            param={"metric_type": "BM25", "params": {}},
            limit=limit,
            expr=expression or None,
        )
        results = self._client.hybrid_search(
            collection_name=self._collection_name,
            reqs=[dense_request, sparse_request],
            ranker=RRFRanker(k=RRF_K),
            limit=limit,
            output_fields=list(OUTPUT_FIELDS),
        )
        rows = list(results[0]) if results else []
        if not rows:
            return []

        codes = [_extract_material_code(row) for row in rows]
        similarities = self._dense_similarities(query_vector, codes)
        return [
            _to_vector_hit(row, code, similarities.get(code, 0.0))
            for row, code in zip(rows, codes, strict=True)
        ]

    def _dense_similarities(
        self,
        query_vector: Sequence[float],
        material_codes: Sequence[str],
    ) -> dict[str, float]:
        rows = self._client.get(
            collection_name=self._collection_name,
            ids=list(material_codes),
            output_fields=[DENSE_FIELD],
        )
        stored_vectors = {
            str(row.get("material_code")): row.get(DENSE_FIELD)
            for row in (rows or [])
            if row.get(DENSE_FIELD) is not None
        }
        similarities: dict[str, float] = {}
        for code in material_codes:
            vector = stored_vectors.get(code)
            similarities[code] = (
                cosine_similarity(query_vector, vector) if vector is not None else 0.0
            )
        return similarities

    def get_by_code(self, material_code: str) -> MaterialRecord | None:
        if not CODE_PATTERN.fullmatch(material_code):
            raise ValueError(f"invalid material_code: {material_code!r}")
        self.ensure_collection()
        rows = self._client.query(
            collection_name=self._collection_name,
            ids=[material_code],
            output_fields=list(OUTPUT_FIELDS),
        )
        if not rows:
            return None
        row = rows[0]
        return _to_vector_hit({"entity": row, "distance": 0.0}, material_code, 0.0).record

    def delete_materials(self, material_codes: Sequence[str]) -> int:
        if not material_codes:
            return 0
        for code in material_codes:
            if not CODE_PATTERN.fullmatch(code):
                raise ValueError(f"invalid material_code: {code!r}")
        self.ensure_collection()
        result = self._client.delete(collection_name=self._collection_name, ids=list(material_codes))
        if isinstance(result, list):
            return len(result)
        if isinstance(result, dict):
            return int(result.get("delete_count", len(material_codes)))
        return len(material_codes)

    def count(self) -> int:
        self.ensure_collection()
        stats = self._client.get_collection_stats(self._collection_name)
        return int(stats.get("row_count", 0))


def _extract_material_code(row: dict[str, Any]) -> str:
    entity = row.get("entity") or {}
    return str(entity.get("material_code") or row.get("id"))


def _to_vector_hit(row: dict[str, Any], material_code: str, similarity: float) -> VectorHit:
    entity = row.get("entity") or row
    record = MaterialRecord(
        material_code=material_code,
        description=entity["description"],
        category=entity["category"],
        compatible_models=tuple(entity.get("compatible_models") or ()),
        supplier_code=entity["supplier_code"],
        lifecycle_status=LifecycleStatus(entity["lifecycle_status"]),
        last_action=LastAction(entity["last_action"]),
        buyer_note=entity.get("buyer_note") or "",
    )
    return VectorHit(
        material_code=material_code,
        score=float(row.get("distance", 0.0)),
        similarity=similarity,
        record=record,
    )


def build_filter_expression(filters: SearchFilters | None) -> str:
    """Translate SearchFilters into a Milvus boolean expression (empty string means no filter)."""

    if filters is None:
        return ""
    clauses: list[str] = []
    if filters.category is not None:
        clauses.append(f"category == {_string_literal(filters.category)}")
    if filters.compatible_model is not None:
        clauses.append(
            f"ARRAY_CONTAINS(compatible_models, {_code_literal(filters.compatible_model)})"
        )
    if filters.statuses:
        values = ", ".join(_code_literal(status.value) for status in filters.statuses)
        clauses.append(f"lifecycle_status in [{values}]")
    if filters.exclude_material_code is not None:
        clauses.append(f"material_code != {_code_literal(filters.exclude_material_code)}")
    return " and ".join(clauses)


def _code_literal(value: str) -> str:
    if not CODE_PATTERN.fullmatch(value):
        raise ValueError(f"invalid identifier for Milvus filter expression: {value!r}")
    return f'"{value}"'


def _string_literal(value: str) -> str:
    if not value or len(value) > MAX_STRING_LITERAL_LENGTH:
        raise ValueError("invalid string value for Milvus filter expression")
    if any(ord(ch) < 32 for ch in value):
        raise ValueError("string value for Milvus filter expression must not contain control characters")
    escaped = value.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'