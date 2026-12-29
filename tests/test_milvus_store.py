from __future__ import annotations

from typing import Any

import pytest
from pymilvus import AnnSearchRequest, DataType, FunctionType, RRFRanker

from milvus_mssc.domain import (
    LastAction,
    LifecycleStatus,
    MaterialRecord,
    SearchFilters,
)
from milvus_mssc.milvus_store import (
    DENSE_FIELD,
    OUTPUT_FIELDS,
    SPARSE_FIELD,
    MilvusVectorStore,
    _code_literal,
    _string_literal,
    build_filter_expression,
)

DIM = 8
COLLECTION = "materials_test"

ROW_ENTITY: dict[str, Any] = {
    "material_code": "MAT-BRG-6205",
    "description": "深沟球轴承 6205-2RS 内径25mm 外径52mm 双面橡胶密封",
    "category": "轴承",
    "compatible_models": ["LAPTOP-K14", "DESKTOP-M90"],
    "supplier_code": "SUP-1001",
    "lifecycle_status": "active",
    "last_action": "continue_supplier",
    "buyer_note": "沿用现供应商",
}


def _record(code: str = "MAT-BRG-6205") -> MaterialRecord:
    return MaterialRecord(
        material_code=code,
        description="深沟球轴承 6205-2RS 内径25mm 外径52mm 双面橡胶密封",
        category="轴承",
        compatible_models=("LAPTOP-K14", "DESKTOP-M90"),
        supplier_code="SUP-1001",
        lifecycle_status=LifecycleStatus.ACTIVE,
        last_action=LastAction.CONTINUE_SUPPLIER,
        buyer_note="沿用现供应商",
    )


class FakeMilvusClient:
    """Records MilvusClient calls without opening any network connection."""

    def __init__(self, has_collection: bool = False) -> None:
        self.exists = has_collection
        self.has_collection_calls: list[str] = []
        self.created: list[dict[str, Any]] = []
        self.loaded: list[str] = []
        self.upsert_calls: list[dict[str, Any]] = []
        self.hybrid_calls: list[dict[str, Any]] = []
        self.get_calls: list[dict[str, Any]] = []
        self.query_calls: list[dict[str, Any]] = []
        self.delete_calls: list[dict[str, Any]] = []
        self.hybrid_result: list[list[dict[str, Any]]] = [
            [{"id": "MAT-BRG-6205", "distance": 0.032, "entity": dict(ROW_ENTITY)}]
        ]
        self.get_result = [
            {"material_code": "MAT-BRG-6205", DENSE_FIELD: [1.0] + [0.0] * (DIM - 1)}
        ]
        self.query_result = [dict(ROW_ENTITY)]
        self.delete_result: Any = {"delete_count": 2}
        self.stats = {"row_count": 26}

    def has_collection(self, collection_name: str, **kwargs: Any) -> bool:
        self.has_collection_calls.append(collection_name)
        return self.exists

    def create_collection(
        self,
        collection_name: str,
        schema: Any = None,
        index_params: Any = None,
        **kwargs: Any,
    ) -> None:
        self.created.append(
            {
                "collection_name": collection_name,
                "schema": schema,
                "index_params": index_params,
                "kwargs": kwargs,
            }
        )
        self.exists = True

    def load_collection(self, collection_name: str, **kwargs: Any) -> None:
        self.loaded.append(collection_name)

    def upsert(self, collection_name: str, data: list[dict[str, Any]], **kwargs: Any) -> dict[str, Any]:
        self.upsert_calls.append({"collection_name": collection_name, "data": data})
        return {"upsert_count": len(data), "ids": [row["material_code"] for row in data]}

    def hybrid_search(self, **kwargs: Any) -> list[list[dict[str, Any]]]:
        self.hybrid_calls.append(kwargs)
        return self.hybrid_result

    def get(self, **kwargs: Any) -> list[dict[str, Any]]:
        self.get_calls.append(kwargs)
        return self.get_result

    def query(self, **kwargs: Any) -> list[dict[str, Any]]:
        self.query_calls.append(kwargs)
        return self.query_result

    def delete(self, **kwargs: Any) -> Any:
        self.delete_calls.append(kwargs)
        return self.delete_result

    def get_collection_stats(self, collection_name: str, **kwargs: Any) -> dict[str, Any]:
        return self.stats


@pytest.fixture()
def fake_client() -> FakeMilvusClient:
    return FakeMilvusClient()


@pytest.fixture()
def store(fake_client: FakeMilvusClient) -> MilvusVectorStore:
    return MilvusVectorStore(fake_client, collection_name=COLLECTION, embedding_dim=DIM)


def test_constructor_does_not_contact_milvus(fake_client: FakeMilvusClient) -> None:
    MilvusVectorStore(fake_client, collection_name=COLLECTION, embedding_dim=DIM)
    assert fake_client.has_collection_calls == []
    assert fake_client.loaded == []

    with pytest.raises(ValueError):
        MilvusVectorStore(fake_client, collection_name="", embedding_dim=DIM)
    with pytest.raises(ValueError):
        MilvusVectorStore(fake_client, collection_name=COLLECTION, embedding_dim=4)
    with pytest.raises(ValueError):
        MilvusVectorStore(fake_client, collection_name=COLLECTION, embedding_dim=True)  # type: ignore[arg-type]


def test_ensure_collection_creates_schema_functions_and_indexes(
    store: MilvusVectorStore,
    fake_client: FakeMilvusClient,
) -> None:
    store.ensure_collection()
    store.ensure_collection()  # idempotent within one process

    assert len(fake_client.created) == 1
    created = fake_client.created[0]
    assert created["collection_name"] == COLLECTION
    assert created["kwargs"] == {"consistency_level": "Strong"}
    assert fake_client.loaded == [COLLECTION]

    schema = created["schema"]
    fields = {field.name: field for field in schema.fields}
    assert list(fields) == [
        "material_code",
        "description",
        "category",
        "compatible_models",
        "supplier_code",
        "lifecycle_status",
        "last_action",
        "buyer_note",
        DENSE_FIELD,
        SPARSE_FIELD,
    ]
    assert fields["material_code"].dtype == DataType.VARCHAR
    assert fields["material_code"].is_primary is True
    assert fields[DENSE_FIELD].dtype == DataType.FLOAT_VECTOR
    assert fields[DENSE_FIELD].to_dict()["params"]["dim"] == DIM
    assert fields[SPARSE_FIELD].dtype == DataType.SPARSE_FLOAT_VECTOR
    assert fields["compatible_models"].dtype == DataType.ARRAY

    description_params = fields["description"].to_dict()["params"]
    assert description_params["enable_analyzer"] is True
    assert "analyzer_params" in description_params

    assert len(schema.functions) == 1
    bm25 = schema.functions[0]
    assert bm25.name == "description_bm25"
    assert bm25.type == FunctionType.BM25
    assert bm25.input_field_names == ["description"]
    assert bm25.output_field_names == [SPARSE_FIELD]

    indexes = {param.field_name: param.to_dict() for param in created["index_params"]}
    assert indexes[DENSE_FIELD]["index_type"] == "HNSW"
    assert indexes[DENSE_FIELD]["metric_type"] == "COSINE"
    assert indexes[DENSE_FIELD]["M"] == 16
    assert indexes[DENSE_FIELD]["efConstruction"] == 200
    assert indexes[SPARSE_FIELD]["index_type"] == "SPARSE_INVERTED_INDEX"
    assert indexes[SPARSE_FIELD]["metric_type"] == "BM25"
    assert indexes["category"]["index_type"] == "INVERTED"
    assert indexes["lifecycle_status"]["index_type"] == "INVERTED"


def test_ensure_collection_reuses_existing_collection(fake_client: FakeMilvusClient) -> None:
    fake_client.exists = True
    store = MilvusVectorStore(fake_client, collection_name=COLLECTION, embedding_dim=DIM)
    store.ensure_collection()
    assert fake_client.created == []
    assert fake_client.loaded == [COLLECTION]


def test_upsert_materials_builds_milvus_rows(
    store: MilvusVectorStore,
    fake_client: FakeMilvusClient,
) -> None:
    record = _record()
    vector = [1.0 / (DIM**0.5)] * DIM
    assert store.upsert_materials([record], [vector]) == 1
    assert store.upsert_materials([], []) == 0

    assert len(fake_client.upsert_calls) == 1
    call = fake_client.upsert_calls[0]
    assert call["collection_name"] == COLLECTION
    row = call["data"][0]
    assert row["material_code"] == "MAT-BRG-6205"
    assert row["description"] == ROW_ENTITY["description"]
    assert row["category"] == "轴承"
    assert row["compatible_models"] == ["LAPTOP-K14", "DESKTOP-M90"]
    assert isinstance(row["compatible_models"], list)
    assert row["supplier_code"] == "SUP-1001"
    assert row["lifecycle_status"] == "active"
    assert row["last_action"] == "continue_supplier"
    assert row["buyer_note"] == "沿用现供应商"
    assert row[DENSE_FIELD] == [pytest.approx(value) for value in vector]
    assert SPARSE_FIELD not in row  # generated server-side by the BM25 function

    with pytest.raises(ValueError):
        store.upsert_materials([record], [vector[:-1]])
    with pytest.raises(ValueError):
        store.upsert_materials([record], [])


def test_search_builds_hybrid_requests_and_parses_hits(
    store: MilvusVectorStore,
    fake_client: FakeMilvusClient,
) -> None:
    query_vector = [1.0] + [0.0] * (DIM - 1)
    hits = store.search(
        query_text="深沟球轴承 6205 密封",
        query_vector=query_vector,
        limit=4,
        filters=SearchFilters(
            category="轴承",
            compatible_model="LAPTOP-K14",
            statuses=(LifecycleStatus.ACTIVE, LifecycleStatus.EOL),
            exclude_material_code="MAT-OLD-0001",
        ),
    )

    assert len(hits) == 1
    hit = hits[0]
    assert hit.material_code == "MAT-BRG-6205"
    assert hit.score == pytest.approx(0.032)
    assert hit.similarity == pytest.approx(1.0)
    assert hit.record.description == ROW_ENTITY["description"]
    assert hit.record.compatible_models == ("LAPTOP-K14", "DESKTOP-M90")
    assert hit.record.lifecycle_status is LifecycleStatus.ACTIVE
    assert hit.record.last_action is LastAction.CONTINUE_SUPPLIER

    assert len(fake_client.hybrid_calls) == 1
    call = fake_client.hybrid_calls[0]
    assert call["collection_name"] == COLLECTION
    assert call["limit"] == 4
    assert call["output_fields"] == list(OUTPUT_FIELDS)
    assert isinstance(call["ranker"], RRFRanker)
    assert call["ranker"].dict()["params"]["k"] == 60

    dense_req, sparse_req = call["reqs"]
    assert isinstance(dense_req, AnnSearchRequest)
    assert isinstance(sparse_req, AnnSearchRequest)
    assert dense_req.anns_field == DENSE_FIELD
    assert dense_req.data == [query_vector]
    assert dense_req.param == {"metric_type": "COSINE", "params": {"ef": 128}}
    assert dense_req.limit == 4
    assert sparse_req.anns_field == SPARSE_FIELD
    assert sparse_req.data == ["深沟球轴承 6205 密封"]
    assert sparse_req.param == {"metric_type": "BM25", "params": {}}
    assert sparse_req.limit == 4

    expected_expr = (
        'category == "轴承" and ARRAY_CONTAINS(compatible_models, "LAPTOP-K14") '
        'and lifecycle_status in ["active", "eol"] and material_code != "MAT-OLD-0001"'
    )
    assert dense_req.expr == expected_expr
    assert sparse_req.expr == expected_expr

    assert fake_client.get_calls == [
        {
            "collection_name": COLLECTION,
            "ids": ["MAT-BRG-6205"],
            "output_fields": [DENSE_FIELD],
        }
    ]


def test_search_without_filters_and_empty_results(
    store: MilvusVectorStore,
    fake_client: FakeMilvusClient,
) -> None:
    fake_client.hybrid_result = []
    assert store.search(query_text="轴承", query_vector=[1.0] * DIM, limit=3) == []
    reqs = fake_client.hybrid_calls[0]["reqs"]
    assert reqs[0].expr is None
    assert reqs[1].expr is None


def test_search_validates_arguments(store: MilvusVectorStore) -> None:
    with pytest.raises(ValueError):
        store.search(query_text="轴承", query_vector=[1.0] * DIM, limit=0)
    with pytest.raises(ValueError):
        store.search(query_text="  ", query_vector=[1.0] * DIM, limit=1)
    with pytest.raises(ValueError):
        store.search(query_text="轴承", query_vector=[1.0] * (DIM - 1), limit=1)


def test_search_similarity_defaults_to_zero_without_stored_vector(
    store: MilvusVectorStore,
    fake_client: FakeMilvusClient,
) -> None:
    fake_client.get_result = []
    hits = store.search(query_text="轴承", query_vector=[1.0] * DIM, limit=2)
    assert hits[0].similarity == 0.0


def test_get_by_code_returns_record_or_none(
    store: MilvusVectorStore,
    fake_client: FakeMilvusClient,
) -> None:
    record = store.get_by_code("MAT-BRG-6205")
    assert record is not None
    assert record.material_code == "MAT-BRG-6205"
    assert fake_client.query_calls == [
        {
            "collection_name": COLLECTION,
            "ids": ["MAT-BRG-6205"],
            "output_fields": list(OUTPUT_FIELDS),
        }
    ]

    fake_client.query_result = []
    assert store.get_by_code("MAT-404") is None
    with pytest.raises(ValueError):
        store.get_by_code("bad code!")


def test_delete_and_count(store: MilvusVectorStore, fake_client: FakeMilvusClient) -> None:
    assert store.delete_materials(["MAT-1", "MAT-2"]) == 2
    assert fake_client.delete_calls == [{"collection_name": COLLECTION, "ids": ["MAT-1", "MAT-2"]}]
    assert store.delete_materials([]) == 0
    with pytest.raises(ValueError):
        store.delete_materials(["MAT-1", "bad code!"])

    fake_client.delete_result = ["MAT-1"]
    assert store.delete_materials(["MAT-1"]) == 1

    fake_client.delete_result = {}
    assert store.delete_materials(["MAT-1"]) == 1

    assert store.count() == 26


def test_build_filter_expression_variants() -> None:
    assert build_filter_expression(None) == ""
    assert build_filter_expression(SearchFilters()) == ""
    assert build_filter_expression(SearchFilters(category="传感器")) == 'category == "传感器"'
    assert (
        build_filter_expression(SearchFilters(compatible_model="AGV-200"))
        == 'ARRAY_CONTAINS(compatible_models, "AGV-200")'
    )
    assert (
        build_filter_expression(SearchFilters(statuses=(LifecycleStatus.OBSOLETE,)))
        == 'lifecycle_status in ["obsolete"]'
    )
    assert (
        build_filter_expression(SearchFilters(exclude_material_code="MAT-1"))
        == 'material_code != "MAT-1"'
    )
    # Double quotes inside a category are escaped, so the expression cannot be broken out of.
    assert (
        build_filter_expression(SearchFilters(category='A"B'))
        == 'category == "A\\"B"'
    )


def test_string_literal_rejects_unsafe_values() -> None:
    with pytest.raises(ValueError):
        _string_literal("x" * 300)
    with pytest.raises(ValueError):
        _string_literal("A\x00B")
    with pytest.raises(ValueError):
        _string_literal("")
    assert _string_literal('a\\b"c') == '"a\\\\b\\"c"'

    with pytest.raises(ValueError):
        _code_literal('MAT-1" or "1"=="1')
    with pytest.raises(ValueError):
        _code_literal("MAT-1 OR 1=1")
    assert _code_literal("MAT-BRG_6205.v1") == '"MAT-BRG_6205.v1"'