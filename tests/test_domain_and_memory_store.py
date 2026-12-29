from __future__ import annotations

from pathlib import Path

import pytest

from milvus_mssc.config import Settings
from milvus_mssc.data_loader import load_materials_csv
from milvus_mssc.domain import (
    CODE_PATTERN,
    LastAction,
    LifecycleStatus,
    MaterialRecord,
    SearchFilters,
)
from milvus_mssc.embeddings import HashingTextEmbedder
from milvus_mssc.memory_store import InMemoryVectorStore


def _record(code: str = "MAT-TEST-0001", **overrides: object) -> MaterialRecord:
    payload: dict[str, object] = {
        "material_code": code,
        "description": "深沟球轴承 6205-2RS 内径25mm 外径52mm 双面橡胶密封",
        "category": "轴承",
        "compatible_models": ["AGV-200", "CNC-500"],
        "supplier_code": "SUP-1001",
    }
    payload.update(overrides)
    return MaterialRecord.model_validate(payload)


def test_material_record_normalizes_and_validates() -> None:
    record = _record(compatible_models=[" AGV-200 ", "CNC-500", "AGV-200"])
    assert record.compatible_models == ("AGV-200", "CNC-500")
    assert record.lifecycle_status is LifecycleStatus.ACTIVE
    assert record.last_action is LastAction.CONTINUE_SUPPLIER

    assert CODE_PATTERN.fullmatch("LAPTOP-K14")
    with pytest.raises(ValueError):
        _record(material_code="bad code!")
    with pytest.raises(ValueError):
        _record(supplier_code="-SUP")
    with pytest.raises(ValueError):
        _record(compatible_models=["BAD MODEL"])
    with pytest.raises(ValueError):
        _record(description="line1\nline2")
    with pytest.raises(ValueError):
        MaterialRecord.model_validate(
            {
                "material_code": "MAT-X",
                "description": "描述",
                "category": "轴承",
                "compatible_models": ["AGV-200"],
                "supplier_code": "SUP-1",
                "unexpected": "field",
            }
        )


def test_search_filters_validation() -> None:
    filters = SearchFilters(
        category="轴承",
        compatible_model="AGV-200",
        statuses=(LifecycleStatus.ACTIVE,),
        exclude_material_code="MAT-BRG-6205",
    )
    assert filters.compatible_model == "AGV-200"
    with pytest.raises(ValueError):
        SearchFilters(category="  ")
    with pytest.raises(ValueError):
        SearchFilters(category="bad\ncategory")
    with pytest.raises(ValueError):
        SearchFilters(compatible_model="bad model")
    with pytest.raises(ValueError):
        SearchFilters(exclude_material_code="MAT OR 1=1")


def test_settings_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    defaults = Settings.from_env({})
    assert defaults.milvus_uri == "http://localhost:19530"
    assert defaults.collection_name == "manufacturing_materials"
    assert defaults.embedding_dim == 256

    configured = Settings.from_env(
        {
            "MILVUS_URI": "http://milvus:19530",
            "MILVUS_TOKEN": "root:Milvus",
            "MILVUS_DB_NAME": "manufacturing",
            "MSS_COLLECTION": "materials_v2",
            "MSS_EMBEDDING_DIM": "512",
        }
    )
    assert configured.milvus_uri == "http://milvus:19530"
    assert configured.milvus_token == "root:Milvus"
    assert configured.milvus_db_name == "manufacturing"
    assert configured.collection_name == "materials_v2"
    assert configured.embedding_dim == 512

    basic_auth = Settings.from_env(
        {
            "MILVUS_URI": "http://localhost:19530",
            "MILVUS_USER": "root",
            "MILVUS_PASSWORD": "secret",
            "MILVUS_DB_NAME": "default",
        }
    )
    assert basic_auth.milvus_user == "root"
    assert basic_auth.milvus_password == "secret"
    assert basic_auth.milvus_db_name == "default"
    assert basic_auth.milvus_token == ""

    with pytest.raises(ValueError):
        Settings(milvus_user="root")
    with pytest.raises(ValueError):
        Settings(milvus_password="secret")
    with pytest.raises(ValueError):
        Settings.from_env({"MSS_EMBEDDING_DIM": "abc"})
    with pytest.raises(ValueError):
        Settings(milvus_uri=" ")
    with pytest.raises(ValueError):
        Settings(collection_name="")
    with pytest.raises(ValueError):
        Settings(embedding_dim=4)
    with pytest.raises(ValueError):
        Settings(embedding_dim=True)  # type: ignore[arg-type]

    # monkeypatch proves the default environ path is exercised.
    monkeypatch.setenv("MSS_COLLECTION", "from_process_env")
    assert Settings.from_env().collection_name == "from_process_env"


def test_load_materials_csv_roundtrip(records: list[MaterialRecord]) -> None:
    assert len(records) == 26
    by_code = {record.material_code: record for record in records}
    bearing = by_code["MAT-BRG-6205"]
    assert bearing.category == "轴承"
    assert bearing.compatible_models == ("LAPTOP-K14", "DESKTOP-M90")
    assert bearing.last_action is LastAction.CONTINUE_SUPPLIER
    assert by_code["MAT-BRG-7205"].lifecycle_status is LifecycleStatus.EOL
    assert by_code["MAT-FLT-HVAC-003"].last_action is LastAction.REUSE_STOCK


def test_load_materials_csv_errors(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_materials_csv(tmp_path / "missing.csv")

    missing_columns = tmp_path / "missing_columns.csv"
    missing_columns.write_text("material_code,description\nMAT-1,描述\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing required columns"):
        load_materials_csv(missing_columns)

    invalid_row = tmp_path / "invalid_row.csv"
    invalid_row.write_text(
        "material_code,description,category,compatible_models,supplier_code\n"
        "MAT-1,深沟球轴承,轴承,BAD MODEL,SUP-1\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="invalid material row at line 2"):
        load_materials_csv(invalid_row)

    duplicate = tmp_path / "duplicate.csv"
    duplicate.write_text(
        "material_code,description,category,compatible_models,supplier_code\n"
        "MAT-1,深沟球轴承,轴承,AGV-200,SUP-1\n"
        "MAT-1,深沟球轴承,轴承,AGV-200,SUP-1\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicate material_code"):
        load_materials_csv(duplicate)

    minimal = tmp_path / "minimal.csv"
    minimal.write_text(
        "material_code,description,category,compatible_models,supplier_code,lifecycle_status,last_action,buyer_note\n"
        "MAT-2,深沟球轴承 6205,轴承,AGV-200|CNC-500,SUP-1,,,\n",
        encoding="utf-8",
    )
    loaded = load_materials_csv(minimal)
    assert loaded[0].lifecycle_status is LifecycleStatus.ACTIVE
    assert loaded[0].last_action is LastAction.CONTINUE_SUPPLIER
    assert loaded[0].buyer_note == ""


def test_in_memory_store_crud_and_filters(embedder: HashingTextEmbedder) -> None:
    store = InMemoryVectorStore()
    store.ensure_collection()
    records = [
        _record("MAT-0001", category="轴承", compatible_models=["AGV-200"]),
        _record(
            "MAT-0002",
            description="无刷直流电机 24V 120W 带霍尔传感器",
            category="电机",
            compatible_models=["CNC-500"],
            lifecycle_status=LifecycleStatus.EOL,
        ),
    ]
    vectors = embedder.embed_batch([record.description for record in records])
    assert store.upsert_materials(records, vectors) == 2
    assert store.count() == 2
    assert store.get_by_code("MAT-0001") == records[0]
    assert store.get_by_code("MAT-404") is None

    query_vector = embedder.embed("深沟球轴承 6205 密封")
    all_hits = store.search(query_text="深沟球轴承 6205 密封", query_vector=query_vector, limit=5)
    assert [hit.material_code for hit in all_hits] == ["MAT-0001", "MAT-0002"]
    assert all_hits[0].similarity > all_hits[1].similarity

    by_category = store.search(
        query_text="深沟球轴承 6205 密封",
        query_vector=query_vector,
        limit=5,
        filters=SearchFilters(category="电机"),
    )
    assert [hit.material_code for hit in by_category] == ["MAT-0002"]

    by_model = store.search(
        query_text="深沟球轴承 6205 密封",
        query_vector=query_vector,
        limit=5,
        filters=SearchFilters(compatible_model="AGV-200"),
    )
    assert [hit.material_code for hit in by_model] == ["MAT-0001"]

    by_status = store.search(
        query_text="深沟球轴承 6205 密封",
        query_vector=query_vector,
        limit=5,
        filters=SearchFilters(statuses=(LifecycleStatus.EOL,)),
    )
    assert [hit.material_code for hit in by_status] == ["MAT-0002"]

    excluded = store.search(
        query_text="深沟球轴承 6205 密封",
        query_vector=query_vector,
        limit=5,
        filters=SearchFilters(exclude_material_code="MAT-0001"),
    )
    assert [hit.material_code for hit in excluded] == ["MAT-0002"]

    no_match = store.search(
        query_text="深沟球轴承 6205 密封",
        query_vector=query_vector,
        limit=5,
        filters=SearchFilters(category="不存在"),
    )
    assert no_match == []

    with pytest.raises(ValueError):
        store.upsert_materials(records, vectors[:1])
    with pytest.raises(ValueError):
        store.search(query_text="x", query_vector=query_vector, limit=0)
    with pytest.raises(ValueError):
        store.search(query_text="  ", query_vector=query_vector, limit=3)

    assert store.delete_materials(["MAT-0001", "MAT-0001", "MAT-404"]) == 1
    assert store.count() == 1
    assert store.delete_materials([]) == 0