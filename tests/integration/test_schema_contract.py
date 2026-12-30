"""Contract tests for the Milvus schema, indexes and collection lifecycle.

These assertions pin the storage contract that the hybrid retrieval quality depends on:
field types, the BM25 function, the HNSW parameters and the idempotent provisioning path.
"""

from __future__ import annotations

import time
from collections.abc import Callable

import pytest
from pymilvus import DataType, FunctionType

from milvus_mssc.domain import MaterialRecord
from milvus_mssc.milvus_store import DENSE_FIELD, SPARSE_FIELD, MilvusVectorStore

pytestmark = pytest.mark.integration

EXPECTED_FIELDS = {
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
}


def _wait_for_count(count_fn: Callable[[], int], expected: int, timeout: float = 20.0) -> int:
    deadline = time.monotonic() + timeout
    last = -1
    while time.monotonic() < deadline:
        last = count_fn()
        if last == expected:
            return last
        time.sleep(0.5)
    raise AssertionError(f"collection count did not reach {expected}, last observed {last}")


def _flatten_index_params(info: dict) -> dict[str, str]:
    flat: dict[str, str] = {}
    nested = info.get("params")
    if isinstance(nested, dict):
        for key, value in nested.items():
            flat[str(key).lower()] = str(value).upper()
    for key, value in info.items():
        if key == "params":
            continue
        flat[str(key).lower()] = str(value).upper()
    return flat


def test_server_is_reachable_and_version_is_recorded(e2e_client, metrics_report) -> None:
    version = e2e_client.get_server_version()
    assert isinstance(version, str) and version.strip()
    metrics_report["milvus_server_version"] = version


def test_collection_schema_matches_contract(e2e_client, e2e_settings, e2e_service) -> None:
    assert e2e_client.has_collection(e2e_settings.collection_name)
    description = e2e_client.describe_collection(e2e_settings.collection_name)
    fields = {field["name"]: field for field in description["fields"]}
    assert set(fields) == EXPECTED_FIELDS

    # Primary key and identifier columns.
    assert fields["material_code"].get("is_primary") is True
    assert int(fields["material_code"]["type"]) == int(DataType.VARCHAR)
    assert str(fields["material_code"]["params"]["max_length"]) == "64"
    for name in ("category", "supplier_code"):
        assert int(fields[name]["type"]) == int(DataType.VARCHAR)
        assert str(fields[name]["params"]["max_length"]) == "64"
    assert int(fields["lifecycle_status"]["type"]) == int(DataType.VARCHAR)
    assert int(fields["last_action"]["type"]) == int(DataType.VARCHAR)
    assert int(fields["buyer_note"]["type"]) == int(DataType.VARCHAR)
    assert str(fields["buyer_note"]["params"]["max_length"]) == "1024"

    # Description is the analyzer-enabled full-text field.
    assert int(fields["description"]["type"]) == int(DataType.VARCHAR)
    assert str(fields["description"]["params"]["max_length"]) == "1024"
    description_params = str(fields["description"]["params"]).lower()
    assert "chinese" in description_params

    # Compatible machine models are stored as an array of codes.
    assert int(fields["compatible_models"]["type"]) == int(DataType.ARRAY)
    assert int(fields["compatible_models"]["element_type"]) == int(DataType.VARCHAR)
    array_params = str(fields["compatible_models"]["params"])
    assert "32" in array_params and "64" in array_params

    # Dense vector dimension must match the runtime embedding dimension.
    assert int(fields[DENSE_FIELD]["type"]) == int(DataType.FLOAT_VECTOR)
    assert str(fields[DENSE_FIELD]["params"]["dim"]) == str(e2e_settings.embedding_dim)

    # Sparse vector field is produced by the server-side BM25 function.
    assert int(fields[SPARSE_FIELD]["type"]) == int(DataType.SPARSE_FLOAT_VECTOR)
    assert fields[SPARSE_FIELD].get("is_function_output") is True

    functions = description.get("functions") or []
    bm25 = next((fn for fn in functions if fn.get("name") == "description_bm25"), None)
    assert bm25 is not None, f"BM25 function missing from schema: {functions}"
    assert list(bm25["input_field_names"]) == ["description"]
    assert list(bm25["output_field_names"]) == [SPARSE_FIELD]
    function_type = bm25["type"]
    assert function_type == FunctionType.BM25 or getattr(function_type, "name", None) == "BM25"


def test_indexes_match_contract(e2e_client, e2e_settings, e2e_service) -> None:
    names = set(e2e_client.list_indexes(e2e_settings.collection_name))
    assert {
        "description_dense_hnsw",
        "description_sparse_bm25",
        "category_inverted",
        "lifecycle_status_inverted",
    } <= names

    dense = e2e_client.describe_index(e2e_settings.collection_name, "description_dense_hnsw")
    assert dense is not None
    dense_params = _flatten_index_params(dense)
    assert dense_params.get("index_type") == "HNSW"
    assert dense_params.get("metric_type") == "COSINE"
    assert dense_params.get("m") == "16"
    assert dense_params.get("efconstruction") == "200"

    sparse = e2e_client.describe_index(e2e_settings.collection_name, "description_sparse_bm25")
    assert sparse is not None
    sparse_params = _flatten_index_params(sparse)
    assert sparse_params.get("index_type") == "SPARSE_INVERTED_INDEX"
    assert sparse_params.get("metric_type") == "BM25"

    category = e2e_client.describe_index(e2e_settings.collection_name, "category_inverted")
    assert category is not None
    assert _flatten_index_params(category).get("index_type") == "INVERTED"


def test_provisioning_is_idempotent_and_count_matches_dataset(
    e2e_service,
    e2e_store: MilvusVectorStore,
    e2e_records: list[MaterialRecord],
    collection_count: Callable[[], int],
) -> None:
    expected = len(e2e_records)
    assert expected == 26
    _wait_for_count(collection_count, expected)

    # Re-indexing the same records must upsert in place, never duplicate rows.
    assert e2e_service.index_materials(e2e_records) == expected
    _wait_for_count(collection_count, expected)

    # ensure_collection is idempotent even when called repeatedly.
    e2e_store.ensure_collection()
    e2e_store.ensure_collection()
    assert collection_count() == expected