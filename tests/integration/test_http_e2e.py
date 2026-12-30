"""HTTP end-to-end tests: real uvicorn process -> FastAPI -> MilvusVectorStore -> real Milvus."""

from __future__ import annotations

import time
from collections.abc import Callable

import pytest

from milvus_mssc import __version__
from milvus_mssc.milvus_store import MilvusVectorStore

pytestmark = pytest.mark.integration

SEARCH_HIT_KEYS = {
    "material_code",
    "description",
    "category",
    "compatible_models",
    "supplier_code",
    "lifecycle_status",
    "last_action",
    "buyer_note",
    "score",
    "similarity",
}

EXPECTED_OPENAPI_PATHS = {
    "/health",
    "/materials",
    "/materials/search",
    "/materials/classify",
    "/materials/match",
    "/materials/procurement-advice",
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


def test_health_and_openapi_contract(http_client) -> None:
    health = http_client.get("/health")
    assert health.status_code == 200
    assert health.json() == {"status": "ok", "version": __version__}

    openapi = http_client.get("/openapi.json")
    assert openapi.status_code == 200
    paths = set(openapi.json()["paths"])
    assert EXPECTED_OPENAPI_PATHS <= paths


def test_http_search_returns_filtered_hits(http_client) -> None:
    response = http_client.post(
        "/materials/search",
        json={
            "query": "深沟球轴承 6205 双面橡胶密封",
            "limit": 3,
            "category": "轴承",
            "compatible_model": "LAPTOP-K14",
            "statuses": ["active"],
        },
    )
    assert response.status_code == 200
    hits = response.json()
    assert hits, "expected at least one hit"
    assert set(hits[0]) == SEARCH_HIT_KEYS
    assert hits[0]["material_code"] == "MAT-BRG-6205"
    for hit in hits:
        assert hit["category"] == "轴承"
        assert "LAPTOP-K14" in hit["compatible_models"]
        assert hit["lifecycle_status"] == "active"
        assert hit["score"] > 0.0
        assert -1.0 <= hit["similarity"] <= 1.0


def test_http_classify_match_and_procurement_advice(http_client) -> None:
    classified = http_client.post(
        "/materials/classify",
        json={"description": "深沟球轴承 6207-2RS 内径35mm 外径72mm 双面橡胶密封", "top_k": 5},
    )
    assert classified.status_code == 200
    body = classified.json()
    assert body["predicted_category"] == "轴承"
    assert 0.8 <= body["confidence"] <= 1.0
    assert len(body["neighbors"]) == 5
    assert set(body["neighbors"][0]) == SEARCH_HIT_KEYS

    matched = http_client.post(
        "/materials/match",
        json={"description": "24V 无刷直流电机 带霍尔传感器", "machine_model": "AGV-200", "limit": 5},
    )
    assert matched.status_code == 200
    matched_hits = matched.json()
    assert matched_hits
    assert all("AGV-200" in hit["compatible_models"] for hit in matched_hits)
    assert matched_hits[0]["material_code"] == "MAT-MTR-BLDC-24V"

    advice = http_client.post(
        "/materials/procurement-advice",
        json={
            "material": {
                "material_code": "MAT-NEW-HTTP-01",
                "description": "深沟球轴承 6205-2RS 内径25mm 外径52mm 宽度15mm 双面橡胶密封 低噪声",
                "category": "未分类",
                "compatible_models": ["LAPTOP-K14"],
                "supplier_code": "SUP-NEW-0001",
            },
            "top_k": 5,
        },
    )
    assert advice.status_code == 200
    advice_body = advice.json()
    assert advice_body["duplicate_suspect"] is True
    assert advice_body["neighbors"][0]["material_code"] == "MAT-BRG-6205"
    assert advice_body["recommended_action"] == "continue_supplier"


def test_http_put_material_round_trip(
    http_client,
    e2e_store: MilvusVectorStore,
    e2e_records,
    collection_count: Callable[[], int],
) -> None:
    baseline = len(e2e_records)
    _wait_for_count(collection_count, baseline)
    material = {
        "material_code": "MAT-HTTP-TMP-01",
        "description": "HTTP 端到端测试专用 高压变频器 380V 45kW 矢量控制 IP54",
        "category": "测试分类",
        "compatible_models": ["AGV-200"],
        "supplier_code": "SUP-HTTP-0001",
        "lifecycle_status": "active",
        "last_action": "new_purchase",
        "buyer_note": "HTTP E2E",
    }

    put_response = http_client.put("/materials", json={"materials": [material]})
    assert put_response.status_code == 200
    assert put_response.json() == {"indexed": 1}
    try:
        _wait_for_count(collection_count, baseline + 1)
        search = http_client.post(
            "/materials/search",
            json={"query": material["description"], "limit": 3},
        )
        assert search.status_code == 200
        hits = search.json()
        assert hits[0]["material_code"] == "MAT-HTTP-TMP-01"
        assert hits[0]["buyer_note"] == "HTTP E2E"
    finally:
        assert e2e_store.delete_materials(["MAT-HTTP-TMP-01"]) >= 1

    assert e2e_store.get_by_code("MAT-HTTP-TMP-01") is None
    _wait_for_count(collection_count, baseline)


def test_http_validation_and_error_contract(http_client) -> None:
    cases = [
        ("/materials/search", {"query": ""}, 422),
        ("/materials/search", {"query": "轴承", "limit": 0}, 422),
        ("/materials/search", {"query": "轴承", "unexpected": 1}, 422),
        ("/materials/search", {"query": "轴承", "statuses": ["unknown"]}, 422),
        ("/materials/classify", {"description": ""}, 422),
        ("/materials/classify", {"description": "轴承", "top_k": 0}, 422),
        ("/materials/match", {"description": "轴承", "machine_model": "", "limit": 1}, 422),
        ("/materials", {"materials": []}, 422),
    ]
    for path, payload, expected_status in cases:
        response = http_client.post(path, json=payload) if path != "/materials" else http_client.put(path, json=payload)
        assert response.status_code == expected_status, f"{path} {payload} -> {response.status_code} {response.text}"

    injection = http_client.post(
        "/materials/search",
        json={"query": "轴承", "compatible_model": 'AGV-200" or 1 == 1'},
    )
    assert injection.status_code == 400
    assert "invalid compatible_model" in injection.json()["detail"]