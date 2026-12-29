from __future__ import annotations

from typing import Any

import pytest
from fastapi.testclient import TestClient

from milvus_mssc import __version__
from milvus_mssc.api import create_app
from milvus_mssc.embeddings import HashingTextEmbedder
from milvus_mssc.memory_store import InMemoryVectorStore
from milvus_mssc.service import MaterialIntelligenceService

NEW_MATERIAL: dict[str, Any] = {
    "material_code": "MAT-NEW-000001",
    "description": "深沟球轴承 6205-2RS 内径25mm 外径52mm 宽度15mm 双面橡胶密封 低噪声",
    "category": "未分类",
    "compatible_models": ["LAPTOP-K14"],
    "supplier_code": "SUP-NEW-0001",
    "lifecycle_status": "active",
    "last_action": "new_purchase",
    "buyer_note": "新物料试装",
}


@pytest.fixture()
def client(service: MaterialIntelligenceService) -> TestClient:
    return TestClient(create_app(service))


def test_health(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "version": __version__}


def test_search_endpoint(client: TestClient) -> None:
    response = client.post(
        "/materials/search",
        json={
            "query": "深沟球轴承 6205 双面橡胶密封",
            "limit": 3,
            "statuses": ["active"],
        },
    )
    assert response.status_code == 200
    payload = response.json()
    assert len(payload) == 3
    assert payload[0]["material_code"] == "MAT-BRG-6205"
    assert payload[0]["compatible_models"] == ["LAPTOP-K14", "DESKTOP-M90"]
    assert payload[0]["score"] > 0
    assert 0.5 < payload[0]["similarity"] < 1.0

    filtered = client.post(
        "/materials/search",
        json={
            "query": "深沟球轴承 6205 双面橡胶密封",
            "limit": 5,
            "category": "轴承",
            "compatible_model": "LAPTOP-K14",
            "statuses": ["active"],
        },
    )
    assert filtered.status_code == 200
    assert [hit["material_code"] for hit in filtered.json()] == ["MAT-BRG-6205"]


def test_classify_endpoint(client: TestClient) -> None:
    response = client.post(
        "/materials/classify",
        json={"description": "深沟球轴承 6207-2RS 内径35mm 外径72mm 双面橡胶密封", "top_k": 5},
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["predicted_category"] == "轴承"
    assert 0.0 < payload["confidence"] <= 1.0
    assert len(payload["neighbors"]) == 5


def test_match_endpoint(client: TestClient) -> None:
    response = client.post(
        "/materials/match",
        json={"description": "无刷直流电机 24V 120W 霍尔传感器", "machine_model": "AGV-200", "limit": 5},
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload[0]["material_code"] == "MAT-MTR-BLDC-24V"
    assert all("AGV-200" in hit["compatible_models"] for hit in payload)


def test_advice_endpoint(client: TestClient) -> None:
    response = client.post(
        "/materials/procurement-advice",
        json={"material": NEW_MATERIAL, "top_k": 5},
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["duplicate_suspect"] is True
    assert payload["neighbors"][0]["material_code"] == "MAT-BRG-6205"
    assert payload["recommended_action"] == "continue_supplier"
    assert payload["rationale"]


def test_upsert_endpoint_makes_material_searchable(client: TestClient) -> None:
    material = dict(NEW_MATERIAL)
    material["material_code"] = "MAT-NEW-000099"
    material["description"] = "工业防水接线盒 IP66 200x150x100mm 带电缆格兰头"
    material["category"] = "结构件"
    response = client.put("/materials", json={"materials": [material]})
    assert response.status_code == 200
    assert response.json() == {"indexed": 1}

    search_response = client.post(
        "/materials/search",
        json={"query": "工业防水接线盒 IP66 带电缆格兰头", "category": "结构件", "limit": 1},
    )
    assert search_response.status_code == 200
    assert search_response.json()[0]["material_code"] == "MAT-NEW-000099"


def test_validation_errors(client: TestClient) -> None:
    assert client.post("/materials/search", json={"query": ""}).status_code == 422
    assert client.post("/materials/search", json={"query": "轴承", "limit": 0}).status_code == 422
    assert client.post("/materials/search", json={"query": "轴承", "unknown": 1}).status_code == 422
    assert client.post("/materials/classify", json={"description": "轴承", "top_k": 0}).status_code == 422
    assert client.post("/materials/match", json={"description": "轴承", "machine_model": ""}).status_code == 422
    assert client.put("/materials", json={"materials": []}).status_code == 422

    invalid_model = client.post(
        "/materials/match",
        json={"description": "轴承", "machine_model": "bad model!"},
    )
    assert invalid_model.status_code == 400
    assert "invalid compatible_model" in invalid_model.json()["detail"]

    invalid_advice = client.post(
        "/materials/procurement-advice",
        json={"material": {**NEW_MATERIAL, "supplier_code": "bad code!"}},
    )
    assert invalid_advice.status_code == 422


def test_classify_on_empty_store(embedder: HashingTextEmbedder) -> None:
    service = MaterialIntelligenceService(InMemoryVectorStore(), embedder)
    empty_client = TestClient(create_app(service))
    response = empty_client.post("/materials/classify", json={"description": "深沟球轴承 6205-2RS"})
    assert response.status_code == 200
    assert response.json()["predicted_category"] is None
    assert response.json()["confidence"] == 0.0