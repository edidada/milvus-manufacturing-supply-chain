"""End-to-end tests of the four supply-chain use cases against a real Milvus server."""

from __future__ import annotations

import math
import time
from collections.abc import Callable

import pytest

from milvus_mssc.domain import (
    LastAction,
    LifecycleStatus,
    MaterialRecord,
    SearchFilters,
)
from milvus_mssc.embeddings import HashingTextEmbedder, cosine_similarity
from milvus_mssc.milvus_store import MilvusVectorStore
from milvus_mssc.service import MaterialIntelligenceService

pytestmark = pytest.mark.integration

#: Labeled query -> expected top-1 material code (deterministic for the bundled dataset).
LABELED_QUERIES: tuple[tuple[str, str], ...] = (
    ("深沟球轴承 6205 双面橡胶密封", "MAT-BRG-6205"),
    ("无刷直流电机 24V 120W 霍尔传感器", "MAT-MTR-BLDC-24V"),
    ("M12 圆形连接器 4芯 IP67", "MAT-CON-M12-4P"),
    ("轴流散热风扇 9225 24V 双滚珠轴承", "MAT-FAN-9225"),
)


def _wait_for_count(count_fn: Callable[[], int], expected: int, timeout: float = 20.0) -> int:
    deadline = time.monotonic() + timeout
    last = -1
    while time.monotonic() < deadline:
        last = count_fn()
        if last == expected:
            return last
        time.sleep(0.5)
    raise AssertionError(f"collection count did not reach {expected}, last observed {last}")


def _duplicate_candidate(source: MaterialRecord, material_code: str) -> MaterialRecord:
    return source.model_copy(
        update={
            "material_code": material_code,
            "category": "未分类",
            "compatible_models": ("LAPTOP-K14",),
            "supplier_code": "SUP-NEW-0001",
            "lifecycle_status": LifecycleStatus.ACTIVE,
            "last_action": LastAction.NEW_PURCHASE,
            "buyer_note": "",
        }
    )


def test_search_returns_relevant_top_hit_with_consistent_similarity(
    e2e_service: MaterialIntelligenceService,
    e2e_embedder: HashingTextEmbedder,
) -> None:
    query = "深沟球轴承 6205 双面橡胶密封"
    hits = e2e_service.search_materials(query, limit=5)
    assert hits, "search returned no hits"
    assert hits[0].material_code == "MAT-BRG-6205"

    query_vector = e2e_embedder.embed(query)
    for hit in hits:
        expected_similarity = cosine_similarity(query_vector, e2e_embedder.embed(hit.description))
        assert math.isclose(hit.similarity, expected_similarity, rel_tol=0.0, abs_tol=1e-4), (
            f"stored dense vector for {hit.material_code} does not match the client embedder"
        )
        assert -1.0 <= hit.similarity <= 1.0
        assert hit.score > 0.0

    scores = [hit.score for hit in hits]
    assert scores == sorted(scores, reverse=True), "hits must be ordered by fused score descending"


def test_hybrid_search_recalls_exact_dense_neighbours(
    e2e_service: MaterialIntelligenceService,
    e2e_embedder: HashingTextEmbedder,
    e2e_records: list[MaterialRecord],
    metrics_report: dict,
) -> None:
    record_vectors = {record.material_code: e2e_embedder.embed(record.description) for record in e2e_records}
    per_query_recall: list[float] = []

    for query, expected_code in LABELED_QUERIES:
        query_vector = e2e_embedder.embed(query)
        ranked_exact = sorted(
            record_vectors,
            key=lambda code: cosine_similarity(query_vector, record_vectors[code]),
            reverse=True,
        )
        exact_best = ranked_exact[0]
        dense_top_10 = set(ranked_exact[:10])

        hits = e2e_service.search_materials(query, limit=10)
        returned_codes = [hit.material_code for hit in hits]
        assert expected_code in returned_codes[:5], f"labeled material missing from top-5 for {query!r}"
        assert exact_best in returned_codes, f"exact dense nearest neighbour missing for {query!r}"

        recall = len(dense_top_10 & set(returned_codes)) / len(dense_top_10)
        per_query_recall.append(recall)

    mean_recall = sum(per_query_recall) / len(per_query_recall)
    metrics_report["metrics"]["dense_recall_at_10_via_hybrid"] = {
        "queries": len(LABELED_QUERIES),
        "mean_recall": mean_recall,
        "per_query": per_query_recall,
        "slo": 0.9,
    }
    assert mean_recall >= 0.9, f"hybrid recall of exact dense neighbours too low: {per_query_recall}"


def test_scalar_filters_are_honoured(e2e_service: MaterialIntelligenceService) -> None:
    by_category = e2e_service.search_materials(
        "深沟球轴承 6205 双面橡胶密封",
        limit=10,
        filters=SearchFilters(category="轴承"),
    )
    assert by_category
    assert all(hit.category == "轴承" for hit in by_category)

    by_model = e2e_service.search_materials(
        "电机 传感器 轴承 物料",
        limit=10,
        filters=SearchFilters(compatible_model="AGV-200"),
    )
    assert by_model
    assert all("AGV-200" in hit.compatible_models for hit in by_model)

    by_status = e2e_service.search_materials(
        "轴承",
        limit=10,
        filters=SearchFilters(statuses=(LifecycleStatus.EOL,)),
    )
    assert [hit.material_code for hit in by_status] == ["MAT-BRG-7205"]

    combined = e2e_service.search_materials(
        "轴承",
        limit=10,
        filters=SearchFilters(
            category="轴承",
            compatible_model="AGV-200",
            statuses=(LifecycleStatus.ACTIVE,),
        ),
    )
    assert combined
    assert all(
        hit.category == "轴承"
        and "AGV-200" in hit.compatible_models
        and hit.lifecycle_status is LifecycleStatus.ACTIVE
        for hit in combined
    )

    empty = e2e_service.search_materials(
        "轴承",
        limit=10,
        filters=SearchFilters(category="不存在的分类"),
    )
    assert empty == []


def test_classify_predicts_category_with_weighted_votes(e2e_service: MaterialIntelligenceService) -> None:
    result = e2e_service.classify_material(
        "深沟球轴承 6207-2RS 内径35mm 外径72mm 双面橡胶密封",
        top_k=5,
    )
    assert result.predicted_category == "轴承"
    assert 0.8 <= result.confidence <= 1.0
    assert len(result.neighbors) == 5
    assert result.votes["轴承"] > 0.0
    expected_total = sum(max(hit.similarity, 0.0) for hit in result.neighbors) or float(
        len(result.neighbors)
    )
    assert sum(result.votes.values()) == pytest.approx(expected_total)


def test_match_machine_model_filters_and_ranks(e2e_service: MaterialIntelligenceService) -> None:
    hits = e2e_service.match_machine_model(
        "24V 无刷直流电机 带霍尔传感器",
        "AGV-200",
        limit=5,
    )
    assert hits
    assert all("AGV-200" in hit.compatible_models for hit in hits)
    assert hits[0].material_code == "MAT-MTR-BLDC-24V"


def test_advise_flags_duplicate_and_reuses_historical_action(
    e2e_service: MaterialIntelligenceService,
    e2e_records: list[MaterialRecord],
) -> None:
    source = next(record for record in e2e_records if record.material_code == "MAT-BRG-6205")
    candidate = _duplicate_candidate(source, "MAT-NEW-E2E-01")

    advice = e2e_service.advise_procurement(candidate, top_k=5)
    assert advice.duplicate_suspect is True
    assert advice.duplicate_threshold == 0.92
    assert advice.neighbors[0].material_code == "MAT-BRG-6205"
    assert advice.neighbors[0].similarity >= advice.duplicate_threshold
    assert advice.recommended_action is LastAction.CONTINUE_SUPPLIER
    assert "MAT-BRG-6205" in advice.rationale


def test_advise_with_own_code_excludes_itself_and_avoids_false_duplicate(
    e2e_service: MaterialIntelligenceService,
    e2e_records: list[MaterialRecord],
) -> None:
    source = next(record for record in e2e_records if record.material_code == "MAT-BRG-6205")

    advice = e2e_service.advise_procurement(source, top_k=5)
    assert advice.neighbors
    assert all(hit.material_code != "MAT-BRG-6205" for hit in advice.neighbors)
    assert advice.duplicate_suspect is False
    assert advice.recommended_action in set(LastAction)


def test_advise_novel_description_is_not_a_duplicate(e2e_service: MaterialIntelligenceService) -> None:
    candidate = MaterialRecord(
        material_code="MAT-NEW-E2E-02",
        description="工业级高压变频器 380V 45kW 矢量控制 防护等级IP54",
        category="未分类",
        compatible_models=("AGV-200",),
        supplier_code="SUP-NEW-0001",
        lifecycle_status=LifecycleStatus.ACTIVE,
        last_action=LastAction.NEW_PURCHASE,
    )

    advice = e2e_service.advise_procurement(candidate, top_k=5)
    assert advice.neighbors
    assert advice.duplicate_suspect is False
    assert advice.recommended_action in set(LastAction)
    assert "0.92" in advice.rationale


def test_upsert_get_search_delete_round_trip(
    e2e_service: MaterialIntelligenceService,
    e2e_store: MilvusVectorStore,
    e2e_records: list[MaterialRecord],
    collection_count: Callable[[], int],
) -> None:
    baseline = len(e2e_records)
    material = MaterialRecord(
        material_code="MAT-E2E-TMP-01",
        description="端到端测试专用 高压变频器 380V 45kW 矢量控制 IP54",
        category="测试分类",
        compatible_models=("AGV-200",),
        supplier_code="SUP-E2E-0001",
        lifecycle_status=LifecycleStatus.ACTIVE,
        last_action=LastAction.NEW_PURCHASE,
    )
    assert e2e_service.index_materials([material]) == 1
    try:
        stored = e2e_store.get_by_code(material.material_code)
        assert stored is not None
        assert stored.description == material.description
        assert stored.compatible_models == material.compatible_models
        _wait_for_count(collection_count, baseline + 1)

        hits = e2e_service.search_materials(material.description, limit=3)
        assert hits[0].material_code == material.material_code
        assert math.isclose(hits[0].similarity, 1.0, abs_tol=1e-4)

        updated = material.model_copy(
            update={"buyer_note": "E2E 更新备注", "last_action": LastAction.REUSE_STOCK},
        )
        assert e2e_service.index_materials([updated]) == 1
        stored_again = e2e_store.get_by_code(material.material_code)
        assert stored_again is not None
        assert stored_again.buyer_note == "E2E 更新备注"
        assert stored_again.last_action is LastAction.REUSE_STOCK
    finally:
        assert e2e_store.delete_materials([material.material_code]) >= 1

    assert e2e_store.get_by_code(material.material_code) is None
    _wait_for_count(collection_count, baseline)


def test_invalid_requests_fail_fast_without_corrupting_state(
    e2e_service: MaterialIntelligenceService,
    e2e_store: MilvusVectorStore,
    e2e_settings,
) -> None:
    with pytest.raises(ValueError):
        e2e_service.search_materials("   ")
    with pytest.raises(ValueError):
        e2e_service.search_materials("轴承", limit=0)
    with pytest.raises(ValueError):
        e2e_service.classify_material("轴承", top_k=0)
    with pytest.raises(ValueError):
        e2e_store.search(
            query_text="轴承",
            query_vector=[0.1] * (e2e_settings.embedding_dim - 1),
            limit=1,
        )
    with pytest.raises(ValueError):
        e2e_store.search(query_text="", query_vector=[0.1] * e2e_settings.embedding_dim, limit=1)
    with pytest.raises(ValueError):
        e2e_store.get_by_code('MAT-BRG-6205" or material_code == "x')
    with pytest.raises(ValueError):
        SearchFilters(compatible_model='AGV-200" or 1 == 1')


def test_search_latency_slo_smoke(
    e2e_service: MaterialIntelligenceService,
    metrics_report: dict,
) -> None:
    query = "深沟球轴承 6205 双面橡胶密封"
    for _ in range(5):
        e2e_service.search_materials(query, limit=5)

    samples_ms: list[float] = []
    for _ in range(20):
        started = time.perf_counter()
        e2e_service.search_materials(query, limit=5)
        samples_ms.append((time.perf_counter() - started) * 1000.0)

    samples_ms.sort()
    p50 = samples_ms[len(samples_ms) // 2]
    p95 = samples_ms[math.ceil(0.95 * len(samples_ms)) - 1]
    slo_p95_ms = 1000.0
    metrics_report["metrics"]["search_latency_ms"] = {
        "warmup_queries": 5,
        "samples": len(samples_ms),
        "p50": round(p50, 2),
        "p95": round(p95, 2),
        "max": round(samples_ms[-1], 2),
        "slo_p95_ms": slo_p95_ms,
    }
    assert p95 < slo_p95_ms, f"p95 search latency {p95:.1f} ms exceeded SLO {slo_p95_ms} ms"