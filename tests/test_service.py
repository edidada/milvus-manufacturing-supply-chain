from __future__ import annotations

from milvus_mssc.domain import (
    LastAction,
    LifecycleStatus,
    MaterialRecord,
    SearchFilters,
)
from milvus_mssc.embeddings import HashingTextEmbedder
from milvus_mssc.memory_store import InMemoryVectorStore
from milvus_mssc.service import MaterialIntelligenceService


def _new_material(**overrides: object) -> MaterialRecord:
    payload: dict[str, object] = {
        "material_code": "MAT-NEW-000001",
        "description": "深沟球轴承 6205-2RS 内径25mm 外径52mm 宽度15mm 双面橡胶密封 低噪声",
        "category": "未分类",
        "compatible_models": ["LAPTOP-K14"],
        "supplier_code": "SUP-NEW-0001",
    }
    payload.update(overrides)
    return MaterialRecord.model_validate(payload)


def test_search_materials_ranks_expected_bearing_first(service: MaterialIntelligenceService) -> None:
    hits = service.search_materials("深沟球轴承 6205 双面橡胶密封", limit=3)
    assert len(hits) == 3
    assert hits[0].material_code == "MAT-BRG-6205"
    assert hits[0].description.startswith("深沟球轴承 6205-2RS")
    assert hits[0].similarity > 0.5
    assert hits[0].score >= hits[1].score >= hits[2].score


def test_search_materials_applies_scalar_filters(service: MaterialIntelligenceService) -> None:
    sensor_hits = service.search_materials(
        "温度传感器 PT100",
        limit=5,
        filters=SearchFilters(category="传感器"),
    )
    assert sensor_hits
    assert {hit.category for hit in sensor_hits} == {"传感器"}
    assert sensor_hits[0].material_code == "MAT-SEN-TEMP-PT100"

    eol_hits = service.search_materials(
        "轴承",
        limit=10,
        filters=SearchFilters(statuses=(LifecycleStatus.EOL,)),
    )
    assert [hit.material_code for hit in eol_hits] == ["MAT-BRG-7205"]

    model_hits = service.search_materials(
        "轴承",
        limit=10,
        filters=SearchFilters(compatible_model="SERVER-SR6"),
    )
    assert model_hits
    assert all("SERVER-SR6" in hit.compatible_models for hit in model_hits)


def test_search_materials_validation(service: MaterialIntelligenceService) -> None:
    try:
        service.search_materials("轴承", limit=0)
    except ValueError as exc:
        assert "limit" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("expected ValueError for non-positive limit")

    try:
        service.search_materials("   ")
    except ValueError:
        pass
    else:  # pragma: no cover
        raise AssertionError("expected ValueError for blank query")


def test_classify_material_predicts_bearing_category(service: MaterialIntelligenceService) -> None:
    result = service.classify_material(
        "深沟球轴承 6207-2RS 内径35mm 外径72mm 双面橡胶密封",
        top_k=5,
    )
    assert result.predicted_category == "轴承"
    assert 0.0 < result.confidence <= 1.0
    assert result.votes["轴承"] == max(result.votes.values())
    assert result.neighbors
    assert all(hit.category == "轴承" for hit in result.neighbors[:3])


def test_classify_material_on_empty_store(embedder: HashingTextEmbedder) -> None:
    service = MaterialIntelligenceService(InMemoryVectorStore(), embedder)
    result = service.classify_material("深沟球轴承 6205-2RS")
    assert result.predicted_category is None
    assert result.confidence == 0.0
    assert result.votes == {}
    assert result.neighbors == []


def test_match_machine_model_filters_and_ranks(service: MaterialIntelligenceService) -> None:
    hits = service.match_machine_model("无刷直流电机 24V 120W 霍尔传感器", "AGV-200", limit=5)
    assert hits
    assert hits[0].material_code == "MAT-MTR-BLDC-24V"
    assert all("AGV-200" in hit.compatible_models for hit in hits)


def test_advise_procurement_flags_duplicate_and_uses_history(
    service: MaterialIntelligenceService,
) -> None:
    advice = service.advise_procurement(_new_material(), top_k=5)
    assert advice.duplicate_suspect is True
    assert advice.neighbors
    top = advice.neighbors[0]
    assert top.material_code == "MAT-BRG-6205"
    assert top.similarity >= 0.99
    assert top.last_action is LastAction.CONTINUE_SUPPLIER
    assert advice.recommended_action is LastAction.CONTINUE_SUPPLIER
    assert "MAT-BRG-6205" in advice.rationale
    assert advice.action_scores["continue_supplier"] == max(advice.action_scores.values())


def test_advise_procurement_marks_unrelated_material_as_non_duplicate(
    service: MaterialIntelligenceService,
) -> None:
    material = _new_material(
        material_code="MAT-NEW-000002",
        description="工业防水接线盒 IP66 200x150x100mm 带电缆格兰头",
        category="结构件",
    )
    advice = service.advise_procurement(material, top_k=5)
    assert advice.duplicate_suspect is False
    assert advice.neighbors
    assert advice.neighbors[0].similarity < advice.duplicate_threshold
    assert advice.recommended_action is not None
    assert "未发现余弦相似度达到重复阈值" in advice.rationale


def test_advise_procurement_on_empty_store(embedder: HashingTextEmbedder) -> None:
    service = MaterialIntelligenceService(InMemoryVectorStore(), embedder)
    advice = service.advise_procurement(_new_material(), top_k=5)
    assert advice.duplicate_suspect is False
    assert advice.neighbors == []
    assert advice.recommended_action is LastAction.NEW_PURCHASE
    assert advice.action_scores == {}
    assert "没有可参考的历史记录" in advice.rationale


def test_service_constructor_and_argument_validation(
    embedder: HashingTextEmbedder,
) -> None:
    store = InMemoryVectorStore()
    for bad_threshold in (0.0, -0.1, 1.1, True):
        try:
            MaterialIntelligenceService(store, embedder, duplicate_threshold=bad_threshold)  # type: ignore[arg-type]
        except ValueError:
            pass
        else:  # pragma: no cover
            raise AssertionError("expected ValueError for invalid duplicate_threshold")

    service = MaterialIntelligenceService(store, embedder)
    assert service.index_materials([]) == 0
    try:
        service.classify_material("轴承", top_k=0)
    except ValueError:
        pass
    else:  # pragma: no cover
        raise AssertionError("expected ValueError for top_k=0")
    try:
        service.advise_procurement(_new_material(), top_k=0)
    except ValueError:
        pass
    else:  # pragma: no cover
        raise AssertionError("expected ValueError for top_k=0")