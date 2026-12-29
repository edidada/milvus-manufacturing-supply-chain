"""Application service implementing the after-sales supply-chain use cases."""

from __future__ import annotations

from collections import defaultdict
from typing import Sequence

from .domain import (
    ClassificationResult,
    LastAction,
    MaterialRecord,
    ProcurementAdvice,
    SearchFilters,
    SearchHit,
)
from .embeddings import Embedder
from .ports import VectorHit, VectorStore

DEFAULT_DUPLICATE_THRESHOLD = 0.92


class MaterialIntelligenceService:
    """Orchestrates embedding, vector-store access and business rules.

    Use cases:
        1. ``search_materials``          - similar material retrieval for buyers.
        2. ``classify_material``         - automatic material classification.
        3. ``match_machine_model``       - compatible machine-model matching.
        4. ``advise_procurement``        - historical decision reference and duplicate warning.
    """

    def __init__(
        self,
        store: VectorStore,
        embedder: Embedder,
        *,
        duplicate_threshold: float = DEFAULT_DUPLICATE_THRESHOLD,
    ) -> None:
        if isinstance(duplicate_threshold, bool) or not 0.0 < duplicate_threshold <= 1.0:
            raise ValueError("duplicate_threshold must be within (0, 1]")
        self._store = store
        self._embedder = embedder
        self._duplicate_threshold = duplicate_threshold

    def index_materials(self, records: Sequence[MaterialRecord]) -> int:
        """Embed and upsert material records; returns the number of processed records."""

        if not records:
            return 0
        vectors = self._embedder.embed_batch([record.description for record in records])
        return self._store.upsert_materials(records, vectors)

    def search_materials(
        self,
        query: str,
        *,
        limit: int = 10,
        filters: SearchFilters | None = None,
    ) -> list[SearchHit]:
        if limit <= 0:
            raise ValueError("limit must be positive")
        query_vector = self._embedder.embed(query)
        hits = self._store.search(
            query_text=query,
            query_vector=query_vector,
            limit=limit,
            filters=filters,
        )
        return [self._to_search_hit(hit) for hit in hits]

    def classify_material(self, description: str, *, top_k: int = 5) -> ClassificationResult:
        """Predict the material category by similarity-weighted voting of historical neighbors."""

        if top_k <= 0:
            raise ValueError("top_k must be positive")
        neighbors = self.search_materials(description, limit=top_k)
        if not neighbors:
            return ClassificationResult(
                predicted_category=None,
                confidence=0.0,
                votes={},
                neighbors=[],
            )

        weights = {hit.material_code: max(hit.similarity, 0.0) for hit in neighbors}
        if sum(weights.values()) <= 0.0:
            weights = {hit.material_code: 1.0 for hit in neighbors}

        votes: dict[str, float] = defaultdict(float)
        for hit in neighbors:
            votes[hit.category] += weights[hit.material_code]
        ordered_votes = sorted(votes.items(), key=lambda item: (-item[1], item[0]))
        predicted_category, top_score = ordered_votes[0]
        total = sum(votes.values())
        confidence = 1.0 if total <= 0.0 else min(max(top_score / total, 0.0), 1.0)
        return ClassificationResult(
            predicted_category=predicted_category,
            confidence=confidence,
            votes=dict(ordered_votes),
            neighbors=neighbors,
        )

    def match_machine_model(
        self,
        description: str,
        machine_model: str,
        *,
        limit: int = 5,
    ) -> list[SearchHit]:
        """Find materials whose compatible-model list contains ``machine_model``."""

        filters = SearchFilters(compatible_model=machine_model)
        return self.search_materials(description, limit=limit, filters=filters)

    def advise_procurement(
        self,
        material: MaterialRecord,
        *,
        top_k: int = 5,
    ) -> ProcurementAdvice:
        """Reference historical buyer decisions of similar materials and warn on duplicates."""

        if top_k <= 0:
            raise ValueError("top_k must be positive")
        filters = SearchFilters(exclude_material_code=material.material_code)
        neighbors = self.search_materials(material.description, limit=top_k, filters=filters)

        duplicates = [hit for hit in neighbors if hit.similarity >= self._duplicate_threshold]
        duplicate_suspect = bool(duplicates)

        weights = {hit.material_code: max(hit.similarity, 0.0) for hit in neighbors}
        if neighbors and sum(weights.values()) <= 0.0:
            weights = {hit.material_code: 1.0 for hit in neighbors}

        action_scores: dict[str, float] = defaultdict(float)
        for hit in neighbors:
            action_scores[hit.last_action.value] += weights[hit.material_code]
        ordered_actions = sorted(action_scores.items(), key=lambda item: (-item[1], item[0]))

        recommended_action: LastAction | None
        if duplicate_suspect:
            top = duplicates[0]
            recommended_action = top.last_action
            rationale = (
                f"与新物料描述高度相似的存量物料 {top.material_code}"
                f"（余弦相似度 {top.similarity:.4f}，阈值 {self._duplicate_threshold:.2f}），"
                f"其历史处理动作为 {top.last_action.value}，建议优先复用或替代，避免重复采购。"
            )
        elif neighbors:
            recommended_action = LastAction(ordered_actions[0][0])
            rationale = (
                f"未发现余弦相似度达到重复阈值 {self._duplicate_threshold:.2f} 的存量物料；"
                f"参考最相似物料 {neighbors[0].material_code} 等 {len(neighbors)} 条历史记录，"
                f"建议采购动作 {recommended_action.value}。"
            )
        else:
            recommended_action = LastAction.NEW_PURCHASE
            rationale = "物料库中没有可参考的历史记录，建议按新增采购流程处理。"

        return ProcurementAdvice(
            material=material,
            duplicate_suspect=duplicate_suspect,
            duplicate_threshold=self._duplicate_threshold,
            neighbors=neighbors,
            recommended_action=recommended_action,
            action_scores=dict(ordered_actions),
            rationale=rationale,
        )

    @staticmethod
    def _to_search_hit(hit: VectorHit) -> SearchHit:
        record = hit.record
        return SearchHit(
            material_code=record.material_code,
            description=record.description,
            category=record.category,
            compatible_models=record.compatible_models,
            supplier_code=record.supplier_code,
            lifecycle_status=record.lifecycle_status,
            last_action=record.last_action,
            buyer_note=record.buyer_note,
            score=hit.score,
            similarity=hit.similarity,
        )