"""Domain models and value objects for the material master data domain."""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator

#: Allowed identifiers for material codes, supplier codes and machine-model codes.
#: Restricting identifiers to this alphabet makes them safe to embed in Milvus filter expressions.
CODE_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


class LifecycleStatus(str, Enum):
    """Lifecycle state of a material in the master data system."""

    ACTIVE = "active"
    EOL = "eol"
    OBSOLETE = "obsolete"


class LastAction(str, Enum):
    """Historical procurement decision recorded by the previous buyer."""

    CONTINUE_SUPPLIER = "continue_supplier"
    SUBSTITUTE = "substitute"
    NEW_PURCHASE = "new_purchase"
    REUSE_STOCK = "reuse_stock"


class MaterialRecord(BaseModel):
    """One material master record stored in Milvus."""

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    material_code: str = Field(min_length=1, max_length=64, description="物料编号（Milvus 主键）")
    description: str = Field(min_length=1, max_length=1024, description="物料文字描述")
    category: str = Field(min_length=1, max_length=64, description="物料分类")
    compatible_models: tuple[str, ...] = Field(
        min_length=1,
        max_length=32,
        description="适配机型编码列表",
    )
    supplier_code: str = Field(min_length=1, max_length=64, description="供应商编码")
    lifecycle_status: LifecycleStatus = Field(
        default=LifecycleStatus.ACTIVE,
        description="物料生命周期状态",
    )
    last_action: LastAction = Field(
        default=LastAction.CONTINUE_SUPPLIER,
        description="历史采购决策动作",
    )
    buyer_note: str = Field(default="", max_length=1024, description="历史采购决策备注")

    @field_validator("material_code", "supplier_code")
    @classmethod
    def _validate_code(cls, value: str, info: ValidationInfo) -> str:
        if not CODE_PATTERN.fullmatch(value):
            raise ValueError(f"{info.field_name} must match {CODE_PATTERN.pattern}")
        return value

    @field_validator("compatible_models")
    @classmethod
    def _validate_compatible_models(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        deduped: list[str] = []
        for item in value:
            if not CODE_PATTERN.fullmatch(item):
                raise ValueError(f"invalid machine model code: {item!r}")
            if item not in deduped:
                deduped.append(item)
        return tuple(deduped)

    @field_validator("description", "category", "buyer_note")
    @classmethod
    def _reject_control_characters(cls, value: str, info: ValidationInfo) -> str:
        if any(ord(ch) < 32 for ch in value):
            raise ValueError(f"{info.field_name} must not contain control characters")
        return value


@dataclass(frozen=True, slots=True)
class SearchFilters:
    """Scalar filters pushed down to the vector store (pre-filtering)."""

    category: str | None = None
    compatible_model: str | None = None
    statuses: tuple[LifecycleStatus, ...] | None = None
    exclude_material_code: str | None = None

    def __post_init__(self) -> None:
        if self.category is not None:
            if not self.category.strip() or len(self.category) > 64:
                raise ValueError("category must be a non-blank string of at most 64 characters")
            if any(ord(ch) < 32 for ch in self.category):
                raise ValueError("category must not contain control characters")
        if self.compatible_model is not None and not CODE_PATTERN.fullmatch(self.compatible_model):
            raise ValueError(f"invalid compatible_model: {self.compatible_model!r}")
        if self.exclude_material_code is not None and not CODE_PATTERN.fullmatch(self.exclude_material_code):
            raise ValueError(f"invalid exclude_material_code: {self.exclude_material_code!r}")


class SearchHit(BaseModel):
    """A material returned by similarity search, including ranking and similarity scores."""

    model_config = ConfigDict(frozen=True)

    material_code: str
    description: str
    category: str
    compatible_models: tuple[str, ...]
    supplier_code: str
    lifecycle_status: LifecycleStatus
    last_action: LastAction
    buyer_note: str
    score: float = Field(description="融合排序分数（Milvus RRFRanker 分数，越大越靠前）")
    similarity: float = Field(description="稠密向量余弦相似度，范围 [-1, 1]")


class ClassificationResult(BaseModel):
    """Result of automatic material classification."""

    model_config = ConfigDict(frozen=True)

    predicted_category: str | None = Field(description="预测物料分类；物料库为空时为 null")
    confidence: float = Field(ge=0.0, le=1.0, description="得票占比，范围 [0, 1]")
    votes: dict[str, float] = Field(description="各分类的相似度加权票数")
    neighbors: list[SearchHit] = Field(description="参与投票的历史相似物料")


class ProcurementAdvice(BaseModel):
    """Procurement suggestion for a new or changed material."""

    model_config = ConfigDict(frozen=True)

    material: MaterialRecord
    duplicate_suspect: bool
    duplicate_threshold: float
    neighbors: list[SearchHit]
    recommended_action: LastAction | None
    action_scores: dict[str, float]
    rationale: str