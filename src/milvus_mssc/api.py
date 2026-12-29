"""FastAPI HTTP adapter exposing the material intelligence use cases."""

from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from . import __version__
from .config import Settings
from .domain import (
    ClassificationResult,
    LifecycleStatus,
    MaterialRecord,
    ProcurementAdvice,
    SearchFilters,
    SearchHit,
)
from .embeddings import Embedder, HashingTextEmbedder
from .ports import VectorStore
from .service import MaterialIntelligenceService


class SearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    query: str = Field(min_length=1, max_length=1024, description="查询描述，例如物料名称、规格、型号")
    limit: int = Field(default=10, ge=1, le=100)
    category: str | None = Field(default=None, max_length=64)
    compatible_model: str | None = Field(default=None, max_length=64)
    statuses: list[LifecycleStatus] | None = None


class ClassifyRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    description: str = Field(min_length=1, max_length=1024)
    top_k: int = Field(default=5, ge=1, le=50)


class MatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    description: str = Field(min_length=1, max_length=1024)
    machine_model: str = Field(min_length=1, max_length=64)
    limit: int = Field(default=5, ge=1, le=50)


class AdviceRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    material: MaterialRecord
    top_k: int = Field(default=5, ge=1, le=50)


class IndexRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    materials: list[MaterialRecord] = Field(min_length=1, max_length=1000)


class IndexResponse(BaseModel):
    indexed: int


class HealthResponse(BaseModel):
    status: str
    version: str


def create_app(service: MaterialIntelligenceService, *, version: str = __version__) -> FastAPI:
    """Build a FastAPI application around an already-constructed service."""

    app = FastAPI(
        title="Milvus Manufacturing Supply Chain API",
        version=version,
        description="物料相似性检索、自动分类、机型适配匹配与采购决策辅助（Milvus 混合检索）。",
    )

    @app.exception_handler(ValueError)
    async def _handle_value_error(_request: Request, exc: ValueError) -> JSONResponse:
        return JSONResponse(status_code=400, content={"detail": str(exc)})

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse(status="ok", version=version)

    @app.post("/materials/search", response_model=list[SearchHit])
    def search_materials(payload: SearchRequest) -> list[SearchHit]:
        filters = SearchFilters(
            category=payload.category,
            compatible_model=payload.compatible_model,
            statuses=tuple(payload.statuses) if payload.statuses else None,
        )
        return service.search_materials(payload.query, limit=payload.limit, filters=filters)

    @app.post("/materials/classify", response_model=ClassificationResult)
    def classify_material(payload: ClassifyRequest) -> ClassificationResult:
        return service.classify_material(payload.description, top_k=payload.top_k)

    @app.post("/materials/match", response_model=list[SearchHit])
    def match_machine_model(payload: MatchRequest) -> list[SearchHit]:
        return service.match_machine_model(
            payload.description,
            payload.machine_model,
            limit=payload.limit,
        )

    @app.post("/materials/procurement-advice", response_model=ProcurementAdvice)
    def advise_procurement(payload: AdviceRequest) -> ProcurementAdvice:
        return service.advise_procurement(payload.material, top_k=payload.top_k)

    @app.put("/materials", response_model=IndexResponse)
    def upsert_materials(payload: IndexRequest) -> IndexResponse:
        return IndexResponse(indexed=service.index_materials(payload.materials))

    return app


def build_app_from_settings(settings: Settings | None = None) -> FastAPI:
    """Application factory (for ``uvicorn --factory``) wired to a real Milvus server."""

    resolved = settings or Settings.from_env()
    embedder: Embedder = HashingTextEmbedder(resolved.embedding_dim)
    # Imported lazily so that in-memory/offline usage never requires the Milvus client.
    from .milvus_store import MilvusVectorStore

    store: VectorStore = MilvusVectorStore.from_settings(resolved)
    service = MaterialIntelligenceService(store, embedder)
    return create_app(service)