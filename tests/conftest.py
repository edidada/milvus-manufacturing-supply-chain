"""Shared fixtures: all unit tests run against the in-memory store, never a real Milvus."""

from __future__ import annotations

from pathlib import Path

import pytest

from milvus_mssc.data_loader import load_materials_csv
from milvus_mssc.domain import MaterialRecord
from milvus_mssc.embeddings import HashingTextEmbedder
from milvus_mssc.memory_store import InMemoryVectorStore
from milvus_mssc.service import MaterialIntelligenceService

DATA_CSV = Path(__file__).resolve().parents[1] / "data" / "material_master.csv"
EMBEDDING_DIM = 256


@pytest.fixture(scope="session")
def records() -> list[MaterialRecord]:
    return load_materials_csv(DATA_CSV)


@pytest.fixture()
def embedder() -> HashingTextEmbedder:
    return HashingTextEmbedder(EMBEDDING_DIM)


@pytest.fixture()
def service(records: list[MaterialRecord], embedder: HashingTextEmbedder) -> MaterialIntelligenceService:
    store = InMemoryVectorStore()
    service = MaterialIntelligenceService(store, embedder)
    assert service.index_materials(records) == len(records)
    return service