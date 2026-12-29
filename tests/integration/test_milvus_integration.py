"""Opt-in integration test against a real Milvus server.

Never runs locally or in default CI: it is skipped unless both
``MSS_RUN_MILVUS_INTEGRATION=1`` and ``MILVUS_URI`` point at a reachable Milvus deployment.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from milvus_mssc.config import Settings
from milvus_mssc.data_loader import load_materials_csv
from milvus_mssc.embeddings import HashingTextEmbedder
from milvus_mssc.milvus_store import MilvusVectorStore
from milvus_mssc.service import MaterialIntelligenceService

DATA_CSV = Path(__file__).resolve().parents[2] / "data" / "material_master.csv"

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        os.environ.get("MSS_RUN_MILVUS_INTEGRATION") != "1" or not os.environ.get("MILVUS_URI"),
        reason="Set MSS_RUN_MILVUS_INTEGRATION=1 and MILVUS_URI to run against a real Milvus server",
    ),
]


def test_index_and_search_against_real_milvus() -> None:
    settings = Settings.from_env()
    store = MilvusVectorStore.from_settings(settings)
    embedder = HashingTextEmbedder(settings.embedding_dim)
    service = MaterialIntelligenceService(store, embedder)

    records = load_materials_csv(DATA_CSV)
    service.index_materials(records)

    hits = service.search_materials("深沟球轴承 6205 双面橡胶密封", limit=3)
    assert hits
    assert hits[0].material_code == "MAT-BRG-6205"

    classified = service.classify_material("深沟球轴承 6207-2RS 内径35mm 外径72mm 双面橡胶密封")
    assert classified.predicted_category == "轴承"