"""Runtime configuration loaded from environment variables."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass

DEFAULT_MILVUS_URI = "http://localhost:19530"
DEFAULT_COLLECTION_NAME = "manufacturing_materials"
DEFAULT_EMBEDDING_DIM = 256

ENV_MILVUS_URI = "MILVUS_URI"
ENV_MILVUS_TOKEN = "MILVUS_TOKEN"
ENV_MILVUS_USER = "MILVUS_USER"
ENV_MILVUS_PASSWORD = "MILVUS_PASSWORD"
ENV_MILVUS_DB_NAME = "MILVUS_DB_NAME"
ENV_COLLECTION = "MSS_COLLECTION"
ENV_EMBEDDING_DIM = "MSS_EMBEDDING_DIM"


@dataclass(frozen=True, slots=True)
class Settings:
    """Immutable settings for the Milvus adapter and service."""

    milvus_uri: str = DEFAULT_MILVUS_URI
    milvus_token: str = ""
    milvus_user: str = ""
    milvus_password: str = ""
    milvus_db_name: str = ""
    collection_name: str = DEFAULT_COLLECTION_NAME
    embedding_dim: int = DEFAULT_EMBEDDING_DIM

    def __post_init__(self) -> None:
        if not self.milvus_uri.strip():
            raise ValueError("milvus_uri must not be blank")
        if not self.collection_name.strip():
            raise ValueError("collection_name must not be blank")
        if isinstance(self.embedding_dim, bool) or not isinstance(self.embedding_dim, int):
            raise ValueError("embedding_dim must be an integer")
        if self.embedding_dim < 8:
            raise ValueError("embedding_dim must be >= 8")
        if bool(self.milvus_user) != bool(self.milvus_password):
            raise ValueError("milvus_user and milvus_password must be provided together")

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> "Settings":
        env = os.environ if environ is None else environ
        raw_dim = env.get(ENV_EMBEDDING_DIM, str(DEFAULT_EMBEDDING_DIM))
        try:
            embedding_dim = int(raw_dim)
        except ValueError as exc:
            raise ValueError(f"{ENV_EMBEDDING_DIM} must be an integer, got {raw_dim!r}") from exc
        return cls(
            milvus_uri=env.get(ENV_MILVUS_URI, DEFAULT_MILVUS_URI),
            milvus_token=env.get(ENV_MILVUS_TOKEN, ""),
            milvus_user=env.get(ENV_MILVUS_USER, ""),
            milvus_password=env.get(ENV_MILVUS_PASSWORD, ""),
            milvus_db_name=env.get(ENV_MILVUS_DB_NAME, ""),
            collection_name=env.get(ENV_COLLECTION, DEFAULT_COLLECTION_NAME),
            embedding_dim=embedding_dim,
        )