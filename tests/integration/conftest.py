"""Session fixtures for end-to-end tests against a real, ephemeral Milvus deployment.

Design rules (industry practice for service-backed E2E):

* The whole suite is skipped unless ``MSS_RUN_MILVUS_INTEGRATION=1`` and ``MILVUS_URI`` are set,
  so unit-only CI jobs and local runs never touch a Milvus server.
* Every session uses a fresh, uniquely named collection (``mssc_e2e_<random>``) and drops it in
  teardown, keeping runs isolated and repeatable (ephemeral environment contract).
* The public API, CLI and schema are exercised against the *installed* package and the real
  Milvus server, never against in-memory substitutes.
* Evidence (metrics JSON, JUnit XML from the workflow) is written under ``E2E_REPORT_DIR``.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import uuid
from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from milvus_mssc.config import Settings
from milvus_mssc.data_loader import load_materials_csv
from milvus_mssc.domain import MaterialRecord
from milvus_mssc.embeddings import HashingTextEmbedder
from milvus_mssc.milvus_store import MilvusVectorStore
from milvus_mssc.service import MaterialIntelligenceService

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_CSV = REPO_ROOT / "data" / "material_master.csv"
INTEGRATION_FLAG = "MSS_RUN_MILVUS_INTEGRATION"
COLLECTION_PREFIX = "mssc_e2e_"
HTTP_STARTUP_TIMEOUT_S = 45.0


def integration_enabled() -> bool:
    """Return True when the real-Milvus E2E suite is explicitly enabled."""

    return os.environ.get(INTEGRATION_FLAG) == "1" and bool(os.environ.get("MILVUS_URI"))


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if integration_enabled():
        return
    skip = pytest.mark.skip(
        reason=f"Set {INTEGRATION_FLAG}=1 and MILVUS_URI to run against a real Milvus server",
    )
    for item in items:
        if "integration" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(scope="session")
def e2e_settings() -> Settings:
    """Settings pointing at the real server with a fresh collection per session."""

    base = Settings.from_env()
    collection_name = os.environ.get("MSS_E2E_COLLECTION") or (
        f"{COLLECTION_PREFIX}{uuid.uuid4().hex[:12]}"
    )
    return replace(base, collection_name=collection_name)


@pytest.fixture(scope="session")
def e2e_client(e2e_settings: Settings) -> Iterator[Any]:
    """Raw MilvusClient used for contract introspection and teardown."""

    from pymilvus import MilvusClient

    client = MilvusClient(
        uri=e2e_settings.milvus_uri,
        token=e2e_settings.milvus_token,
        user=e2e_settings.milvus_user,
        password=e2e_settings.milvus_password,
        db_name=e2e_settings.milvus_db_name,
    )
    try:
        yield client
    finally:
        try:
            if client.has_collection(e2e_settings.collection_name):
                client.drop_collection(e2e_settings.collection_name)
        finally:
            client.close()


@pytest.fixture(scope="session")
def collection_count(e2e_client: Any, e2e_settings: Settings) -> Callable[[], int]:
    """Authoritative row count via ``count(*)`` query (stats can lag behind upserts)."""

    def _count() -> int:
        rows = e2e_client.query(
            collection_name=e2e_settings.collection_name,
            filter="",
            output_fields=["count(*)"],
        )
        if not rows:
            return 0
        return int(rows[0]["count(*)"])

    return _count


@pytest.fixture(scope="session")
def e2e_store(e2e_client: Any, e2e_settings: Settings) -> MilvusVectorStore:
    return MilvusVectorStore(
        e2e_client,
        collection_name=e2e_settings.collection_name,
        embedding_dim=e2e_settings.embedding_dim,
    )


@pytest.fixture(scope="session")
def e2e_embedder(e2e_settings: Settings) -> HashingTextEmbedder:
    return HashingTextEmbedder(e2e_settings.embedding_dim)


@pytest.fixture(scope="session")
def e2e_records() -> list[MaterialRecord]:
    return load_materials_csv(DATA_CSV)


@pytest.fixture(scope="session")
def e2e_service(
    e2e_store: MilvusVectorStore,
    e2e_embedder: HashingTextEmbedder,
    e2e_records: list[MaterialRecord],
) -> MaterialIntelligenceService:
    """Service wired to the real collection and seeded once with the material master CSV."""

    service = MaterialIntelligenceService(e2e_store, e2e_embedder)
    indexed = service.index_materials(e2e_records)
    assert indexed == len(e2e_records), f"expected {len(e2e_records)} indexed rows, got {indexed}"
    return service


@pytest.fixture(scope="session")
def e2e_env(e2e_settings: Settings) -> dict[str, str]:
    """Environment variables so subprocesses (CLI/HTTP server) target the ephemeral collection."""

    env = os.environ.copy()
    env["MILVUS_URI"] = e2e_settings.milvus_uri
    env["MSS_COLLECTION"] = e2e_settings.collection_name
    env["MSS_EMBEDDING_DIM"] = str(e2e_settings.embedding_dim)
    env[INTEGRATION_FLAG] = "1"
    if e2e_settings.milvus_db_name:
        env["MILVUS_DB_NAME"] = e2e_settings.milvus_db_name
    else:
        env.pop("MILVUS_DB_NAME", None)
    if e2e_settings.milvus_token:
        env["MILVUS_TOKEN"] = e2e_settings.milvus_token
    else:
        env.pop("MILVUS_TOKEN", None)
    if e2e_settings.milvus_user:
        env["MILVUS_USER"] = e2e_settings.milvus_user
        env["MILVUS_PASSWORD"] = e2e_settings.milvus_password
    else:
        env.pop("MILVUS_USER", None)
        env.pop("MILVUS_PASSWORD", None)
    return env


@pytest.fixture(scope="session")
def run_cli(
    e2e_env: dict[str, str],
) -> Callable[..., subprocess.CompletedProcess[str]]:
    """Run ``python -m milvus_mssc`` as a subprocess against the real Milvus server."""

    def _run(
        *args: str,
        timeout: float = 60.0,
        env: dict[str, str] | None = None,
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-m", "milvus_mssc", *args],
            cwd=str(REPO_ROOT),
            env=env if env is not None else e2e_env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )

    return _run


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _read_tail(path: Path, limit: int = 4000) -> str:
    try:
        content = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    return content[-limit:]


@pytest.fixture(scope="session")
def http_base_url(e2e_service: MaterialIntelligenceService, e2e_settings: Settings, e2e_env: dict[str, str]) -> Iterator[str]:
    """Start ``milvus-mssc serve`` (uvicorn) in a subprocess and wait for ``/health``."""

    import httpx

    port = _free_port()
    fd, raw_log_path = tempfile.mkstemp(prefix="mssc-serve-", suffix=".log")
    os.close(fd)
    log_path = Path(raw_log_path)
    log_file = log_path.open("w", encoding="utf-8")
    command = [
        sys.executable,
        "-m",
        "milvus_mssc",
        "serve",
        "--backend",
        "milvus",
        "--uri",
        e2e_settings.milvus_uri,
        "--collection",
        e2e_settings.collection_name,
        "--embedding-dim",
        str(e2e_settings.embedding_dim),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
    ]
    process = subprocess.Popen(
        command,
        cwd=str(REPO_ROOT),
        env=e2e_env,
        stdout=log_file,
        stderr=subprocess.STDOUT,
    )
    base_url = f"http://127.0.0.1:{port}"
    deadline = time.monotonic() + HTTP_STARTUP_TIMEOUT_S
    ready = False
    last_error: Exception | None = None
    try:
        while time.monotonic() < deadline:
            if process.poll() is not None:
                break
            try:
                response = httpx.get(f"{base_url}/health", timeout=1.0)
                if response.status_code == 200:
                    ready = True
                    break
            except httpx.HTTPError as exc:  # server not accepting connections yet
                last_error = exc
            time.sleep(0.25)
        if not ready:
            log_file.flush()
            pytest.fail(
                "HTTP server did not become ready within "
                f"{HTTP_STARTUP_TIMEOUT_S:.0f}s (exit={process.poll()}, last_error={last_error!r})\n"
                f"--- server log ---\n{_read_tail(log_path)}",
            )
        yield base_url
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
        log_file.close()
        log_path.unlink(missing_ok=True)


@pytest.fixture(scope="session")
def http_client(http_base_url: str) -> Iterator[Any]:
    import httpx

    with httpx.Client(base_url=http_base_url, timeout=20.0) as client:
        yield client


@pytest.fixture(scope="session", autouse=True)
def metrics_report(e2e_settings: Settings) -> Iterator[dict[str, Any]]:
    """Collect E2E quality/latency evidence and persist it as a CI artifact."""

    report: dict[str, Any] = {
        "milvus_uri": e2e_settings.milvus_uri,
        "milvus_db_name": e2e_settings.milvus_db_name or "default",
        "collection": e2e_settings.collection_name,
        "embedding_dim": e2e_settings.embedding_dim,
        "metrics": {},
    }
    yield report
    report_dir = Path(os.environ.get("E2E_REPORT_DIR", str(REPO_ROOT / "reports")))
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "e2e-metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )