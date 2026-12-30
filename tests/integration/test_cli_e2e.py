"""CLI end-to-end tests: the installed ``milvus-mssc`` entry point talking to real Milvus."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import milvus_mssc

pytestmark = pytest.mark.integration

DATA_CSV = Path(__file__).resolve().parents[2] / "data" / "material_master.csv"


def _json_from_stdout(result: subprocess.CompletedProcess[str]):
    assert result.returncode == 0, f"command failed: {result.stderr}"
    return json.loads(result.stdout)


def test_console_script_and_version_command(run_cli, e2e_env) -> None:
    result = run_cli("version")
    payload = _json_from_stdout(result)
    assert payload == {"version": milvus_mssc.__version__}

    script = shutil.which("milvus-mssc", path=str(Path(sys.executable).parent))
    assert script is not None, "console script milvus-mssc missing from the installed environment"
    invoked = subprocess.run(
        [script, "version"],
        cwd=str(Path(__file__).resolve().parents[2]),
        env=e2e_env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
    )
    assert invoked.returncode == 0, invoked.stderr
    assert json.loads(invoked.stdout) == {"version": milvus_mssc.__version__}


def test_cli_index_is_idempotent_against_real_milvus(run_cli) -> None:
    result = run_cli(
        "index",
        "--csv",
        str(DATA_CSV),
        "--backend",
        "milvus",
        "--embedding-dim",
        "256",
    )
    assert _json_from_stdout(result) == {"indexed": 26}


def test_cli_search_classify_match_advise(run_cli) -> None:
    # Runtime options before the subcommand (top-level parser) plus filters.
    search = run_cli(
        "--backend",
        "milvus",
        "search",
        "深沟球轴承 6205 双面橡胶密封",
        "--limit",
        "3",
        "--category",
        "轴承",
        "--model",
        "LAPTOP-K14",
        "--status",
        "active",
    )
    hits = _json_from_stdout(search)
    assert hits[0]["material_code"] == "MAT-BRG-6205"
    assert all(hit["category"] == "轴承" for hit in hits)
    assert all("LAPTOP-K14" in hit["compatible_models"] for hit in hits)

    # Runtime options after the subcommand, relying on env for URI/collection.
    env_only = run_cli("search", "深沟球轴承 6205 双面橡胶密封", "--limit", "3")
    assert _json_from_stdout(env_only)[0]["material_code"] == "MAT-BRG-6205"

    classified = _json_from_stdout(
        run_cli("classify", "深沟球轴承 6207-2RS 内径35mm 外径72mm 双面橡胶密封", "--top-k", "5")
    )
    assert classified["predicted_category"] == "轴承"
    assert 0.8 <= classified["confidence"] <= 1.0

    matched = _json_from_stdout(run_cli("match", "24V 无刷直流电机 带霍尔传感器", "--model", "AGV-200"))
    assert matched
    assert all("AGV-200" in hit["compatible_models"] for hit in matched)
    assert matched[0]["material_code"] == "MAT-MTR-BLDC-24V"

    advised = _json_from_stdout(
        run_cli(
            "advise",
            "--description",
            "深沟球轴承 6205-2RS 内径25mm 外径52mm 宽度15mm 双面橡胶密封 低噪声",
            "--material-code",
            "MAT-NEW-CLI-01",
            "--model",
            "LAPTOP-K14",
        )
    )
    assert advised["duplicate_suspect"] is True
    assert advised["neighbors"][0]["material_code"] == "MAT-BRG-6205"
    assert advised["recommended_action"] == "continue_supplier"


def test_cli_error_contract(run_cli) -> None:
    blank = run_cli("search", "   ", "--limit", "3")
    assert blank.returncode == 1
    assert "error" in json.loads(blank.stderr)

    bad_limit = run_cli("search", "轴承", "--limit", "0")
    assert bad_limit.returncode == 1
    assert "limit" in json.loads(bad_limit.stderr)["error"]

    missing_csv = run_cli("index")
    assert missing_csv.returncode == 1
    assert "--csv" in json.loads(missing_csv.stderr)["error"]

    bad_backend = run_cli("--backend", "unknown", "version")
    assert bad_backend.returncode == 2
    assert "invalid choice" in bad_backend.stderr