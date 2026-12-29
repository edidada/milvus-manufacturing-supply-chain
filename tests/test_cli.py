from __future__ import annotations

import json
from pathlib import Path

import pytest

from milvus_mssc import __version__
from milvus_mssc.cli import build_parser, main

DATA_CSV = Path(__file__).resolve().parents[1] / "data" / "material_master.csv"


def _run(capsys: pytest.CaptureFixture[str], argv: list[str]) -> tuple[int, str, str]:
    code = main(argv)
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def test_parser_metadata() -> None:
    help_text = build_parser().format_help()
    assert "milvus-mssc" in help_text
    assert "search" in help_text and "classify" in help_text and "serve" in help_text


def test_version_command(capsys: pytest.CaptureFixture[str]) -> None:
    code, out, err = _run(capsys, ["version"])
    assert code == 0
    assert err == ""
    assert json.loads(out) == {"version": __version__}


def test_no_command_prints_help(capsys: pytest.CaptureFixture[str]) -> None:
    code, out, err = _run(capsys, [])
    assert code == 2
    assert "usage: milvus-mssc" in out
    assert err == ""


def test_invalid_arguments_return_usage_error(capsys: pytest.CaptureFixture[str]) -> None:
    code = main(["--backend", "unknown", "search", "轴承"])
    assert code == 2
    capsys.readouterr()


def test_index_command(capsys: pytest.CaptureFixture[str]) -> None:
    code, out, _err = _run(
        capsys,
        ["--backend", "memory", "--csv", str(DATA_CSV), "index"],
    )
    assert code == 0
    assert json.loads(out) == {"indexed": 26}


def test_runtime_options_accepted_after_subcommand(capsys: pytest.CaptureFixture[str]) -> None:
    code, out, err = _run(capsys, ["index", "--backend", "memory", "--csv", str(DATA_CSV)])
    assert code == 0
    assert err == ""
    assert json.loads(out) == {"indexed": 26}

    code, out, _err = _run(
        capsys,
        [
            "search", "深沟球轴承 6205 双面橡胶密封",
            "--backend", "memory", "--csv", str(DATA_CSV), "--limit", "1",
        ],
    )
    assert code == 0
    assert json.loads(out)[0]["material_code"] == "MAT-BRG-6205"


def test_index_command_requires_csv(capsys: pytest.CaptureFixture[str]) -> None:
    code, out, err = _run(capsys, ["--backend", "memory", "index"])
    assert code == 1
    assert out == ""
    assert "--csv is required" in json.loads(err)["error"]


def test_missing_csv_returns_error(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    code, out, err = _run(
        capsys,
        ["--backend", "memory", "--csv", str(tmp_path / "missing.csv"), "search", "轴承"],
    )
    assert code == 1
    assert out == ""
    assert "material CSV not found" in json.loads(err)["error"]


def test_search_command(capsys: pytest.CaptureFixture[str]) -> None:
    code, out, err = _run(
        capsys,
        [
            "--backend", "memory", "--csv", str(DATA_CSV),
            "search", "深沟球轴承 6205 双面橡胶密封",
            "--limit", "1", "--category", "轴承", "--model", "LAPTOP-K14", "--status", "active",
        ],
    )
    assert code == 0
    assert err == ""
    payload = json.loads(out)
    assert len(payload) == 1
    assert payload[0]["material_code"] == "MAT-BRG-6205"
    assert payload[0]["category"] == "轴承"


def test_classify_command(capsys: pytest.CaptureFixture[str]) -> None:
    code, out, _err = _run(
        capsys,
        [
            "--backend", "memory", "--csv", str(DATA_CSV),
            "classify", "深沟球轴承 6207-2RS 内径35mm 外径72mm 双面橡胶密封",
            "--top-k", "5",
        ],
    )
    assert code == 0
    payload = json.loads(out)
    assert payload["predicted_category"] == "轴承"
    assert payload["confidence"] > 0


def test_match_command(capsys: pytest.CaptureFixture[str]) -> None:
    code, out, _err = _run(
        capsys,
        [
            "--backend", "memory", "--csv", str(DATA_CSV),
            "match", "无刷直流电机 24V 120W 霍尔传感器",
            "--model", "AGV-200", "--limit", "3",
        ],
    )
    assert code == 0
    payload = json.loads(out)
    assert payload[0]["material_code"] == "MAT-MTR-BLDC-24V"
    assert all("AGV-200" in hit["compatible_models"] for hit in payload)


def test_advise_command(capsys: pytest.CaptureFixture[str]) -> None:
    code, out, _err = _run(
        capsys,
        [
            "--backend", "memory", "--csv", str(DATA_CSV),
            "advise",
            "--description", "深沟球轴承 6205-2RS 内径25mm 外径52mm 宽度15mm 双面橡胶密封 低噪声",
            "--material-code", "MAT-NEW-000001",
            "--category", "未分类",
            "--model", "LAPTOP-K14",
            "--supplier-code", "SUP-NEW-0001",
            "--note", "新物料试装",
        ],
    )
    assert code == 0
    payload = json.loads(out)
    assert payload["duplicate_suspect"] is True
    assert payload["neighbors"][0]["material_code"] == "MAT-BRG-6205"
    assert payload["recommended_action"] == "continue_supplier"
    assert payload["material"]["material_code"] == "MAT-NEW-000001"


def test_value_error_is_reported_as_json(capsys: pytest.CaptureFixture[str]) -> None:
    code, out, err = _run(
        capsys,
        ["--backend", "memory", "--csv", str(DATA_CSV), "match", "轴承", "--model", "bad model!"],
    )
    assert code == 1
    assert out == ""
    assert "invalid compatible_model" in json.loads(err)["error"]