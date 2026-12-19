"""CLI 上下文预算保护：--max-bytes、ASHARE_CLI_MAX_BYTES 与 data fields/search 分页落盘。"""

import csv
import json
from pathlib import Path


def test_max_bytes_overflow_saves_artifact_and_returns_compact_summary(cli, cli_env):
    code, out, err = cli("data", "fields", "--max-bytes", "600")
    assert code == 0, (out, err)
    assert out["schema"] == "ashare.cli/1"
    assert out["command"] == "data fields"
    assert out["truncated"] is True
    assert out["budget_bytes"] == 600
    assert out["total_bytes"] > 600
    artifact = Path(out["artifact"])
    assert artifact.is_file()
    assert artifact.parent == cli_env / "platform" / "cli_outputs"
    full = json.loads(artifact.read_text(encoding="utf-8"))
    assert full["command"] == "data fields"
    assert len(full["data"]["items"]) > 10


def test_env_max_bytes_and_explicit_zero_override(cli, monkeypatch):
    monkeypatch.setenv("ASHARE_CLI_MAX_BYTES", "500")
    code, out, err = cli("data", "fields")
    assert code == 0, err
    assert out["truncated"] is True

    code2, out2, err2 = cli("data", "fields", "--max-bytes", "0")
    assert code2 == 0, err2
    assert "truncated" not in out2
    assert "data" in out2 and len(out2["data"]["items"]) > 10


def test_max_bytes_accepts_equals_syntax_and_rejects_negative(cli):
    code, out, err = cli("--max-bytes=700", "data", "fields")
    assert code == 0, (out, err)
    assert out["truncated"] is True

    code_bad, out_bad, err_bad = cli("data", "fields", "--max-bytes", "-5")
    assert code_bad == 1
    assert out_bad is None
    assert err_bad[-1]["error"] == "usage"


def test_data_fields_pagination_and_output_files(cli, cli_env):
    code_all, out_all, err_all = cli("data", "fields")
    assert code_all == 0, err_all
    total = len(out_all["data"]["items"])
    assert total > 5

    code_p, out_p, err_p = cli("data", "fields", "--limit", "3", "--offset", "2")
    assert code_p == 0, err_p
    assert out_p["data"]["total"] == total
    assert out_p["data"]["offset"] == 2
    assert out_p["data"]["limit"] == 3
    assert out_p["data"]["truncated"] is True
    assert len(out_p["data"]["items"]) == 3
    assert out_p["data"]["items"] == out_all["data"]["items"][2:5]

    csv_path = cli_env / "fields.csv"
    code_csv, out_csv, err_csv = cli("data", "fields", "--output", str(csv_path))
    assert code_csv == 0, err_csv
    assert "items" not in out_csv["data"]
    assert out_csv["data"]["count"] == total
    with csv_path.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == total and rows[0]["name"] == out_all["data"]["items"][0]["name"]

    txt_path = cli_env / "names.txt"
    code_txt, out_txt, err_txt = cli(
        "data", "fields", "--names-only", "--output", str(txt_path)
    )
    assert code_txt == 0, err_txt
    assert out_txt["data"]["count"] == total
    assert len(txt_path.read_text(encoding="utf-8").splitlines()) == total


def test_data_search_limit(cli):
    code, out, err = cli("data", "search", "close", "--limit", "2")
    assert code == 0, err
    assert len(out["data"]["fields"]) <= 2
    assert len(out["data"]["symbols"]) <= 2
    assert "total_fields" in out["data"] and "total_symbols" in out["data"]
