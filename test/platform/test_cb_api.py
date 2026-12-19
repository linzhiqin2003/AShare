"""转债研究路由沿用本机访问保护，报告与 CLI 走同一实现。"""

from dataclasses import asdict
from types import SimpleNamespace

from fastapi.testclient import TestClient

from ashare.platform.app import create_app
from test.factor.test_cb_research import CFG, DAYS, sample


def test_cb_contract_scope_and_batch_limits(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    app = create_app(tmp_path / "platform", data_root=str(data))
    with TestClient(app, base_url="http://127.0.0.1") as client:
        fields = client.get("/api/cb/fields").json()
        assert "model_gap" in fields["fields"]
        assert fields["scenarios"]["call"]["required"] == 15
        url = "/api/cb/research"
        assert client.post(url, json={"expressions": ["close"]}).status_code == 403

        def run(expr="close", **config):
            return client.post(
                url,
                headers={"Origin": "http://127.0.0.1"},
                json={"expressions": [expr], "config": {**asdict(CFG), **config}},
            )

        for args in [
            {"end": "2025-01-01"},
            {"weight": "market"},
            {"neutralize": {}},
            {"clauses": {}},
            {"clauses": [{}]},
            {"groups": False},
            {"horizons": "1,2"},
        ]:
            assert run(**args).status_code == 422
        assert run("delist").status_code == 422
        assert run("ts_mean(close,[1,2,3,4,5,6,7,8,9])").status_code == 422

        def missing(root):
            raise FileNotFoundError(str(data))

        monkeypatch.setattr("ashare.data.open", missing)
        resp = run()
        assert resp.status_code == 503
        assert "面板" in resp.json()["message"] and str(data) not in resp.text

        def reader(root):
            assert root == str(data)
            return SimpleNamespace(funds=sample)

        monkeypatch.setattr("ashare.data.open", reader)
        resp = run("conversion_premium")
        assert resp.status_code == 200
        report = resp.json()
        assert report["dates"] == DAYS
        assert report["items"][0]["ic"]["1"]["days"] == 8
        assert len(report["items"][0]["groups"][0]["nav"]) == len(DAYS)
