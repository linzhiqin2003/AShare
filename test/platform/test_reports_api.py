"""Web 报告查看器后端接口：列表、筛选、HTML/PNG 读取、删除与路径安全。"""

from fastapi.testclient import TestClient

from ashare.platform.app import create_app
from ashare.report import hub
from bench.platform.synthetic import write_panel


def test_reports_api_crud_and_security(tmp_path):
    data = tmp_path / "data"
    write_panel(data)
    platform = tmp_path / "platform"
    app = create_app(platform, data_root=str(data))

    with TestClient(app, base_url="http://127.0.0.1") as client:
        # 初始为空
        empty = client.get("/api/reports")
        assert empty.status_code == 200
        assert empty.json()["total"] == 0
        assert empty.json()["counts"] == {
            "factor": 0,
            "compare": 0,
            "backtest": 0,
            "all": 0,
        }

        root = platform / "reports"
        r1 = hub.save_report(
            kind="factor",
            title="低波动反转",
            subtitle="TOP1800 · 行业中性",
            html="<!doctype html><html><body>factor-1</body></html>",
            png_bytes=b"\x89PNG\r\n\x1a\n1234",
            metrics={"sharpe": 2.1, "return": 0.18},
            expression="-ts_std(turnover, 20)",
            root=root,
        )
        r2 = hub.save_report(
            kind="compare",
            title="三因子对比",
            subtitle="3 个因子 · 样本内对比",
            html="<!doctype html><html><body>compare-2</body></html>",
            metrics={"sharpe": 2.4, "count": 3},
            root=root,
        )

        # 列表、类型筛选与搜索
        listed = client.get("/api/reports").json()
        assert listed["total"] == 2
        assert listed["counts"] == {
            "factor": 1,
            "compare": 1,
            "backtest": 0,
            "all": 2,
        }

        only_factor = client.get("/api/reports", params={"kind": "factor"}).json()
        assert only_factor["total"] == 1
        assert only_factor["items"][0]["id"] == r1["id"]
        assert only_factor["counts"]["compare"] == 1

        queried = client.get("/api/reports", params={"query": "turnover"}).json()
        assert queried["total"] == 1
        assert queried["items"][0]["id"] == r1["id"]

        # 详情、HTML、PNG
        detail = client.get(f"/api/reports/{r1['id']}")
        assert detail.status_code == 200
        assert detail.json()["title"] == "低波动反转"

        html_resp = client.get(f"/api/reports/{r1['id']}/html")
        assert html_resp.status_code == 200
        assert "text/html" in html_resp.headers["content-type"]
        assert "factor-1" in html_resp.text

        png_resp = client.get(f"/api/reports/{r1['id']}/png")
        assert png_resp.status_code == 200
        assert png_resp.headers["content-type"] == "image/png"
        assert png_resp.content.startswith(b"\x89PNG\r\n\x1a\n")

        # 无 PNG 时返回 404
        assert client.get(f"/api/reports/{r2['id']}/png").status_code == 404

        # 路径穿越与非法编号拒绝
        assert client.get("/api/reports/a..b").status_code == 400
        assert client.get("/api/reports/a..b/html").status_code == 400
        assert client.get("/api/reports/nonexistent-id").status_code == 404

        # DELETE 需同源 Origin 头
        assert client.delete(f"/api/reports/{r2['id']}").status_code == 403
        deleted = client.delete(
            f"/api/reports/{r2['id']}", headers={"Origin": "http://127.0.0.1"}
        )
        assert deleted.status_code == 200
        assert deleted.json() == {"deleted": r2["id"]}
        assert client.get("/api/reports").json()["total"] == 1
