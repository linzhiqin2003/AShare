"""读取一个视图或刷新相关性时，检查真正解压的 NPZ 成员及响应字节。"""

from collections import Counter
from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from numpy.lib.npyio import NpzFile

from ashare.platform.analysis import plot_payload, run_variant
from ashare.platform.app import create_app
from ashare.platform.compare import compare
from ashare.platform.config import DEFAULTS
from ashare.platform.language import parse
from ashare.platform.storage import dumps
from bench.platform.synthetic import write_indexes, write_panel


@pytest.fixture
def saved(tmp_path, monkeypatch):
    source = write_panel(tmp_path / "data")
    write_indexes(tmp_path / "data", source)
    app = create_app(tmp_path / "platform", data_root=tmp_path / "data")
    with TestClient(app, base_url="http://127.0.0.1") as client:
        store = app.state.store
        variants = [
            (
                parse("rank(close)", factors={})[0],
                DEFAULTS | {"weights_portfolio": True},
            ),
            (parse("rank(open)", factors={})[0], DEFAULTS),
        ]
        job, runs = store.begin("tab", "synthetic", variants, {})
        for (variant, cfg), run in zip(variants, runs, strict=True):
            summary, arrays = run_variant(variant.expression, source, cfg)
            assert store.save(run["id"], summary, arrays, 0, "synthetic")
        assert store.wait_holdings()
        raw = [store.series(run["id"]) for run in runs]
        reads = Counter()
        get = NpzFile.__getitem__

        def track(file, key):
            if Path(file.zip.filename).parent == store.root / "series":
                reads[Path(file.zip.filename).stem, key] += 1
            return get(file, key)

        monkeypatch.setattr(NpzFile, "__getitem__", track)
        yield client, store, job, runs, raw, reads


def test_views_decompress_only_the_selected_fields(saved):
    client, _, _, runs, raw, reads = saved
    for run, arrays in zip(runs, raw, strict=True):
        for view, fields in (
            ("returns", ("pnl.long_short", "pnl.weights")),
            ("groups", ("groups",)),
            ("long", ("groups",)),
            ("ic", ("ic",)),
            ("subs", ()),
        ):
            reads.clear()
            response = client.get(f"/api/runs/{run['id']}/series?view={view}")
            assert response.status_code == 200
            assert response.content == dumps(plot_payload(arrays, view)).encode()
            wanted = {
                (run["id"], k)
                for k in arrays
                if k.split(".", 1)[1] in ("dates", *fields)
                or (view == "subs" and ".sub." in k)
            }
            assert reads == Counter(wanted)


def test_finish_benchmark_and_comparison_do_not_reread_other_series(saved):
    client, store, job, runs, _, reads = saved

    def expected(fields):
        return Counter((r["id"], field) for r in runs for field in fields)

    store.finish(job, "complete")
    assert reads == expected(("is.dates", "is.pnl.long_short"))
    reads.clear()
    response = client.get(f"/api/jobs/{job}/benchmark")
    assert response.status_code == 200 and len(response.json()["relatives"]) == 2
    assert reads == expected(
        ("is.dates", "is.groups", "validation.dates", "validation.groups")
    )
    ids = [r["entry"] for r in runs]
    matrix = store.correlation_matrix(ids)
    for validation in (False, True):
        reads.clear()
        result = compare(store, ids, validation=validation)
        assert result["correlation"] == matrix["matrix"]
        fields = ["is.dates", "is.pnl.long_short"]
        if validation:
            fields += ["validation.dates", "validation.pnl.long_short"]
        assert reads == expected(fields)


@pytest.mark.parametrize("dtype", ["U8", "S8", np.int32, "datetime64[D]"])
def test_aligned_and_legacy_dates_match_original_bits(dtype):
    from ashare.platform.storage import _correlation

    rng = np.random.default_rng(6168)
    # 相同的乱序日期也不能直用原序，否则浮点归约的次序改变。
    normal = np.arange(20240101, 20240132).astype(dtype)
    shuffled = rng.permutation(normal)
    repeated = np.repeat(normal, 2)
    for a, b in (
        (normal, normal.copy()),
        (normal, normal[2:]),
        (normal[:2], normal),
        (normal, shuffled),
        (shuffled, shuffled),
        (repeated, repeated),
        (normal[:0], normal[:0]),
    ):
        x, y = rng.normal(size=len(a)), rng.normal(size=len(b))
        x[::9], y[::7] = np.nan, np.inf
        _, ix, iy = np.intersect1d(a, b, return_indices=True)
        valid = np.isfinite(x[ix]) & np.isfinite(y[iy])
        actual = _correlation(a, x, b, y)
        if valid.sum() < 3:
            assert actual is None
        else:
            expected = np.corrcoef(x[ix][valid], y[iy][valid])[0, 1]
            assert actual.hex() == float(expected).hex()
        assert _correlation(a, np.zeros_like(x), b, y) is None


def test_benchmark_reuses_only_same_axis_and_trade_time(saved, monkeypatch):
    client, store, job, runs, _, _ = saved
    directory = client.app.state.benchmarks
    rows = store.job(job)["runs"]
    shifted = store.root / "series" / f"{runs[1]['id']}.npz"
    arrays = store.series(runs[1]["id"])
    arrays["is.dates"] = np.roll(arrays["is.dates"], 1)
    np.savez_compressed(shifted, **arrays)
    # 不同收益序列和不同日期顺序，均应与单条独立读取的逐位一致。
    runs = [
        dict(rows[idx], settings={"trade_at": trade})
        for idx, trade in ((0, "open"), (1, "open"), (1, "close"))
    ]
    assert len(arrays["is.dates"]) > 10
    daily = {
        trade: {str(d): i * k for i, d in enumerate(arrays["is.dates"])}
        for trade, k in (("open", 0.001), ("close", -0.001))
    }
    monkeypatch.setattr(directory, "daily", lambda symbol, trade: daily[trade])
    for first, second in pairwise(runs):
        result = directory.comparison(store, [first, second])
        expected = directory.comparison(store, [second])
        assert result["relatives"][second["id"]] == expected["relatives"][second["id"]]
        assert result["parts"] == directory.comparison(store, [first])["parts"]
