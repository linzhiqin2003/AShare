"""去重指纹的缓存与精度回归，所有搜索使用临时数据。"""

import builtins
import importlib
import tracemalloc
from pathlib import Path

import numpy as np
import panelops
import pytest

from ashare.factor import call, field
from ashare.factor.mining import open_ledger
from ashare.factor.mining.synthetic import market, planted_expression
from test.factor.test_mining_search import Fixed, _run, _strip

search = importlib.import_module("ashare.factor.mining.search")


def run(panel, tmp, name, count):
    return _run(
        panel,
        tmp,
        name,
        strategy=Fixed(
            [planted_expression(), field("volume"), call("negate", field("high"))]
        ),
        existing={"a": field("close"), "b": field("open")},
        screen_t=-100,
        dedup_threshold=1.5,
        fingerprint_rows=count,
        threads=1,
    )


@pytest.mark.parametrize("initial_count", [1, 3])
def test_different_sampling_counts_reuse_metrics_but_not_wrong_rows(
    tmp_path, initial_count
):
    panel = market(t=420, n=60, seed=3, strength=0.003)
    first = run(panel, tmp_path, "resume", initial_count)
    expected = run(panel, tmp_path, "fresh", 11)
    actual = run(panel, tmp_path, "resume", 11)
    assert first.selected and actual.selected
    assert actual.summary["cache_hits"] == len(actual.candidates)
    assert _strip(actual) == _strip(expected)
    assert (
        actual.summary["existing_correlation"]
        == expected.summary["existing_correlation"]
    )
    assert first.summary["search_id"] == actual.summary["search_id"]
    assert open_ledger(root=tmp_path / "resume").trials() == len(first.candidates)
    for path in (tmp_path / "resume" / "fingerprints").glob("*.npy"):
        assert np.load(path).shape == (11, len(panel.symbols))


def test_report_reuses_the_fingerprints_that_determined_selection(
    tmp_path, monkeypatch
):
    panel = market(t=420, n=60, seed=3, strength=0.003)
    reads = []
    original = Path.open
    direct = builtins.open

    def track(path, mode="r", *args, **kwargs):
        if path.parent.name == "fingerprints" and "r" in mode:
            reads.append(path.name)
        return original(path, mode, *args, **kwargs)

    def direct_track(path, mode="r", *args, **kwargs):
        if (
            not isinstance(path, int)
            and Path(path).parent.name == "fingerprints"
            and "r" in mode
        ):
            reads.append(Path(path).name)
        return direct(path, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", track)
    monkeypatch.setattr(builtins, "open", direct_track)
    result = run(panel, tmp_path, "cached", 7)
    assert result.summary["existing_correlation"]
    assert not reads
    again = run(panel, tmp_path, "cached", 7)
    assert (
        again.summary["existing_correlation"] == result.summary["existing_correlation"]
    )
    assert len(reads) == len(set(reads)) == result.summary["backtested"]


@pytest.mark.parametrize("width", [1, 23, 5929, 9001])
def test_every_fingerprint_and_correlation_bit(width):
    rng = np.random.default_rng(width)
    scores = rng.standard_normal((11, width))
    scores[2] = np.nan
    scores[3] = 0
    scores[4, ::2] = np.inf
    rows = np.array([1, 1, 2, 3, 4, 8])
    for x in (scores, scores[:, ::-1], scores.astype(np.float32)):
        sub = np.ascontiguousarray(np.asarray(x, dtype=np.float64)[rows])
        raw = panelops.cs_rank(sub, normalize=True)
        r = np.where(np.isfinite(raw), raw - 0.5, 0.0)
        norm = np.sqrt((r * r).sum(axis=1, keepdims=True))
        reference = np.where(norm > 0, r / np.where(norm > 0, norm, 1), 0.0).astype(
            np.float16
        )
        actual = search.fingerprint(x, rows)
        assert (
            actual.dtype == reference.dtype and actual.tobytes() == reference.tobytes()
        )
        other = rng.normal(size=actual.shape).astype(np.float16)
        expected = float(
            (actual.astype(float) * other.astype(float)).sum(axis=1).mean()
        )
        before = actual.tobytes()
        assert search.fingerprint_corr(actual, other).hex() == expected.hex()
        items = [("first", other), ("again", other)]
        assert [(k, c.hex()) for k, c in search._correlations(actual, items)] == [
            ("first", expected.hex()),
            ("again", expected.hex()),
        ]
        assert actual.tobytes() == before


def test_correlation_avoids_two_full_casts():
    x = np.ones((16, 5929), np.float16)
    y = x.copy()
    tracemalloc.start()
    try:
        assert search.fingerprint_corr(x, y) == 5929
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < x.size * 16


def test_invalid_artifacts_recompute_only_fingerprints(tmp_path):
    panel = market(t=420, n=60, seed=3, strength=0.003)
    original = run(panel, tmp_path, "partial", 8)
    paths = sorted((tmp_path / "partial" / "fingerprints").glob("*.npy"))
    assert len(paths) == 3
    expected = [p.read_bytes() for p in paths]
    paths[0].write_bytes(expected[0][:-4])
    np.save(paths[1], np.zeros((8, 60), dtype=float))
    np.save(paths[2], np.full((8, 60), np.nan, np.float16))
    fixed = run(panel, tmp_path, "partial", 8)
    assert fixed.summary["cache_hits"] == len(paths)
    assert (
        fixed.summary["existing_correlation"]
        == original.summary["existing_correlation"]
    )
    assert [p.read_bytes() for p in paths] == expected


def test_array_identity_matches_historical_trial_id_with_bounded_space():
    # 旧的台账键由 JSON 字符串的摘要组成。完整 hex 再转 JSON 会生成多份大字符串。
    original = np.linspace(-1, 1, 1024 * 512).reshape(1024, 512)
    original[0, :4] = [np.nan, np.inf, -np.inf, -0.0]
    for a in (
        original,
        original[:0],
        original[::-1, ::3],
        np.array(4.5),
        original.astype(">f4"),
        np.packbits(original > 0),
        np.arange("2020-01", "2023-01", dtype="datetime64[M]"),
    ):
        expected = search.digest(
            ["array", str(a.dtype), list(a.shape), search.digest(a.tobytes().hex())]
        )
        assert search._obj_digest(a) == expected
    tracemalloc.start()
    try:
        search._obj_digest(original)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 1024 * 1024


def test_fingerprint_does_not_modify_slice_inputs():
    x = np.arange(77, dtype=float).reshape(7, 11)
    before = x.tobytes()
    expected = search.fingerprint(x, np.arange(2, 7))
    for mutable in (True, False):
        x.setflags(write=mutable)
        assert search.fingerprint(x, slice(2, 7)).tobytes() == expected.tobytes()
        assert x.tobytes() == before


def test_pairwise_products_cover_every_finite_half_value_and_extremes():
    # 覆盖所有有限半精度数，特意跨过 NumPy 分块边界，归约仍按原双精度顺序。
    all_halves = np.arange(1 << 16, dtype=np.uint16).view(np.float16)
    x = all_halves[np.isfinite(all_halves)].reshape(4, -1)
    others = [
        x[:, ::-1].copy(),
        np.roll(x, 1),
        np.full_like(x, np.finfo(np.float16).max),
        np.full_like(x, np.finfo(np.float16).smallest_subnormal),
        np.full_like(x, -0.0),
    ]
    for other in others:
        product = x.astype(float) * other.astype(float)
        assert (
            np.multiply(x, other, dtype=np.float32).astype(float).tobytes()
            == product.tobytes()
        )
        assert (
            search.fingerprint_corr(x, other).hex()
            == float(product.sum(axis=1).mean()).hex()
        )
    x[0, 0] = np.inf
    with np.errstate(invalid="raise"), pytest.raises(FloatingPointError):
        search.fingerprint_corr(x, others[-1])
