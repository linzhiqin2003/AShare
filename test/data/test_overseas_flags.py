"""海外面板核查只展示每个条件下按行出现的前 200 格。"""

import json
import tracemalloc

import numpy as np
import pytest
from test_hk_data import exceptions_file, make

from ashare.data import overseas_verify as audit
from ashare.data.overseas_panel import build_overseas


def test_all_suspect_cells_keep_count_order_and_tail(tmp_path, monkeypatch):
    store, _, _ = make(tmp_path)
    build_overseas(store, "all")
    root = store.root / "panel_all"
    panel = root / json.loads((root / "current.json").read_text())["version"]
    path = panel / "action_suspect.npy"
    old = np.load(path)
    assert old.size > 200
    np.save(path, np.asfortranarray(~old))
    captured = []
    original = audit._audit_panel
    argwhere = np.argwhere
    oversized = []

    def bounded(mask):
        if mask.shape == old.shape and np.count_nonzero(mask) > 200:
            oversized.append(np.count_nonzero(mask))
        return argwhere(mask)

    def record(*args, **kwargs):
        with monkeypatch.context() as local:
            local.setattr(audit.np, "argwhere", bounded)
            result = original(*args, **kwargs)
        captured.extend(result[0])
        return result

    monkeypatch.setattr(audit, "_audit_panel", record)
    report = audit.verify_overseas(store, exceptions_path=exceptions_file(tmp_path))
    meta = json.loads((panel / "metadata.json").read_text())
    message = "不等于 action_source 为 6、7"
    expected = [
        dict(field="action_suspect", problem=message, ts_code=code, trade_date=day)
        for day in meta["dates"]
        for code in meta["symbols"]
    ][:200]
    expected.append(
        dict(field="action_suspect", problem=f"{message}（另有 {old.size - 200} 格）")
    )
    assert captured == expected
    assert report["checks"]["panel"]["failed"] == len(expected)
    assert report["checks"]["panel"]["examples"] == expected[: audit.EXAMPLES]
    assert not oversized


@pytest.mark.parametrize("hits", [0, 1, 199, 200, 201, 511])
@pytest.mark.parametrize("layout", ["C", "F", "reverse"])
def test_sample_across_blocks_matches_row_major(hits, layout):
    mask = np.zeros((413, 41), bool)
    if hits:
        indexes = np.linspace(4095, mask.size - 1, hits, dtype=int)
        mask.flat[indexes] = True
    if layout == "F":
        mask = np.asfortranarray(mask)
    elif layout == "reverse":
        mask = mask[::-1, ::-1]
    mask.setflags(write=False)
    dates = list(map(str, range(mask.shape[0])))
    symbols = list(map(str, range(mask.shape[1])))
    out = [{"problem": "先前错误"}]
    audit._flag_panel(out, dates, symbols, "src", "问题", mask)
    expected = [{"problem": "先前错误"}]
    expected.extend(
        dict(field="src", problem="问题", ts_code=symbols[j], trade_date=dates[i])
        for i, j in np.argwhere(mask)[:200]
    )
    if hits > 200:
        expected.append(dict(field="src", problem=f"问题（另有 {hits - 200} 格）"))
    assert out == expected


def test_dense_errors_do_not_allocate_all_coordinates():
    mask = np.ones((1024, 1024), dtype=bool, order="F")
    labels = list(map(str, range(1024)))
    problems = []
    tracemalloc.start()
    try:
        audit._flag_panel(problems, labels, labels, "field", "问题", mask)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 1024 * 1024
    assert len(problems) == 201
    assert problems[-1] == dict(field="field", problem="问题（另有 1048376 格）")
