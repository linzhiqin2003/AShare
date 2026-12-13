"""paired_ratio 时钟注入的回归测试。

来源：2026-12-13 PR #28 Linux CI 中 test_run_many_batches_ledger_scan 在
`pytest -n auto` 并行抢占下墙时比抖动到 0.53（> 0.50）；切到进程 CPU 时钟后，
外部调度抢占停顿不再计入样本耗时。
"""

import time

import pytest

from .timing import paired_ratio


def test_paired_ratio_uses_injected_clock_and_ignores_wall_stalls():
    now = 0.0

    def fake_clock():
        return now

    def slow_cpu():
        nonlocal now
        now += 0.10

    def fast_cpu_with_wall_stall():
        nonlocal now
        # 模拟外部进程抢占造成的墙时停顿：墙时远高于 CPU 耗时，但注入时钟只记 CPU 增量。
        time.sleep(0.01)
        now += 0.02

    ratio, ta, tb = paired_ratio(
        slow_cpu, fast_cpu_with_wall_stall, rounds=5, minimum=0.0, clock=fake_clock
    )
    assert ratio == pytest.approx(0.2)
    assert ta == pytest.approx(0.10)
    assert tb == pytest.approx(0.02)


def test_paired_ratio_repeats_using_injected_clock():
    now = 0.0
    calls = {"a": 0, "b": 0}

    def fake_clock():
        return now

    def a():
        nonlocal now
        calls["a"] += 1
        now += 0.01

    def b():
        nonlocal now
        calls["b"] += 1
        now += 0.005

    ratio, ta, tb = paired_ratio(a, b, rounds=3, minimum=0.03, clock=fake_clock)
    assert ratio == pytest.approx(0.5)
    assert ta == pytest.approx(0.01)
    assert tb == pytest.approx(0.005)
    # 探测 1 次 + 预热 1 轮 + 测量 3 轮：a 每次 0.01s 需重复 4 次（>=0.03s），b 每次 0.005s 需重复 7 次。
    assert calls["a"] == 1 + 4 * 4
    assert calls["b"] == 1 + 7 * 4
