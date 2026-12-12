"""与 RQAlpha 的真实 A 股逐日逐笔对账与差异归因（DESIGN 第 4 步）。

通过独立子进程调用含 `rqalpha` 的 Python 解释器（默认查找 `.cache/rqalpha-venv/bin/python`
或 `ASHARE_RQALPHA_PYTHON`），把本地 `data/cn` 面板原样喂给两边引擎，实现零外部数据包依赖的
严格同输入核对：

1. ``reconcile_orders``：把 `panelbt` 实际成交单（或指定股数单）原样在 RQAlpha 重放，
   检验现金、持仓、佣金、印花税（含 2023-08-28 减半）、分红、拆股、T+1 与涨跌停拦截；
2. ``reconcile_weights``：把同一组目标权重分别交给 `panelbt` 和 RQAlpha 独立撮合，
   把净值偏差逐项归因到过户费、拆股取整、涨跌停/顺延口径与仓位取整。
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import panelbt as bt
from panelbt.markets import ASHARE

from ashare.backtest.market import iso_dates, market_inputs

BRIDGE_SCRIPT = Path(__file__).with_name("rqalpha_bridge.py")


def find_rqalpha_python(explicit: str | Path | None = None) -> Path:
    """定位安装了 rqalpha 的独立 Python 解释器。"""
    candidates: list[Path] = []
    if explicit is not None:
        candidates.append(Path(explicit))
    env_path = os.environ.get("ASHARE_RQALPHA_PYTHON")
    if env_path:
        candidates.append(Path(env_path))
    repo_root = Path(__file__).resolve().parents[3]
    candidates.append(repo_root / ".cache/rqalpha-venv/bin/python")
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(
        "未找到含 rqalpha 的 Python 环境；请设 ASHARE_RQALPHA_PYTHON 或在 .cache/rqalpha-venv 安装 rqalpha"
    )


@dataclass(frozen=True)
class ReconcileReport:
    """单次 panelbt vs RQAlpha 对账结果与差异归因摘要。"""

    name: str
    mode: str
    exec_price: str
    start_date: str
    end_date: str
    n_days: int
    n_symbols: int
    panelbt_final_nav: float
    rqalpha_final_nav: float
    final_nav_diff_bps: float
    max_abs_nav_diff: float
    max_abs_nav_diff_bps: float
    max_abs_cash_diff: float
    max_abs_pos_diff: float
    panelbt_trades: int
    rqalpha_trades: int
    matched_trades: int
    panelbt_commission: float
    rqalpha_commission: float
    panelbt_tax: float
    rqalpha_tax: float
    panelbt_other_fee: float
    panelbt_slippage: float
    dividend_events: int
    split_events: int
    split_rounding_events: int
    rqalpha_rejects: int
    first_divergence_day: str | None = None
    first_divergence_detail: str | None = None
    attribution: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "mode": self.mode,
            "exec_price": self.exec_price,
            "period": f"{self.start_date}..{self.end_date}",
            "n_days": self.n_days,
            "n_symbols": self.n_symbols,
            "panelbt_final_nav": self.panelbt_final_nav,
            "rqalpha_final_nav": self.rqalpha_final_nav,
            "final_nav_diff_bps": self.final_nav_diff_bps,
            "max_abs_nav_diff_bps": self.max_abs_nav_diff_bps,
            "max_abs_cash_diff": self.max_abs_cash_diff,
            "max_abs_pos_diff": self.max_abs_pos_diff,
            "panelbt_trades": self.panelbt_trades,
            "rqalpha_trades": self.rqalpha_trades,
            "matched_trades": self.matched_trades,
            "commission_diff": self.panelbt_commission - self.rqalpha_commission,
            "tax_diff": self.panelbt_tax - self.rqalpha_tax,
            "panelbt_other_fee": self.panelbt_other_fee,
            "dividend_events": self.dividend_events,
            "split_events": self.split_events,
            "split_rounding_events": self.split_rounding_events,
            "rqalpha_rejects": self.rqalpha_rejects,
            "first_divergence_day": self.first_divergence_day,
            "first_divergence_detail": self.first_divergence_detail,
            "attribution": self.attribution,
        }


def _export_bundle(
    bundle_dir: Path,
    panel,
    board_arr: np.ndarray,
    *,
    mode: str,
    exec_price: str,
    initial_cash: float,
    commission_rate: float,
    commission_min: float,
    slippage: float,
    max_participation: float,
    pit_tax: bool,
    tax_multiplier: float,
    valuation_basis: str = "exec",
    extra_arrays: dict[str, np.ndarray],
) -> None:
    bundle_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "dates": [str(d) for d in np.asarray(panel.dates)],
        "symbols": [str(s) for s in np.asarray(panel.symbols)],
        "boards": [int(x) for x in np.asarray(board_arr)],
        "mode": mode,
        "exec_price": exec_price,
        "initial_cash": float(initial_cash),
        "commission_rate": float(commission_rate),
        "commission_min": float(commission_min),
        "slippage": float(slippage),
        "max_participation": float(max_participation),
        "pit_tax": bool(pit_tax),
        "tax_multiplier": float(tax_multiplier),
        "valuation_basis": valuation_basis,
    }
    (bundle_dir / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False), encoding="utf-8"
    )
    arrays = {
        "open": np.asarray(panel["open"], dtype=np.float64),
        "high": np.asarray(panel["high"], dtype=np.float64),
        "low": np.asarray(panel["low"], dtype=np.float64),
        "close": np.asarray(panel["close"], dtype=np.float64),
        "volume": np.asarray(panel["volume"], dtype=np.float64),
        "upper_limit": np.asarray(panel["upper_limit"], dtype=np.float64),
        "lower_limit": np.asarray(panel["lower_limit"], dtype=np.float64),
        "is_suspended": np.asarray(panel["is_suspended"], dtype=bool),
        "has_quote": np.asarray(panel["has_quote"], dtype=bool),
        "split": np.asarray(panel["split"], dtype=np.float64),
        "cash_dividend": np.asarray(panel["cash_dividend"], dtype=np.float64),
        "delist": np.asarray(panel["delist"], dtype=bool),
        **extra_arrays,
    }
    np.savez(bundle_dir / "arrays.npz", **arrays)


def _run_rqalpha_subprocess(
    bundle_dir: Path, output_dir: Path, rqalpha_python: Path
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    proc = subprocess.run(
        [
            str(rqalpha_python),
            str(BRIDGE_SCRIPT),
            "--bundle",
            str(bundle_dir),
            "--output",
            str(output_dir),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"RQAlpha 桥接进程失败 (exit={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout[-2000:]}\nSTDERR:\n{proc.stderr[-2000:]}"
        )
    with np.load(output_dir / "rqalpha_result.npz", allow_pickle=False) as z:
        arrs = {k: z[k] for k in z.files}
    events = json.loads(
        (output_dir / "rqalpha_events.json").read_text(encoding="utf-8")
    )
    return arrs, events


def _compare_results(
    *,
    name: str,
    mode: str,
    exec_price: str,
    panel,
    pbt_res: bt.Result,
    rq_arrs: dict[str, np.ndarray],
    rq_events: dict[str, Any],
    initial_cash: float,
) -> ReconcileReport:
    dates = [str(d) for d in np.asarray(panel.dates)]
    symbols = [str(s) for s in np.asarray(panel.symbols)]
    split = np.asarray(panel["split"], dtype=np.float64)
    div = np.asarray(panel["cash_dividend"], dtype=np.float64)

    pbt_nav = np.asarray(pbt_res.nav, dtype=np.float64)
    rq_nav = np.asarray(rq_arrs["nav"], dtype=np.float64)
    nav_diff = pbt_nav - rq_nav
    max_idx = int(np.argmax(np.abs(nav_diff)))
    max_abs_nav_diff = float(np.abs(nav_diff[max_idx]))
    max_abs_nav_diff_bps = max_abs_nav_diff * 1e4
    final_diff_bps = float((pbt_nav[-1] - rq_nav[-1]) * 1e4)

    cash_diff = np.asarray(pbt_res.cash, dtype=np.float64) - np.asarray(
        rq_arrs["cash"], dtype=np.float64
    )
    max_abs_cash_diff = float(np.max(np.abs(cash_diff)))

    pbt_pos = np.asarray(pbt_res.positions, dtype=np.float64)
    rq_pos = np.asarray(rq_arrs["positions"], dtype=np.float64)
    pos_diff = pbt_pos - rq_pos
    max_abs_pos_diff = float(np.max(np.abs(pos_diff)))

    # 成交匹配统计（按 (day, col, qty) 多重集匹配）
    pbt_tr_list = list(pbt_res.trades or [])
    rq_tr_list = list(rq_events["trades"])
    rq_bag: dict[tuple[int, int, int], int] = {}
    for tr in rq_tr_list:
        key = (int(tr["day"]), int(tr["col"]), int(tr["qty"]))
        rq_bag[key] = rq_bag.get(key, 0) + 1
    matched = 0
    unmatched_pbt = []
    for tr in pbt_tr_list:
        key = (int(tr.day), int(tr.col), int(round(tr.qty)))
        if rq_bag.get(key, 0) > 0:
            rq_bag[key] -= 1
            matched += 1
        elif len(unmatched_pbt) < 10:
            unmatched_pbt.append(
                {
                    "date": dates[int(tr.day)],
                    "symbol": symbols[int(tr.col)],
                    "qty": float(tr.qty),
                    "price": float(tr.price),
                }
            )

    pbt_comm = float(np.sum(pbt_res.commission))
    rq_comm = float(sum(t["commission"] for t in rq_tr_list))
    pbt_tax = float(np.sum(pbt_res.tax))
    rq_tax = float(sum(t["tax"] for t in rq_tr_list))
    pbt_other = float(np.sum(pbt_res.other_fee))
    pbt_slip = float(np.sum(pbt_res.slippage_cost))

    # 统计实际持仓撞上的分红、拆股以及非整数拆股取整事件
    held_prev = np.vstack([np.zeros((1, pbt_pos.shape[1])), pbt_pos[:-1]])
    div_hits = int(np.sum((held_prev > 0) & np.isfinite(div) & (div > 0.0)))
    split_mask = (held_prev > 0) & np.isfinite(split) & (split != 1.0) & (split > 0.0)
    split_hits = int(np.sum(split_mask))
    split_round_hits = 0
    for d_i, c_i in np.argwhere(split_mask):
        scaled = held_prev[d_i, c_i] * split[d_i, c_i]
        if abs(scaled - round(scaled)) > 1e-6:
            split_round_hits += 1

    # 首次出现 > 1e-5 净值偏差或持仓偏差的日期定位
    first_div_day = None
    first_div_detail = None
    for i in range(len(dates)):
        if abs(nav_diff[i]) > 1e-5 or np.max(np.abs(pos_diff[i])) > 1e-4:
            first_div_day = dates[i]
            bad_cols = np.flatnonzero(np.abs(pos_diff[i]) > 1e-4)
            sample = [
                f"{symbols[c]}(pbt={pbt_pos[i, c]:.2f},rq={rq_pos[i, c]:.2f})"
                for c in bad_cols[:4]
            ]
            first_div_detail = (
                f"nav_diff={nav_diff[i] * 1e4:+.3f}bps, cash_diff={cash_diff[i]:+.2f}, "
                f"pos_diff={', '.join(sample) if sample else '0'}"
            )
            break

    reject_reasons: dict[str, int] = {}
    for r in rq_events["rejects"]:
        msg = r.get("message") or r.get("status") or "unknown"
        bucket = (
            "limit_up_or_down"
            if "limit" in msg.lower()
            else "suspended_or_no_data"
            if "suspend" in msg.lower()
            or "missing" in msg.lower()
            or "no volume" in msg.lower()
            else "insufficient_cash"
            if "money" in msg.lower() or "cash" in msg.lower()
            else "t1_sellable"
            if "sellable" in msg.lower() or "not enough stock" in msg.lower()
            else msg[:60]
        )
        reject_reasons[bucket] = reject_reasons.get(bucket, 0) + 1

    attribution = {
        "other_fee_bps": pbt_other / initial_cash * 1e4,
        "commission_diff_bps": (pbt_comm - rq_comm) / initial_cash * 1e4,
        "tax_diff_bps": (pbt_tax - rq_tax) / initial_cash * 1e4,
        "pbt_blocked_buy": int(pbt_res.diagnostics.get("blocked_buy", 0)),
        "pbt_blocked_sell": int(pbt_res.diagnostics.get("blocked_sell", 0)),
        "pbt_carry_trade": int(pbt_res.diagnostics.get("carry_trade", 0)),
        "pbt_cash_scaled": int(pbt_res.diagnostics.get("cash_scaled", 0)),
        "rq_reject_buckets": reject_reasons,
        "unmatched_pbt_sample": unmatched_pbt[:5],
    }

    return ReconcileReport(
        name=name,
        mode=mode,
        exec_price=exec_price,
        start_date=dates[0],
        end_date=dates[-1],
        n_days=len(dates),
        n_symbols=len(symbols),
        panelbt_final_nav=float(pbt_nav[-1]),
        rqalpha_final_nav=float(rq_nav[-1]),
        final_nav_diff_bps=final_diff_bps,
        max_abs_nav_diff=max_abs_nav_diff,
        max_abs_nav_diff_bps=max_abs_nav_diff_bps,
        max_abs_cash_diff=max_abs_cash_diff,
        max_abs_pos_diff=max_abs_pos_diff,
        panelbt_trades=len(pbt_tr_list),
        rqalpha_trades=len(rq_tr_list),
        matched_trades=matched,
        panelbt_commission=pbt_comm,
        rqalpha_commission=rq_comm,
        panelbt_tax=pbt_tax,
        rqalpha_tax=rq_tax,
        panelbt_other_fee=pbt_other,
        panelbt_slippage=pbt_slip,
        dividend_events=div_hits,
        split_events=split_hits,
        split_rounding_events=split_round_hits,
        rqalpha_rejects=len(rq_events["rejects"]),
        first_divergence_day=first_div_day,
        first_divergence_detail=first_div_detail,
        attribution=attribution,
    )


def reconcile_orders(
    panel,
    board_arr: np.ndarray,
    targets: bt.Targets,
    *,
    name: str = "exact_orders",
    exec_price: str = "open",
    initial_cash: float = 1e7,
    commission_rate: float = 2.5e-4,
    commission_min: float = 5.0,
    include_transfer_fee: bool = False,
    slippage: float = 0.0,
    dividend_tax_rate: float = 0.0,
    carry_blocked: bool = False,
    rqalpha_python: str | Path | None = None,
) -> ReconcileReport:
    """用 panelbt 跑出成交单，再把逐笔成交股数原样喂给 RQAlpha 重放，检验账务与公司行为精确对齐。"""
    rq_py = find_rqalpha_python(rqalpha_python)
    dates_iso = iso_dates(panel.dates)
    fee_rate = 1e-5 if include_transfer_fee else 0.0
    costs = ASHARE.costs(
        dates_iso,
        commission_rate=commission_rate,
        commission_min=commission_min,
        fee_rate_buy=fee_rate,
        fee_rate_sell=fee_rate,
        slippage=slippage,
    )
    cfg = ASHARE.config(
        board=board_arr,
        initial_cash=initial_cash,
        carry_blocked=carry_blocked,
        dividend_tax_rate=dividend_tax_rate,
        record_trades=True,
    )
    mkt = bt.Market(**market_inputs(panel, exec=exec_price), validate=True)
    pbt_res = bt.run(mkt, targets, costs, cfg)

    tr_list = list(pbt_res.trades or [])
    extra = {
        "order_days": np.array([int(x.day) for x in tr_list], dtype=np.int64),
        "order_cols": np.array([int(x.col) for x in tr_list], dtype=np.int64),
        "order_qtys": np.array([float(x.qty) for x in tr_list], dtype=np.float64),
    }

    with tempfile.TemporaryDirectory(prefix="ashare-recon-") as tmp:
        tmp_dir = Path(tmp)
        _export_bundle(
            tmp_dir / "bundle",
            panel,
            board_arr,
            mode="exact_orders",
            exec_price=exec_price,
            initial_cash=initial_cash,
            commission_rate=commission_rate,
            commission_min=commission_min,
            slippage=slippage,
            max_participation=0.0,
            pit_tax=True,
            tax_multiplier=1.0,
            extra_arrays=extra,
        )
        rq_arrs, rq_events = _run_rqalpha_subprocess(
            tmp_dir / "bundle", tmp_dir / "out", rq_py
        )

    return _compare_results(
        name=name,
        mode="exact_orders",
        exec_price=exec_price,
        panel=panel,
        pbt_res=pbt_res,
        rq_arrs=rq_arrs,
        rq_events=rq_events,
        initial_cash=initial_cash,
    )


def reconcile_weights(
    panel,
    board_arr: np.ndarray,
    targets: bt.Targets,
    *,
    name: str = "target_weights",
    exec_price: str = "open",
    initial_cash: float = 1e7,
    commission_rate: float = 2.5e-4,
    commission_min: float = 5.0,
    include_transfer_fee: bool = True,
    slippage: float = 0.0,
    max_participation: float = 0.0,
    dividend_tax_rate: float = 0.0,
    carry_blocked: bool = True,
    valuation_basis: str = "exec",
    rqalpha_python: str | Path | None = None,
) -> ReconcileReport:
    """同一目标权重矩阵交给 panelbt 与 RQAlpha 各自独立执行，全面对比净值、成交并做差异归因。"""
    rq_py = find_rqalpha_python(rqalpha_python)
    dates_iso = iso_dates(panel.dates)
    fee_rate = 1e-5 if include_transfer_fee else 0.0
    costs = ASHARE.costs(
        dates_iso,
        commission_rate=commission_rate,
        commission_min=commission_min,
        fee_rate_buy=fee_rate,
        fee_rate_sell=fee_rate,
        slippage=slippage,
    )
    cfg = ASHARE.config(
        board=board_arr,
        initial_cash=initial_cash,
        max_participation=max_participation,
        carry_blocked=carry_blocked,
        dividend_tax_rate=dividend_tax_rate,
        record_trades=True,
    )
    mkt = bt.Market(**market_inputs(panel, exec=exec_price), validate=True)
    pbt_res = bt.run(mkt, targets, costs, cfg)

    extra = {
        "target_days": np.asarray(targets.days, dtype=np.int64),
        "target_indptr": np.asarray(targets.indptr, dtype=np.int64),
        "target_cols": np.asarray(targets.cols, dtype=np.int64),
        "target_weights": np.asarray(targets.weights, dtype=np.float64),
    }

    with tempfile.TemporaryDirectory(prefix="ashare-recon-") as tmp:
        tmp_dir = Path(tmp)
        _export_bundle(
            tmp_dir / "bundle",
            panel,
            board_arr,
            mode="target_weights",
            exec_price=exec_price,
            initial_cash=initial_cash,
            commission_rate=commission_rate,
            commission_min=commission_min,
            slippage=slippage,
            max_participation=max_participation,
            pit_tax=True,
            tax_multiplier=1.0,
            valuation_basis=valuation_basis,
            extra_arrays=extra,
        )
        rq_arrs, rq_events = _run_rqalpha_subprocess(
            tmp_dir / "bundle", tmp_dir / "out", rq_py
        )

    return _compare_results(
        name=name,
        mode="target_weights",
        exec_price=exec_price,
        panel=panel,
        pbt_res=pbt_res,
        rq_arrs=rq_arrs,
        rq_events=rq_events,
        initial_cash=initial_cash,
    )
