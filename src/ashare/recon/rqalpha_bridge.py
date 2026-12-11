"""RQAlpha 独立隔离进程桥接器（运行在含 rqalpha 的 Python 环境中，不 import ashare）。

直接把 AShare 导出的本地面板 `.npz` + `.json` 注入为 RQAlpha 的 `AbstractDataSource`，
无需下载米筐数据包，确保两边使用逐格完全相同的真实行情、涨跌停、停牌、分红、送转与退市数据。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def to_rq_symbol(symbol: str) -> str:
    if symbol.endswith(".SH"):
        return symbol[:-3] + ".XSHG"
    if symbol.endswith(".SZ"):
        return symbol[:-3] + ".XSHE"
    if symbol.endswith(".BJ"):
        return symbol[:-3] + ".BJSE"
    return symbol


def _board_spec(board: int, symbol: str) -> tuple[str, int]:
    """Board 枚举 -> RQAlpha (board_type, round_lot_dict_value)。"""
    # Board: 0=MAIN, 1=CHINEXT, 2=STAR, 3=BSE
    if board == 2:
        return "KSH", 200
    if board == 3:
        return "BJS", 100
    if board == 1:
        return "GEM", 100
    return "MainBoard", 100


def _exchange_code(symbol: str) -> str:
    if symbol.endswith(".SH"):
        return "XSHG"
    if symbol.endswith(".SZ"):
        return "XSHE"
    if symbol.endswith(".BJ"):
        return "BJSE"
    return "XSHG"


def _fmt_date(yyyymmdd: str) -> str:
    return f"{yyyymmdd[:4]}-{yyyymmdd[4:6]}-{yyyymmdd[6:8]}"


def run_bridge(bundle_dir: Path, output_dir: Path) -> None:
    here = Path(__file__).resolve().parent
    sys.path = [p for p in sys.path if p and Path(p).resolve() != here]
    import rqalpha.main as rq_main
    from rqalpha import run_func
    from rqalpha.apis import order_shares
    from rqalpha.const import SIDE, TRADING_CALENDAR_TYPE
    from rqalpha.core.events import EVENT
    from rqalpha.interface import AbstractDataSource, ExchangeRate
    from rqalpha.model.instrument import Instrument

    meta = json.loads((bundle_dir / "meta.json").read_text(encoding="utf-8"))
    arrays = np.load(bundle_dir / "arrays.npz", allow_pickle=False)

    dates_str: list[str] = list(meta["dates"])
    symbols: list[str] = list(meta["symbols"])
    boards: list[int] = [int(x) for x in meta["boards"]]
    t_len = len(dates_str)
    n_len = len(symbols)
    rq_symbols = [to_rq_symbol(s) for s in symbols]
    col_of_rq = {rq: idx for idx, rq in enumerate(rq_symbols)}

    open_p = np.asarray(arrays["open"], dtype=np.float64)
    high_p = np.asarray(arrays["high"], dtype=np.float64)
    low_p = np.asarray(arrays["low"], dtype=np.float64)
    close_p = np.asarray(arrays["close"], dtype=np.float64)
    volume_p = np.asarray(arrays["volume"], dtype=np.float64)
    upper_p = np.asarray(arrays["upper_limit"], dtype=np.float64)
    lower_p = np.asarray(arrays["lower_limit"], dtype=np.float64)
    susp_p = np.asarray(arrays["is_suspended"], dtype=bool)
    quote_p = np.asarray(arrays["has_quote"], dtype=bool)
    split_p = np.asarray(arrays["split"], dtype=np.float64)
    div_p = np.asarray(arrays["cash_dividend"], dtype=np.float64)
    delist_p = np.asarray(arrays["delist"], dtype=bool)

    date_index = pd.DatetimeIndex([pd.Timestamp(_fmt_date(d)) for d in dates_str])
    date_ints_u8 = np.array([int(d) * 1_000_000 for d in dates_str], dtype=np.uint64)
    date_ints_u4 = np.array([int(d) for d in dates_str], dtype=np.uint32)
    day_of_str = {d: i for i, d in enumerate(dates_str)}

    bar_dtype = np.dtype(
        [
            ("datetime", np.uint64),
            ("open", "<f8"),
            ("close", "<f8"),
            ("high", "<f8"),
            ("low", "<f8"),
            ("last", "<f8"),
            ("volume", "<f8"),
            ("total_turnover", "<f8"),
            ("limit_up", "<f8"),
            ("limit_down", "<f8"),
        ]
    )
    div_dtype = np.dtype(
        [
            ("book_closure_date", "<u4"),
            ("ex_dividend_date", "<u4"),
            ("payable_date", "<u4"),
            ("dividend_cash_before_tax", "<f8"),
            ("round_lot", "<f8"),
        ]
    )
    split_dtype = np.dtype([("ex_date", "<u8"), ("split_factor", "<f8")])

    # 预先按证券构建结构体数组、停牌表、分红表与拆股表。
    instruments: dict[str, Instrument] = {}
    bars_by_id: dict[str, np.ndarray] = {}
    susp_by_id: dict[str, np.ndarray] = {}
    div_by_id: dict[str, np.ndarray | None] = {}
    split_by_id: dict[str, np.ndarray | None] = {}

    for j, (sym, rq_sym, brd) in enumerate(
        zip(symbols, rq_symbols, boards, strict=True)
    ):
        board_type, round_lot = _board_spec(brd, sym)
        valid_close = np.isfinite(close_p[:, j])
        first_day = int(np.argmax(valid_close)) if valid_close.any() else 0
        listed_date = _fmt_date(dates_str[first_day])
        delist_days = np.flatnonzero(delist_p[:, j])
        delisted_date = (
            _fmt_date(dates_str[int(delist_days[0])])
            if delist_days.size > 0
            else "2999-12-31"
        )
        instruments[rq_sym] = Instrument(
            {
                "order_book_id": rq_sym,
                "symbol": sym,
                "round_lot": round_lot,
                "listed_date": listed_date,
                "de_listed_date": delisted_date,
                "type": "CS",
                "exchange": _exchange_code(sym),
                "board_type": board_type,
                "status": "Active",
            }
        )

        # 构造未复权日线：停牌/无行情日沿用最近有效收盘价，避免 RQAlpha 估值读到 NaN。
        arr = np.zeros(t_len, dtype=bar_dtype)
        arr["datetime"] = date_ints_u8
        c_col = close_p[:, j].copy()
        last_valid = np.nan
        for i in range(t_len):
            if np.isfinite(c_col[i]):
                last_valid = c_col[i]
            elif np.isfinite(last_valid):
                c_col[i] = last_valid
        o_col = np.where(np.isfinite(open_p[:, j]), open_p[:, j], c_col)
        h_col = np.where(np.isfinite(high_p[:, j]), high_p[:, j], c_col)
        l_col = np.where(np.isfinite(low_p[:, j]), low_p[:, j], c_col)
        v_col = np.where(np.isfinite(volume_p[:, j]), volume_p[:, j], 0.0)
        up_col = np.where(np.isfinite(upper_p[:, j]), upper_p[:, j], 0.0)
        dn_col = np.where(np.isfinite(lower_p[:, j]), lower_p[:, j], 0.0)

        arr["open"] = np.nan_to_num(o_col, nan=0.0)
        arr["close"] = np.nan_to_num(c_col, nan=0.0)
        arr["high"] = np.nan_to_num(h_col, nan=0.0)
        arr["low"] = np.nan_to_num(l_col, nan=0.0)
        # open_auction 阶段 PartialBarObject.last 读取 "last" 字段 -> 等于当日开盘价。
        arr["last"] = arr["open"]
        arr["volume"] = v_col
        arr["total_turnover"] = arr["close"] * v_col
        arr["limit_up"] = up_col
        arr["limit_down"] = dn_col
        bars_by_id[rq_sym] = arr
        susp_by_id[rq_sym] = (
            susp_p[:, j] | (~quote_p[:, j]) | (~np.isfinite(open_p[:, j]))
        )

        div_days = np.flatnonzero(np.isfinite(div_p[:, j]) & (div_p[:, j] > 0.0))
        if div_days.size > 0:
            d_arr = np.zeros(div_days.size, dtype=div_dtype)
            for idx_d, d_row in enumerate(div_days):
                ex_int = int(date_ints_u4[d_row])
                bc_int = int(date_ints_u4[max(0, int(d_row) - 1)])
                d_arr[idx_d] = (bc_int, ex_int, ex_int, float(div_p[d_row, j]), 1.0)
            div_by_id[rq_sym] = d_arr
        else:
            div_by_id[rq_sym] = None

        sp_days = np.flatnonzero(
            np.isfinite(split_p[:, j]) & (split_p[:, j] != 1.0) & (split_p[:, j] > 0.0)
        )
        if sp_days.size > 0:
            s_arr = np.zeros(sp_days.size, dtype=split_dtype)
            for idx_s, s_row in enumerate(sp_days):
                s_arr[idx_s] = (int(date_ints_u8[s_row]), float(split_p[s_row, j]))
            split_by_id[rq_sym] = s_arr
        else:
            split_by_id[rq_sym] = None

    class ASharePanelDataSource(AbstractDataSource):
        def get_instruments(self, id_or_syms=None, types=None):
            vals = list(instruments.values())
            if id_or_syms is not None:
                wanted = set(id_or_syms)
                vals = [
                    v for v in vals if v.order_book_id in wanted or v.symbol in wanted
                ]
            if types is not None:
                wanted_t = set(types)
                vals = [v for v in vals if v.type in wanted_t]
            return vals

        def get_trading_calendars(self):
            return {TRADING_CALENDAR_TYPE.CN_STOCK: date_index}

        def available_data_range(self, frequency):
            return date_index[0].date(), date_index[-1].date()

        def _row_idx(self, dt_val) -> int:
            di = (
                dt_val.year * 10_000_000_000
                + dt_val.month * 100_000_000
                + dt_val.day * 1_000_000
            )
            pos = int(np.searchsorted(date_ints_u8, di))
            if pos < t_len and date_ints_u8[pos] == di:
                return pos
            return -1

        def get_bar(self, instrument, dt_val, frequency):
            pos = self._row_idx(dt_val)
            if pos < 0:
                return None
            bars = bars_by_id.get(instrument.order_book_id)
            return None if bars is None else bars[pos]

        def get_open_auction_bar(self, instrument, dt_val):
            return self.get_bar(instrument, dt_val, "1d")

        def get_open_auction_volume(self, instrument, dt_val):
            b = self.get_bar(instrument, dt_val, "1d")
            return float(b["volume"]) if b is not None else 0.0

        def history_bars(
            self,
            instrument,
            bar_count,
            frequency,
            fields,
            dt_val,
            skip_suspended=True,
            include_now=False,
            adjust_type="pre",
            adjust_orig=None,
        ):
            bars = bars_by_id.get(instrument.order_book_id)
            if bars is None:
                return None
            di = (
                dt_val.year * 10_000_000_000
                + dt_val.month * 100_000_000
                + dt_val.day * 1_000_000
            )
            pos = int(np.searchsorted(date_ints_u8, di, side="right"))
            start = 0 if bar_count is None else max(0, pos - bar_count)
            arr = bars[start:pos]
            return arr[fields] if fields is not None else arr

        def get_dividend(self, instrument):
            return div_by_id.get(instrument.order_book_id)

        def get_split(self, instrument):
            return split_by_id.get(instrument.order_book_id)

        def is_suspended(self, order_book_id, dates):
            mask = susp_by_id.get(order_book_id)
            if mask is None:
                return [True] * len(dates)
            out = []
            for d in dates:
                key = f"{d.year:04d}{d.month:02d}{d.day:02d}"
                pos = day_of_str.get(key)
                out.append(True if pos is None else bool(mask[pos]))
            return out

        def is_st_stock(self, order_book_id, dates):
            return [False] * len(dates)

        def get_yield_curve(self, start_date, end_date, tenor=None):
            return None

        def get_share_transformation(self, order_book_id):
            return None

        def get_exchange_rate(self, trading_date, local, settlement=None):
            return ExchangeRate(1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0)

        def current_snapshot(self, instrument, frequency, dt_val):
            return None

        def get_futures_trading_parameters(self, instrument, dt_val):
            return None

        def get_settle_price(self, instrument, date):
            return np.nan

        def get_trading_minutes_for(self, instrument, trading_dt):
            return []

        def history_ticks(self, instrument, count, dt_val):
            return None

        def get_merge_ticks(self, order_book_id_list, trading_date, last_dt=None):
            return None

        def get_algo_bar(self, id_or_ins, start_min, end_min, dt_val):
            return None

    mode: str = meta["mode"]
    exec_mode: str = meta["exec_price"]
    initial_cash = float(meta["initial_cash"])
    commission_rate = float(meta["commission_rate"])
    commission_min = float(meta["commission_min"])
    slippage = float(meta["slippage"])
    max_participation = float(meta["max_participation"])
    pit_tax = bool(meta["pit_tax"])
    tax_multiplier = float(meta["tax_multiplier"])
    valuation_basis = str(meta.get("valuation_basis", "exec"))

    # 准备指令表：exact_orders 或 target_weights
    orders_by_day: dict[int, list[tuple[int, int]]] = {}
    targets_by_day: dict[int, list[tuple[int, float]]] = {}
    if mode == "exact_orders":
        ord_days = arrays["order_days"]
        ord_cols = arrays["order_cols"]
        ord_qtys = arrays["order_qtys"]
        for d, c, q in zip(
            ord_days.tolist(), ord_cols.tolist(), ord_qtys.tolist(), strict=True
        ):
            orders_by_day.setdefault(int(d), []).append((int(c), int(round(q))))
    elif mode == "target_weights":
        t_days = arrays["target_days"].tolist()
        t_ptr = arrays["target_indptr"].tolist()
        t_cols = arrays["target_cols"].tolist()
        t_vals = arrays["target_weights"].tolist()
        for r_i, d in enumerate(t_days):
            a, b = t_ptr[r_i], t_ptr[r_i + 1]
            targets_by_day[int(d)] = [
                (int(t_cols[k]), float(t_vals[k])) for k in range(a, b)
            ]
    else:
        raise ValueError(f"unsupported mode: {mode}")

    # 捕获每日收盘持仓与拒单/撤单日志
    positions_mat = np.zeros((t_len, n_len), dtype=np.float64)
    rejects: list[dict] = []
    trades_out: list[dict] = []

    ds = ASharePanelDataSource()
    orig_start = rq_main.ModHandler.start_up

    def patched_start(self):
        self._env.set_data_source(ds)

        # 监听拒单、撤单与成交事件以供逐笔归因
        def on_order_issue(event):
            order = getattr(event, "order", None)
            if order is None:
                rejects.append(
                    {
                        "date": self._env.trading_dt.strftime("%Y%m%d"),
                        "col": -1,
                        "symbol": "",
                        "side": "",
                        "qty": 0,
                        "filled": 0,
                        "status": str(event.event_type),
                        "message": str(getattr(event, "message", "")),
                    }
                )
                return
            rejects.append(
                {
                    "date": self._env.trading_dt.strftime("%Y%m%d"),
                    "col": col_of_rq.get(order.order_book_id, -1),
                    "symbol": order.order_book_id,
                    "side": "BUY" if order.side == SIDE.BUY else "SELL",
                    "qty": int(order.quantity),
                    "filled": int(order.filled_quantity),
                    "status": str(order.status),
                    "message": str(getattr(order, "message", "")),
                }
            )

        def on_trade(event):
            tr = event.trade
            trades_out.append(
                {
                    "date": self._env.trading_dt.strftime("%Y%m%d"),
                    "day": day_of_str.get(self._env.trading_dt.strftime("%Y%m%d"), -1),
                    "col": col_of_rq.get(tr.order_book_id, -1),
                    "symbol": tr.order_book_id,
                    "side": "BUY" if tr.side == SIDE.BUY else "SELL",
                    "qty": int(tr.last_quantity)
                    if tr.side == SIDE.BUY
                    else -int(tr.last_quantity),
                    "price": float(tr.last_price),
                    "commission": float(tr.commission),
                    "tax": float(tr.tax),
                }
            )

        self._env.event_bus.add_listener(EVENT.ORDER_CREATION_REJECT, on_order_issue)
        self._env.event_bus.add_listener(EVENT.ORDER_UNSOLICITED_UPDATE, on_order_issue)
        self._env.event_bus.add_listener(EVENT.TRADE, on_trade)
        return orig_start(self)

    rq_main.ModHandler.start_up = patched_start

    def _round_lot_qty(col: int, target_shares: float, held_shares: int) -> int:
        delta = target_shares - held_shares
        if delta == 0:
            return 0
        brd = boards[col]
        min_q = 200 if brd == 2 else 100
        step = 1 if brd in (2, 3) else 100
        if delta < 0:
            sell_amt = -delta
            if target_shares <= 0 or sell_amt >= held_shares:
                return -held_shares
            if sell_amt < min_q:
                return 0
            q = int(sell_amt // step) * step
            return -min(q, held_shares)
        if delta < min_q:
            return 0
        return int(min_q + ((delta - min_q) // step) * step)

    def _execute_day(context, bar_dict):
        d_str = context.now.strftime("%Y%m%d")
        day_idx = day_of_str.get(d_str)
        if day_idx is None:
            return
        if mode == "exact_orders":
            day_orders = orders_by_day.get(day_idx)
            if not day_orders:
                return
            # 严格先卖后买，与 panelbt 保持一致
            sells = [(c, q) for c, q in day_orders if q < 0]
            buys = [(c, q) for c, q in day_orders if q > 0]
            for c, q in sells + buys:
                order_shares(rq_symbols[c], q)
            return

        if day_idx not in targets_by_day:
            return
        row_targets = dict(targets_by_day[day_idx])
        portfolio = context.portfolio
        held_cols = {}
        for rq_id, pos in portfolio.positions.items():
            if pos.quantity > 0:
                held_cols[col_of_rq[rq_id]] = int(pos.quantity)
        if valuation_basis == "exec":
            # 与 panelbt 一致：调仓前按当期成交价（open/close，缺失沿用最近收盘价）重估组合权益。
            mark_val = float(portfolio.cash)
            for c, qty in held_cols.items():
                px_m = float(
                    open_p[day_idx, c] if exec_mode == "open" else close_p[day_idx, c]
                )
                if not (np.isfinite(px_m) and px_m > 0.0):
                    px_m = float(bars_by_id[rq_symbols[c]][day_idx]["close"])
                mark_val += qty * px_m
            total_val = mark_val
        else:
            total_val = float(portfolio.total_value)
        all_cols = sorted(set(held_cols) | set(row_targets))
        sells = []
        buys = []
        for c in all_cols:
            w = row_targets.get(c, 0.0)
            held_q = held_cols.get(c, 0)
            px = float(
                open_p[day_idx, c] if exec_mode == "open" else close_p[day_idx, c]
            )
            if w <= 0.0:
                if held_q > 0:
                    sells.append((c, -held_q))
                continue
            if not (np.isfinite(px) and px > 0.0):
                continue
            tgt_shares = (w * total_val) / px
            dq = _round_lot_qty(c, tgt_shares, held_q)
            if dq < 0:
                sells.append((c, dq))
            elif dq > 0:
                buys.append((c, dq))
        for c, dq in sells:
            order_shares(rq_symbols[c], dq)
        for c, dq in buys:
            order_shares(rq_symbols[c], dq)

    def init(context):
        pass

    def open_auction(context, bar_dict):
        if exec_mode == "open":
            _execute_day(context, bar_dict)

    def handle_bar(context, bar_dict):
        if exec_mode == "close":
            _execute_day(context, bar_dict)

    def after_trading(context):
        d_str = context.now.strftime("%Y%m%d")
        day_idx = day_of_str.get(d_str)
        if day_idx is None:
            return
        for rq_id, pos in context.portfolio.positions.items():
            if pos.quantity != 0:
                positions_mat[day_idx, col_of_rq[rq_id]] = float(pos.quantity)

    config = {
        "base": {
            "start_date": _fmt_date(dates_str[0]),
            "end_date": _fmt_date(dates_str[-1]),
            "accounts": {"stock": initial_cash},
            "benchmark": None,
            "capital_gain_tax_rate": 0.0,
        },
        "mod": {
            "sys_analyser": {"enabled": True, "plot": False},
            "sys_simulation": {
                "matching_type": "current_bar",
                "slippage_model": "PriceRatioSlippage",
                "slippage": slippage,
                "volume_limit": max_participation > 0.0,
                "volume_percent": max_participation
                if max_participation > 0.0
                else 0.25,
                "price_limit": True,
                "inactive_limit": True,
            },
            "sys_transaction_cost": {
                "stock_min_commission": commission_min,
                "stock_commission_multiplier": commission_rate / 0.0008,
                "tax_multiplier": tax_multiplier,
                "pit_tax": pit_tax,
            },
            "sys_progress": {"enabled": False},
            "sys_accounts": {
                "stock_t1": True,
                "dividend_reinvestment": False,
                "auto_switch_order_value": False,
            },
        },
    }

    try:
        res = run_func(
            init=init,
            open_auction=open_auction,
            handle_bar=handle_bar,
            after_trading=after_trading,
            config=config,
        )
    finally:
        rq_main.ModHandler.start_up = orig_start

    pf = res["sys_analyser"]["portfolio"]
    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_dir / "rqalpha_result.npz",
        nav=pf["unit_net_value"].to_numpy(dtype=np.float64),
        cash=pf["cash"].to_numpy(dtype=np.float64),
        total_value=pf["total_value"].to_numpy(dtype=np.float64),
        positions=positions_mat,
    )
    (output_dir / "rqalpha_events.json").write_text(
        json.dumps({"trades": trades_out, "rejects": rejects}, ensure_ascii=False),
        encoding="utf-8",
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="RQAlpha isolated reconciliation bridge"
    )
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    run_bridge(args.bundle, args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
