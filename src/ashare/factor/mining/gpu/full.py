"""Alpha 样本内全量 GPU 回测。所有候选走真实受限权重账本，禁止提前淘汰。"""

from __future__ import annotations

import hashlib
from itertools import batched, product

import numpy as np

from ...groupbt import api as groupbt_api
from .full_metrics import _CORRELATION, _OPEN, KEYS, Statistics
from .full_signals import _MEAN_CMP, _PAIR, FullSignals
from .key_windows import _WINDOW
from .ledger import LEDGER_ID, WeightLedger
from .order_keys import _AMOUNT, _ARITH

_FULL_ID = hashlib.sha256(
    "".join((_OPEN, _CORRELATION, _MEAN_CMP, _PAIR, _WINDOW, _AMOUNT, _ARITH)).encode()
).hexdigest()[:16]


def _value(x):
    return float(x) if np.isfinite(x) else None


def _permissions(cut, first, trade_at):
    if trade_at == "open":
        buy, sell = cut["can_buy_open"], cut["can_sell_open"]
    else:
        buy, sell = groupbt_api.close_masks(cut)
    return np.asarray(buy[first + 1 : -1], np.uint8) | (
        np.asarray(sell[first + 1 : -1], np.uint8) << 1
    )


class FullSweep(FullSignals):
    """复用 GPU 表达式图和共享行情。交易限制不对称，正负信号须独立记账。"""

    def __init__(
        self,
        cut,
        first,
        grid,
        *,
        trade_at="open",
        sub_universes=True,
        eval_start=0,
        backend=None,
    ):
        self.grid = grid
        self.universes = list(dict.fromkeys(r["universe"] for r in grid))
        self.neuts = list(dict.fromkeys(r["neutralize"] for r in grid))
        self.configs = list(dict.fromkeys((r["decay"], r["rebalance"]) for r in grid))
        expected = [
            (u, n, d, r)
            for u, n, (d, r) in product(self.universes, self.neuts, self.configs)
        ]
        if not grid or expected != [
            (r["universe"], r["neutralize"], r["decay"], r["rebalance"]) for r in grid
        ]:
            raise ValueError("全量 GPU 要求唯一且按池、中性化和账本配置排序的完整网格")
        super().__init__(
            cut,
            first,
            self.universes,
            self.neuts,
            trade_at=trade_at,
            sub_universes=sub_universes,
            eval_start=eval_start,
            backend=backend,
        )
        if self.market.r_exec_overflow:
            raise ValueError("成交收益超出 GPU 安全范围")
        mx, s = self.mx, self.stream
        perm = mx.array(_permissions(cut, first, trade_at))
        self.inputs = {}
        for key, info in self.market.pools.items():
            m = info["n_active"]
            if not m:
                continue
            flags = mx.take(perm, info["cols"], axis=1, stream=s)
            ret = mx.contiguous(info["r_exec"][:, :m], stream=s)
            mask = info["mask"][:-2]
            self.inputs[key] = (ret, flags, mask, info["cols"])
            self.backend.evaluate(*self.inputs[key])
        self.stats = Statistics(self.backend, cut.dates[first + 1 : -1], self.configs)
        self.ledger = WeightLedger(self.backend)

    def _book(self, key, scores, *, sub):
        mx, s = self.mx, self.stream
        b, t, _ = scores.shape
        if key not in self.inputs:
            shape = (b, len(self.configs))
            live = mx.full((*shape, t), np.nan, stream=s)
            empty = mx.full(shape, np.nan, stream=s)
            values = (
                empty
                if sub
                else mx.stack(
                    [empty] * 6 + [mx.zeros(shape, stream=s)] * 2, axis=-1, stream=s
                )
            )
            return values, live, live
        ret, perm, mask, cols = self.inputs[key]
        if self.suite is None:
            raise ValueError("全量 GPU 需要融合回测内核")
        weights = self.suite.normalize_pool(scores, cols, mask)
        start = self.stats.start(scores, mask, perm, cols)
        daily, _ = self.ledger.run(weights, ret, perm, self.configs, first=self.first)
        return self.stats.compute(daily, start, sub=sub)

    def _score(self, batch):
        mx, s = self.mx, self.stream
        signals, flags = zip(*batch, strict=True)
        risk = mx.stack([self._combine_flags(f) for f in flags], stream=s)
        neutral = [self.market.neutralize_all(v, self.neuts) for v in signals]
        scores = mx.stack([x[n][:-2] for x in neutral for n in self.neuts], stream=s)
        last = mx.stack([mx.isfinite(v[-1], stream=s) for v in signals], stream=s)
        books = {}
        cover = {}
        for u in self.universes:
            ps = self.market.pool_start_for[u]
            info = self.market.pools[u, ps]
            cover[u] = mx.sum(last & info["last_mask"], axis=-1, stream=s) / max(
                1, info["last_count"]
            )
            for name in (u, *self.market.sub_names[u]):
                key = (name, ps)
                if key not in books:
                    books[key] = self._book(
                        key,
                        scores,
                        sub=name not in self.universes
                        or key != (name, self.market.pool_start_for.get(name)),
                    )
        return risk, books, cover

    def run_full(self, variants, candidates, *, audit=None):
        """返回原顺序的全部配置和 GPU 日收益。audit 仅供逐日差分测试。"""
        if not variants or len(variants) * len(self.grid) != len(candidates):
            raise ValueError("全量 GPU 配置数量不匹配")
        mx, s = self.mx, self.stream
        bsize = min(
            8,
            max(
                1,
                self.memory_limit
                // max(
                    1, 4 * self.market.t_is * self.market.n_cols * 12 * len(self.neuts)
                ),
            ),
        )
        offset = 0
        blocks = []
        for batch in batched(self._signals(variants), bsize, strict=False):
            risk, books, cover = self._score(batch)
            self.backend.evaluate(
                risk, *cover.values(), *(a for v in books.values() for a in v)
            )
            if np.asarray(risk).any():
                i = offset + int(np.flatnonzero(np.asarray(risk))[0])
                raise ValueError(
                    f"第 {i + 1} 条表达式超出 float32 安全范围，请改用 CPU"
                )
            raw = {key: np.asarray(v[0]) for key, v in books.items()}
            coverage = {u: np.asarray(v) for u, v in cover.items()}
            pnl = {}
            for u in self.universes:
                ps = self.market.pool_start_for[u]
                pnl[u] = books[u, ps][1].reshape(
                    len(batch), len(self.neuts), len(self.configs), -1
                )
            blocks.append(
                mx.stack(list(pnl.values()), axis=1, stream=s).reshape(
                    -1, self.market.t_live
                )
            )
            for i in range(len(batch)):
                idx = (offset + i) * len(self.grid)
                for u in self.universes:
                    ps = self.market.pool_start_for[u]
                    names = (u, *self.market.sub_names[u])
                    cov = (
                        _value(coverage[u][i])
                        if self.market.pools[u, ps]["last_count"]
                        else None
                    )
                    for j in range(len(self.neuts)):
                        z = i * len(self.neuts) + j
                        for k in range(len(self.configs)):
                            r = candidates[idx]
                            v = raw[u, ps][z, k]
                            vals = dict(zip(KEYS, map(_value, v), strict=True))
                            for name in ("n_years", "pos_years"):
                                vals[name] = int(vals[name])
                            subs = []
                            for sub in names[1:]:
                                submetric = raw[sub, ps]
                                sh = (
                                    submetric[z, k]
                                    if submetric.ndim == 2
                                    else submetric[z, k, 1]
                                )
                                subs.append(_value(sh))
                            vals.update(
                                coverage=cov,
                                sub_sharpe=min(subs)
                                if subs and None not in subs
                                else None,
                            )
                            r["is"] = vals
                            if audit is not None:
                                audit(
                                    idx,
                                    r,
                                    [
                                        tuple(
                                            np.asarray(arr)[z, k]
                                            for arr in books[name, ps][1:]
                                        )
                                        for name in names
                                    ],
                                )
                            idx += 1
            offset += len(batch)
        if offset * len(self.grid) != len(candidates):
            raise ValueError("全量 GPU 配置数量不匹配")
        all_pnl = mx.concatenate(blocks, axis=0, stream=s)
        self.backend.evaluate(all_pnl)
        return all_pnl

    def select(self, candidates, pnl, passed, *, top, max_corr):
        """门槛后稳定排序，在设备上仅计算已入选行需要的共同窗口相关性。"""
        ids = sorted(passed, key=lambda i: -candidates[i]["is"]["sharpe"])
        if not ids:
            return []
        if max_corr is None:
            ids = ids[:top]
        positions = np.asarray(ids, dtype=np.int32)
        blocked = np.zeros(len(ids), bool)
        maximum = np.full(len(ids), np.nan)
        selected = []
        for i, key in enumerate(ids):
            if blocked[i]:
                continue
            entry = candidates[key]
            entry["max_self_corr"] = _value(maximum[i])
            selected.append(entry)
            if len(selected) == top or i == len(ids) - 1:
                break
            later = np.flatnonzero(~blocked[i + 1 :]) + i + 1
            if not len(later):
                break
            c = self.stats.correlations(pnl, key, positions[later])
            maximum[later] = np.fmax(maximum[later], c)
            if max_corr is not None:
                blocked[later] = ~np.isfinite(c) | (c > max_corr)
        return selected

    def summary(self, count, elapsed):
        return dict(
            mode="full",
            device=self.device,
            kernel=f"{self.kernel_id}+{LEDGER_ID}+{_FULL_ID}",
            order_keys="uint64",
            precision="float32",
            gpu_backtested=count,
            cpu_rechecked=0,
            timing=dict(total=elapsed),
            peak_memory_bytes=int(self.mx.get_peak_memory()),
        )
