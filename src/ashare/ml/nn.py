"""截面与时序深度学习因子融合模型：MLP、诱导锚点截面注意力（ISAB）与因果 GRU。

全部模型实现 ``ashare.ml.Model`` 协议（``fit`` / ``predict`` / ``save`` / ``load``），
按交易日分组优化截面 IC / RankIC / MSE 损失，无缝接入 ``walk_forward`` 与 ``Ensemble``。

后端支持 ``backend="auto" | "mlx" | "torch" | "numpy"``：
- ``auto`` 优先使用 MLX（Apple Silicon Metal / NVIDIA CUDA），其次 PyTorch，无 GPU 依赖时自动回退
  确定性纯 NumPy 精确反向传播（CI 与无 GPU 机器开箱即用）。
- 所有后端共用同一份权重结构与后端无关的 ``.npz`` 存档，可在 Metal/CUDA 训练、在 CPU 无缝加载预测。
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import rankdata

from .metrics import mean_rank_ic
from .models import Batch

VALID_LOSSES = ("ic", "rank_ic", "mse")
VALID_BACKENDS = ("auto", "mlx", "torch", "numpy")


def resolve_backend(requested: str = "auto") -> str:
    """解析神经网络计算后端。"""
    if requested not in VALID_BACKENDS:
        raise ValueError(f"backend 须为 {VALID_BACKENDS} 之一，收到 {requested!r}")
    if requested == "numpy":
        return "numpy"
    if requested in ("auto", "mlx"):
        try:
            import mlx.core as mx

            _ = mx.array([1.0], dtype=mx.float32)
            return "mlx"
        except Exception:
            if requested == "mlx":
                raise RuntimeError(
                    "请求了 backend='mlx'，但当前环境未安装或无法初始化 MLX；"
                    "请安装 --extra gpu 或使用 backend='auto'/'numpy'"
                ) from None
    if requested in ("auto", "torch"):
        try:
            import torch  # noqa: F401

            return "torch"
        except Exception:
            if requested == "torch":
                raise RuntimeError(
                    "请求了 backend='torch'，但当前环境未安装 PyTorch；"
                    "请安装 torch 或使用 backend='auto'/'numpy'"
                ) from None
    return "numpy"


def _clean_features(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    return np.clip(arr, -10.0, 10.0)


def _day_slices(day: np.ndarray) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """返回按交易日分组后的排列索引与每个交易日的起止切片。"""
    day = np.asarray(day, dtype=np.int64)
    n = len(day)
    if n == 0:
        return np.empty(0, dtype=np.int64), []
    if n == 1 or bool(np.all(day[:-1] <= day[1:])):
        order = np.arange(n, dtype=np.int64)
        sorted_days = day
    else:
        order = np.argsort(day, kind="stable")
        sorted_days = day[order]
    splits = np.flatnonzero(sorted_days[1:] != sorted_days[:-1]) + 1
    edges = np.concatenate(([0], splits, [n]))
    slices = [(int(edges[i]), int(edges[i + 1])) for i in range(len(edges) - 1)]
    return order, slices


def _prepare_targets(
    y: np.ndarray, slices: list[tuple[int, int]], loss: str
) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """清洗标签并在 rank_ic 模式下按交易日截面转为中心化秩；剔除样本不足或常数日。"""
    y_out = np.asarray(y, dtype=np.float32).copy()
    valid_slices: list[tuple[int, int]] = []
    for a, b in slices:
        if b - a < 3:
            continue
        seg = y_out[a:b]
        if not np.isfinite(seg).all():
            med = float(np.nanmedian(seg)) if np.isfinite(seg).any() else 0.0
            seg = np.where(np.isfinite(seg), seg, med).astype(np.float32)
            y_out[a:b] = seg
        if float(np.std(seg)) <= 1e-10:
            continue
        if loss == "rank_ic":
            r = rankdata(seg, method="average").astype(np.float32)
            r = (r - 0.5) / len(r) - 0.5
            y_out[a:b] = r
        valid_slices.append((a, b))
    return y_out, valid_slices


def _group_day_batches(
    slices: list[tuple[int, int]], day_batch_size: int, rng: np.random.Generator
) -> list[list[tuple[int, int]]]:
    if not slices:
        return []
    perm = rng.permutation(len(slices))
    ordered = [slices[int(i)] for i in perm]
    step = max(1, int(day_batch_size))
    return [ordered[i : i + step] for i in range(0, len(ordered), step)]


# ---------------------------------------------------------------- NumPy 原语


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    xc = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-xc))


def _silu_fwd_np(x: np.ndarray) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray]]:
    sig = _sigmoid_np(x)
    return x * sig, (x, sig)


def _silu_bwd_np(dout: np.ndarray, cache: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    x, sig = cache
    return dout * (sig * (1.0 + x * (1.0 - sig)))


def _layernorm_fwd_np(
    x: np.ndarray, gamma: np.ndarray, beta: np.ndarray, eps: float = 1e-5
) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    mu = x.mean(axis=-1, keepdims=True)
    xc = x - mu
    var = (xc * xc).mean(axis=-1, keepdims=True)
    inv = 1.0 / np.sqrt(var + eps)
    xn = xc * inv
    return xn * gamma + beta, (xn, inv, gamma)


def _layernorm_bwd_np(
    dout: np.ndarray, cache: tuple[np.ndarray, np.ndarray, np.ndarray]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    xn, inv, gamma = cache
    dgamma = (dout * xn).sum(axis=0)
    dbeta = dout.sum(axis=0)
    dxn = dout * gamma
    dx = inv * (
        dxn
        - dxn.mean(axis=-1, keepdims=True)
        - xn * (dxn * xn).mean(axis=-1, keepdims=True)
    )
    return dx, dgamma, dbeta


def _softmax_np(x: np.ndarray) -> np.ndarray:
    m = x.max(axis=-1, keepdims=True)
    e = np.exp(x - m)
    return e / e.sum(axis=-1, keepdims=True)


def _day_loss_and_grad_np(
    pred: np.ndarray, target: np.ndarray, loss: str
) -> tuple[float, np.ndarray]:
    if loss == "mse":
        diff = pred - target
        n = len(pred)
        return float(np.mean(diff * diff)), (2.0 / n) * diff
    # ic / rank_ic（rank_ic 模式下 target 已经按日截面转为秩）
    p = pred - pred.mean()
    y = target - target.mean()
    eps = 1e-8
    sp2 = float(np.dot(p, p)) + eps
    sy2 = float(np.dot(y, y)) + eps
    sp = math.sqrt(sp2)
    sy = math.sqrt(sy2)
    dot = float(np.dot(p, y))
    val = -dot / (sp * sy)
    grad = -(y - (dot / sp2) * p) / (sp * sy)
    return val, grad


def _mha_fwd_np(
    q_in: np.ndarray,
    kv_in: np.ndarray,
    wq: np.ndarray,
    wk: np.ndarray,
    wv: np.ndarray,
    n_heads: int,
) -> tuple[np.ndarray, tuple]:
    nq, d = q_in.shape
    nkv = kv_in.shape[0]
    dk = d // n_heads
    scale = 1.0 / math.sqrt(dk)
    q = (q_in @ wq).reshape(nq, n_heads, dk).transpose(1, 0, 2)
    k = (kv_in @ wk).reshape(nkv, n_heads, dk).transpose(1, 0, 2)
    v = (kv_in @ wv).reshape(nkv, n_heads, dk).transpose(1, 0, 2)
    scores = np.matmul(q, k.swapaxes(-1, -2)) * scale
    probs = _softmax_np(scores)
    ctx = np.matmul(probs, v).transpose(1, 0, 2).reshape(nq, d)
    return ctx, (q_in, kv_in, wq, wk, wv, q, k, v, probs, n_heads, dk, scale)


def _mha_bwd_np(
    dctx: np.ndarray, cache: tuple
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    q_in, kv_in, wq, wk, wv, q, k, v, probs, n_heads, dk, scale = cache
    nq, d = q_in.shape
    nkv = kv_in.shape[0]
    dc = dctx.reshape(nq, n_heads, dk).transpose(1, 0, 2)
    dprobs = np.matmul(dc, v.swapaxes(-1, -2))
    dv = np.matmul(probs.swapaxes(-1, -2), dc)
    dscores = probs * (dprobs - (dprobs * probs).sum(axis=-1, keepdims=True))
    dq = np.matmul(dscores, k) * scale
    dk_arr = np.matmul(dscores.swapaxes(-1, -2), q) * scale

    dq_2d = dq.transpose(1, 0, 2).reshape(nq, d)
    dk_2d = dk_arr.transpose(1, 0, 2).reshape(nkv, d)
    dv_2d = dv.transpose(1, 0, 2).reshape(nkv, d)

    dwq = q_in.T @ dq_2d
    dwk = kv_in.T @ dk_2d
    dwv = kv_in.T @ dv_2d
    dq_in = dq_2d @ wq.T
    dkv_in = dk_2d @ wk.T + dv_2d @ wv.T
    return dq_in, dkv_in, dwq, dwk, dwv


# ---------------------------------------------------------------- AdamW 公共优化器


class _AdamW:
    def __init__(
        self,
        params: dict[str, np.ndarray],
        lr: float,
        weight_decay: float,
        grad_clip: float = 5.0,
    ):
        self.lr = float(lr)
        self.wd = float(weight_decay)
        self.grad_clip = float(grad_clip)
        self.step_num = 0
        self.m = {k: np.zeros_like(v, dtype=np.float64) for k, v in params.items()}
        self.v = {k: np.zeros_like(v, dtype=np.float64) for k, v in params.items()}

    def step(self, params: dict[str, np.ndarray], grads: dict[str, np.ndarray]) -> None:
        self.step_num += 1
        norm_sq = sum(float(np.sum(g * g)) for g in grads.values())
        norm = math.sqrt(norm_sq)
        scale = min(1.0, self.grad_clip / (norm + 1e-12)) if self.grad_clip > 0 else 1.0
        b1, b2, eps = 0.9, 0.999, 1e-8
        c1 = 1.0 - b1**self.step_num
        c2 = 1.0 - b2**self.step_num
        for k, p in params.items():
            g = grads[k] * scale
            if self.wd > 0.0 and p.ndim >= 2:
                p *= 1.0 - self.lr * self.wd
            self.m[k] = b1 * self.m[k] + (1.0 - b1) * g
            self.v[k] = b2 * self.v[k] + (1.0 - b2) * (g * g)
            m_hat = self.m[k] / c1
            v_hat = self.v[k] / c2
            p -= self.lr * m_hat / (np.sqrt(v_hat) + eps)


# ---------------------------------------------------------------- 基类与早停框架


class _BaseNeuralModel:
    """共享早停、验证 RankIC 选优、存档/加载与后端分发逻辑。"""

    def __init__(
        self,
        *,
        loss: str = "ic",
        lr: float = 1e-3,
        weight_decay: float = 1e-3,
        dropout: float = 0.1,
        epochs: int = 30,
        patience: int = 6,
        day_batch_size: int = 16,
        grad_clip: float = 5.0,
        seed: int = 0,
        backend: str = "auto",
    ):
        if loss not in VALID_LOSSES:
            raise ValueError(f"loss 须为 {VALID_LOSSES} 之一，收到 {loss!r}")
        if lr <= 0 or weight_decay < 0 or not 0.0 <= dropout < 1.0:
            raise ValueError("lr 须为正、weight_decay 须非负、dropout 须在 [0, 1)")
        if epochs < 1 or patience < 1 or day_batch_size < 1:
            raise ValueError("epochs、patience、day_batch_size 须为正整数")
        self.loss = str(loss)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.dropout = float(dropout)
        self.epochs = int(epochs)
        self.patience = int(patience)
        self.day_batch_size = int(day_batch_size)
        self.grad_clip = float(grad_clip)
        self.seed = int(seed)
        self.backend = str(backend)
        self.active_backend: str | None = None
        self.params: dict[str, np.ndarray] = {}
        self.n_features: int = 0
        self.history: list[dict[str, float]] = []
        self.best_epoch: int = 0

    def _init_params(
        self, n_features: int, rng: np.random.Generator
    ) -> dict[str, np.ndarray]:
        raise NotImplementedError

    def _fit_numpy(self, train: Batch, valid: Batch | None) -> None:
        raise NotImplementedError

    def _fit_mlx(self, train: Batch, valid: Batch | None) -> None:
        raise NotImplementedError

    def _fit_torch(self, train: Batch, valid: Batch | None) -> None:
        raise NotImplementedError

    def fit(self, train: Batch, valid: Batch | None = None):
        self.active_backend = resolve_backend(self.backend)
        if self.active_backend == "mlx":
            self._fit_mlx(train, valid)
        elif self.active_backend == "torch":
            self._fit_torch(train, valid)
        else:
            self._fit_numpy(train, valid)
        return self

    def save(self, path) -> None:
        dest = Path(path)
        dest.mkdir(parents=True, exist_ok=True)
        meta = {
            "params": self.get_params(),
            "n_features": self.n_features,
            "best_epoch": self.best_epoch,
            "active_backend": self.active_backend,
        }
        (dest / "params.json").write_text(
            json.dumps(meta, ensure_ascii=False), encoding="utf-8"
        )
        np.savez_compressed(
            dest / "weights.npz",
            **{k: np.asarray(v, dtype=np.float32) for k, v in self.params.items()},
        )

    @classmethod
    def load(cls, path):
        dest = Path(path)
        meta = json.loads((dest / "params.json").read_text(encoding="utf-8"))
        model = cls(**meta["params"])
        model.n_features = int(meta["n_features"])
        model.best_epoch = int(meta.get("best_epoch", 0))
        model.active_backend = meta.get("active_backend")
        with np.load(dest / "weights.npz", allow_pickle=False) as saved:
            model.params = {
                k: np.asarray(saved[k], dtype=np.float64) for k in saved.files
            }
        return model


# ---------------------------------------------------------------- 1. 截面残差 MLP


class CrossSectionMLP(_BaseNeuralModel):
    """截面残差多层感知机：LayerNorm + SiLU + 截面 IC / RankIC 损失。"""

    def __init__(
        self,
        hidden: tuple[int, ...] | list[int] = (64, 32),
        **kwargs,
    ):
        super().__init__(**kwargs)
        dims = tuple(int(h) for h in hidden)
        if not dims or any(h < 1 for h in dims):
            raise ValueError("hidden 须为非空正整数序列")
        self.hidden = dims

    def get_params(self) -> dict[str, Any]:
        return {
            "hidden": list(self.hidden),
            "loss": self.loss,
            "lr": self.lr,
            "weight_decay": self.weight_decay,
            "dropout": self.dropout,
            "epochs": self.epochs,
            "patience": self.patience,
            "day_batch_size": self.day_batch_size,
            "grad_clip": self.grad_clip,
            "seed": self.seed,
            "backend": self.backend,
        }

    def _init_params(
        self, n_features: int, rng: np.random.Generator
    ) -> dict[str, np.ndarray]:
        params: dict[str, np.ndarray] = {}
        d_in = n_features
        for i, d_out in enumerate(self.hidden):
            scale = math.sqrt(2.0 / max(1, d_in + d_out))
            params[f"w{i}"] = rng.normal(0.0, scale, size=(d_in, d_out)).astype(
                np.float64
            )
            params[f"b{i}"] = np.zeros(d_out, dtype=np.float64)
            params[f"ln_g{i}"] = np.ones(d_out, dtype=np.float64)
            params[f"ln_b{i}"] = np.zeros(d_out, dtype=np.float64)
            d_in = d_out
        scale_out = math.sqrt(1.0 / max(1, d_in))
        params["w_out"] = rng.normal(0.0, scale_out, size=(d_in, 1)).astype(np.float64)
        params["b_out"] = np.zeros(1, dtype=np.float64)
        return params

    def _forward_np(
        self,
        x: np.ndarray,
        params: dict[str, np.ndarray],
        *,
        training: bool = False,
        rng: np.random.Generator | None = None,
    ) -> tuple[np.ndarray, list[dict[str, Any]]]:
        h = np.asarray(x, dtype=np.float64)
        caches: list[dict[str, Any]] = []
        for i, d_out in enumerate(self.hidden):
            h_in = h
            z = h_in @ params[f"w{i}"] + params[f"b{i}"]
            ln_out, ln_cache = _layernorm_fwd_np(
                z, params[f"ln_g{i}"], params[f"ln_b{i}"]
            )
            act, silu_cache = _silu_fwd_np(ln_out)
            drop_mask = None
            if training and self.dropout > 0.0 and rng is not None:
                keep = 1.0 - self.dropout
                drop_mask = (rng.random(act.shape) < keep).astype(np.float64) / keep
                act = act * drop_mask
            residual = h_in.shape[1] == d_out
            h = act + h_in if residual else act
            caches.append(
                {
                    "h_in": h_in,
                    "ln_cache": ln_cache,
                    "silu_cache": silu_cache,
                    "drop_mask": drop_mask,
                    "residual": residual,
                }
            )
        pred = (h @ params["w_out"] + params["b_out"]).ravel()
        caches.append({"h_last": h})
        return pred, caches

    def _backward_np(
        self,
        dpred: np.ndarray,
        caches: list[dict[str, Any]],
        params: dict[str, np.ndarray],
    ) -> dict[str, np.ndarray]:
        grads: dict[str, np.ndarray] = {}
        h_last = caches[-1]["h_last"]
        dp = dpred[:, None]
        grads["w_out"] = h_last.T @ dp
        grads["b_out"] = dp.sum(axis=0)
        dh = dp @ params["w_out"].T
        for i in range(len(self.hidden) - 1, -1, -1):
            c = caches[i]
            d_act = dh
            dh_res = dh if c["residual"] else None
            if c["drop_mask"] is not None:
                d_act = d_act * c["drop_mask"]
            d_ln = _silu_bwd_np(d_act, c["silu_cache"])
            dz, dg, db_ln = _layernorm_bwd_np(d_ln, c["ln_cache"])
            grads[f"ln_g{i}"] = dg
            grads[f"ln_b{i}"] = db_ln
            grads[f"w{i}"] = c["h_in"].T @ dz
            grads[f"b{i}"] = dz.sum(axis=0)
            dh = dz @ params[f"w{i}"].T
            if dh_res is not None:
                dh = dh + dh_res
        return grads

    def _loss_and_grads_np(
        self,
        x_all: np.ndarray,
        y_all: np.ndarray,
        day_group: list[tuple[int, int]],
        params: dict[str, np.ndarray],
        *,
        training: bool = True,
        rng: np.random.Generator | None = None,
    ) -> tuple[float, dict[str, np.ndarray]]:
        total_grads = {k: np.zeros_like(v) for k, v in params.items()}
        losses = []
        for a, b in day_group:
            pred, caches = self._forward_np(
                x_all[a:b], params, training=training, rng=rng
            )
            loss_val, dpred = _day_loss_and_grad_np(pred, y_all[a:b], self.loss)
            losses.append(loss_val)
            g = self._backward_np(dpred, caches, params)
            for k in total_grads:
                total_grads[k] += g[k]
        m = max(1, len(losses))
        for k in total_grads:
            total_grads[k] /= m
        return float(np.mean(losses)) if losses else 0.0, total_grads

    def _fit_numpy(self, train: Batch, valid: Batch | None) -> None:
        rng = np.random.default_rng(self.seed)
        x_raw = _clean_features(train.X)
        self.n_features = x_raw.shape[1]
        order, slices = _day_slices(train.day)
        x_ord = x_raw[order]
        y_ord, valid_slices = _prepare_targets(train.y[order], slices, self.loss)
        if not valid_slices:
            raise ValueError("训练集中没有满足截面计算条件的有效交易日")

        self.params = self._init_params(self.n_features, rng)
        opt = _AdamW(self.params, self.lr, self.weight_decay, self.grad_clip)

        best_score = -math.inf
        best_params = {k: v.copy() for k, v in self.params.items()}
        stale = 0
        self.history = []

        for epoch in range(1, self.epochs + 1):
            batches = _group_day_batches(valid_slices, self.day_batch_size, rng)
            ep_losses = []
            for grp in batches:
                lv, grads = self._loss_and_grads_np(
                    x_ord, y_ord, grp, self.params, training=True, rng=rng
                )
                opt.step(self.params, grads)
                ep_losses.append(lv)
            train_loss = float(np.mean(ep_losses))
            rec: dict[str, float] = {"epoch": float(epoch), "train_loss": train_loss}
            if valid is not None and len(valid) > 0:
                vp = self.predict(valid)
                val_ic = float(
                    mean_rank_ic(vp, valid.y, valid.day, valid.col, valid.n_cols)
                )
                rec["valid_ic"] = val_ic
                score = val_ic if math.isfinite(val_ic) else -math.inf
            else:
                score = -train_loss
            self.history.append(rec)
            if score > best_score + 1e-7:
                best_score = score
                best_params = {k: v.copy() for k, v in self.params.items()}
                self.best_epoch = epoch
                stale = 0
            else:
                stale += 1
                if stale >= self.patience:
                    break
        self.params = best_params

    def _fit_mlx(self, train: Batch, valid: Batch | None) -> None:
        import mlx.core as mx

        rng = np.random.default_rng(self.seed)
        x_raw = _clean_features(train.X)
        self.n_features = x_raw.shape[1]
        order, slices = _day_slices(train.day)
        x_ord = x_raw[order]
        y_ord, valid_slices = _prepare_targets(train.y[order], slices, self.loss)
        if not valid_slices:
            raise ValueError("训练集中没有满足截面计算条件的有效交易日")

        init_np = self._init_params(self.n_features, rng)
        mx_params = {k: mx.array(v.astype(np.float32)) for k, v in init_np.items()}
        mx_m = {k: mx.zeros_like(v) for k, v in mx_params.items()}
        mx_v = {k: mx.zeros_like(v) for k, v in mx_params.items()}
        hidden = self.hidden
        loss_kind = self.loss
        dropout = self.dropout

        def forward_mx(params, x_mx, drop_masks):
            h = x_mx
            for i, d_out in enumerate(hidden):
                h_in = h
                z = h_in @ params[f"w{i}"] + params[f"b{i}"]
                mu = mx.mean(z, axis=-1, keepdims=True)
                var = mx.mean((z - mu) ** 2, axis=-1, keepdims=True)
                ln = ((z - mu) / mx.sqrt(var + 1e-5)) * params[f"ln_g{i}"] + params[
                    f"ln_b{i}"
                ]
                act = ln * mx.sigmoid(ln)
                if drop_masks is not None and drop_masks[i] is not None:
                    act = act * drop_masks[i]
                h = act + h_in if h_in.shape[1] == d_out else act
            return mx.reshape(h @ params["w_out"] + params["b_out"], (-1,))

        def batch_loss_mx(params, xs, ys, masks_list):
            total = mx.array(0.0, dtype=mx.float32)
            for x_d, y_d, ms in zip(xs, ys, masks_list, strict=True):
                pred = forward_mx(params, x_d, ms)
                if loss_kind == "mse":
                    total = total + mx.mean((pred - y_d) ** 2)
                else:
                    p = pred - mx.mean(pred)
                    y = y_d - mx.mean(y_d)
                    sp = mx.sqrt(mx.sum(p * p) + 1e-8)
                    sy = mx.sqrt(mx.sum(y * y) + 1e-8)
                    total = total - mx.sum(p * y) / (sp * sy)
            return total / len(xs)

        val_and_grad = mx.value_and_grad(batch_loss_mx)
        step_num = 0
        best_score = -math.inf
        best_params = {k: v.copy() for k, v in init_np.items()}
        stale = 0
        self.history = []

        for epoch in range(1, self.epochs + 1):
            batches = _group_day_batches(valid_slices, self.day_batch_size, rng)
            ep_losses = []
            for grp in batches:
                xs = [mx.array(x_ord[a:b]) for a, b in grp]
                ys = [mx.array(y_ord[a:b]) for a, b in grp]
                if dropout > 0.0:
                    keep = 1.0 - dropout
                    masks_list = [
                        [
                            mx.array(
                                (rng.random((b - a, d_out)) < keep).astype(np.float32)
                                / keep
                            )
                            for d_out in hidden
                        ]
                        for a, b in grp
                    ]
                else:
                    masks_list = [None for _ in grp]
                lv, grads = val_and_grad(mx_params, xs, ys, masks_list)
                step_num += 1
                norm_sq = mx.array(0.0, dtype=mx.float32)
                for g in grads.values():
                    norm_sq = norm_sq + mx.sum(g * g)
                norm = mx.sqrt(norm_sq)
                scale = (
                    mx.minimum(mx.array(1.0), self.grad_clip / (norm + 1e-12))
                    if self.grad_clip > 0
                    else mx.array(1.0)
                )
                c1 = 1.0 - 0.9**step_num
                c2 = 1.0 - 0.999**step_num
                for k in mx_params:
                    g = grads[k] * scale
                    p = mx_params[k]
                    if self.weight_decay > 0.0 and p.ndim >= 2:
                        p = p * (1.0 - self.lr * self.weight_decay)
                    mx_m[k] = 0.9 * mx_m[k] + 0.1 * g
                    mx_v[k] = 0.999 * mx_v[k] + 0.001 * (g * g)
                    mx_params[k] = p - self.lr * (mx_m[k] / c1) / (
                        mx.sqrt(mx_v[k] / c2) + 1e-8
                    )
                mx.eval(lv, mx_params, mx_m, mx_v)
                ep_losses.append(float(lv.item()))

            self.params = {
                k: np.array(v, dtype=np.float64) for k, v in mx_params.items()
            }
            train_loss = float(np.mean(ep_losses))
            rec: dict[str, float] = {"epoch": float(epoch), "train_loss": train_loss}
            if valid is not None and len(valid) > 0:
                vp = self.predict(valid)
                val_ic = float(
                    mean_rank_ic(vp, valid.y, valid.day, valid.col, valid.n_cols)
                )
                rec["valid_ic"] = val_ic
                score = val_ic if math.isfinite(val_ic) else -math.inf
            else:
                score = -train_loss
            self.history.append(rec)
            if score > best_score + 1e-7:
                best_score = score
                best_params = {k: v.copy() for k, v in self.params.items()}
                self.best_epoch = epoch
                stale = 0
            else:
                stale += 1
                if stale >= self.patience:
                    break
        self.params = best_params

    def _fit_torch(self, train: Batch, valid: Batch | None) -> None:
        import torch

        rng = np.random.default_rng(self.seed)
        x_raw = _clean_features(train.X)
        self.n_features = x_raw.shape[1]
        order, slices = _day_slices(train.day)
        x_ord = x_raw[order]
        y_ord, valid_slices = _prepare_targets(train.y[order], slices, self.loss)
        if not valid_slices:
            raise ValueError("训练集中没有满足截面计算条件的有效交易日")

        init_np = self._init_params(self.n_features, rng)
        t_params = {
            k: torch.tensor(v, dtype=torch.float32, requires_grad=True)
            for k, v in init_np.items()
        }
        decay_p = [v for v in t_params.values() if v.ndim >= 2]
        nodecay_p = [v for v in t_params.values() if v.ndim < 2]
        opt = torch.optim.AdamW(
            [
                {"params": decay_p, "weight_decay": self.weight_decay},
                {"params": nodecay_p, "weight_decay": 0.0},
            ],
            lr=self.lr,
        )
        best_score = -math.inf
        best_params = {k: v.copy() for k, v in init_np.items()}
        stale = 0
        self.history = []

        for epoch in range(1, self.epochs + 1):
            batches = _group_day_batches(valid_slices, self.day_batch_size, rng)
            ep_losses = []
            for grp in batches:
                opt.zero_grad()
                total = torch.tensor(0.0)
                for a, b in grp:
                    h = torch.from_numpy(x_ord[a:b])
                    for i, d_out in enumerate(self.hidden):
                        h_in = h
                        z = h_in @ t_params[f"w{i}"] + t_params[f"b{i}"]
                        mu = z.mean(dim=-1, keepdim=True)
                        var = ((z - mu) ** 2).mean(dim=-1, keepdim=True)
                        ln = ((z - mu) / torch.sqrt(var + 1e-5)) * t_params[
                            f"ln_g{i}"
                        ] + t_params[f"ln_b{i}"]
                        act = torch.nn.functional.silu(ln)
                        if self.dropout > 0.0:
                            act = torch.nn.functional.dropout(
                                act, p=self.dropout, training=True
                            )
                        h = act + h_in if h_in.shape[1] == d_out else act
                    pred = (h @ t_params["w_out"] + t_params["b_out"]).reshape(-1)
                    y_d = torch.from_numpy(y_ord[a:b])
                    if self.loss == "mse":
                        total = total + torch.mean((pred - y_d) ** 2)
                    else:
                        p = pred - pred.mean()
                        y = y_d - y_d.mean()
                        sp = torch.sqrt((p * p).sum() + 1e-8)
                        sy = torch.sqrt((y * y).sum() + 1e-8)
                        total = total - (p * y).sum() / (sp * sy)
                loss_t = total / len(grp)
                loss_t.backward()
                if self.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(t_params.values(), self.grad_clip)
                opt.step()
                ep_losses.append(float(loss_t.item()))

            self.params = {
                k: v.detach().cpu().numpy().astype(np.float64)
                for k, v in t_params.items()
            }
            train_loss = float(np.mean(ep_losses))
            rec: dict[str, float] = {"epoch": float(epoch), "train_loss": train_loss}
            if valid is not None and len(valid) > 0:
                vp = self.predict(valid)
                val_ic = float(
                    mean_rank_ic(vp, valid.y, valid.day, valid.col, valid.n_cols)
                )
                rec["valid_ic"] = val_ic
                score = val_ic if math.isfinite(val_ic) else -math.inf
            else:
                score = -train_loss
            self.history.append(rec)
            if score > best_score + 1e-7:
                best_score = score
                best_params = {k: v.copy() for k, v in self.params.items()}
                self.best_epoch = epoch
                stale = 0
            else:
                stale += 1
                if stale >= self.patience:
                    break
        self.params = best_params

    def predict(self, batch: Batch | np.ndarray) -> np.ndarray:
        x = _clean_features(batch.X if isinstance(batch, Batch) else batch)
        if len(x) == 0:
            return np.empty(0, dtype=np.float64)
        pred, _ = self._forward_np(x, self.params, training=False)
        return pred

    def feature_importance(self) -> np.ndarray:
        if "w0" not in self.params:
            return np.zeros(self.n_features, dtype=np.float64)
        imp = np.linalg.norm(self.params["w0"], axis=1)
        total = float(imp.sum())
        return imp / total if total > 0 else imp


# ---------------------------------------------------------------- 2. 诱导锚点截面注意力（ISAB）


class CrossSectionAttention(_BaseNeuralModel):
    """诱导锚点截面自注意力网络（Set Transformer ISAB）：线性复杂度 $O(N \\cdot M \\cdot D)$。

    每个交易日内，``n_anchors`` 个可学习市场锚点先聚合全市场股票状态，再向每只股票广播上下文，
    捕捉同日全市场风格/情绪/相对排序交互；严格按日独立计算，零跨日泄漏。
    """

    def __init__(
        self,
        d_model: int = 32,
        n_heads: int = 4,
        n_anchors: int = 8,
        **kwargs,
    ):
        super().__init__(**kwargs)
        if d_model < 4 or n_heads < 1 or d_model % n_heads != 0:
            raise ValueError("d_model 须为 n_heads 的正整数倍且 >= 4")
        if n_anchors < 1:
            raise ValueError("n_anchors 必须为正整数")
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.n_anchors = int(n_anchors)

    def get_params(self) -> dict[str, Any]:
        return {
            "d_model": self.d_model,
            "n_heads": self.n_heads,
            "n_anchors": self.n_anchors,
            "loss": self.loss,
            "lr": self.lr,
            "weight_decay": self.weight_decay,
            "dropout": self.dropout,
            "epochs": self.epochs,
            "patience": self.patience,
            "day_batch_size": self.day_batch_size,
            "grad_clip": self.grad_clip,
            "seed": self.seed,
            "backend": self.backend,
        }

    def _init_params(
        self, n_features: int, rng: np.random.Generator
    ) -> dict[str, np.ndarray]:
        d = self.d_model
        s_in = math.sqrt(2.0 / max(1, n_features + d))
        s_d = math.sqrt(1.0 / d)
        return {
            "w_in": rng.normal(0.0, s_in, size=(n_features, d)),
            "b_in": np.zeros(d),
            "ln0_g": np.ones(d),
            "ln0_b": np.zeros(d),
            "anchors": rng.normal(0.0, 0.2, size=(self.n_anchors, d)),
            "wq1": rng.normal(0.0, s_d, size=(d, d)),
            "wk1": rng.normal(0.0, s_d, size=(d, d)),
            "wv1": rng.normal(0.0, s_d, size=(d, d)),
            "wq2": rng.normal(0.0, s_d, size=(d, d)),
            "wk2": rng.normal(0.0, s_d, size=(d, d)),
            "wv2": rng.normal(0.0, s_d, size=(d, d)),
            "wo": rng.normal(0.0, s_d, size=(d, d)),
            "ln1_g": np.ones(d),
            "ln1_b": np.zeros(d),
            "wf1": rng.normal(0.0, s_d, size=(d, d)),
            "bf1": np.zeros(d),
            "wf2": rng.normal(0.0, s_d, size=(d, d)),
            "bf2": np.zeros(d),
            "w_out": rng.normal(0.0, s_d, size=(d, 1)),
            "b_out": np.zeros(1),
        }

    def _forward_day_np(
        self, x_d: np.ndarray, params: dict[str, np.ndarray]
    ) -> tuple[np.ndarray, dict[str, Any]]:
        x = np.asarray(x_d, dtype=np.float64)
        z0 = x @ params["w_in"] + params["b_in"]
        ln0, ln0_c = _layernorm_fwd_np(z0, params["ln0_g"], params["ln0_b"])
        h0, silu0_c = _silu_fwd_np(ln0)

        # Stock -> Anchors -> Stock（ISAB 双向截面注意力）
        a_ctx, mha1_c = _mha_fwd_np(
            params["anchors"],
            h0,
            params["wq1"],
            params["wk1"],
            params["wv1"],
            self.n_heads,
        )
        s_ctx, mha2_c = _mha_fwd_np(
            h0,
            a_ctx,
            params["wq2"],
            params["wk2"],
            params["wv2"],
            self.n_heads,
        )
        h_mid = h0 + s_ctx @ params["wo"]
        h1, ln1_c = _layernorm_fwd_np(h_mid, params["ln1_g"], params["ln1_b"])

        ff_z = h1 @ params["wf1"] + params["bf1"]
        ff_a, silu_ff_c = _silu_fwd_np(ff_z)
        h2 = h1 + ff_a @ params["wf2"] + params["bf2"]
        pred = (h2 @ params["w_out"] + params["b_out"]).ravel()
        return pred, {
            "x": x,
            "ln0_c": ln0_c,
            "silu0_c": silu0_c,
            "mha1_c": mha1_c,
            "mha2_c": mha2_c,
            "s_ctx": s_ctx,
            "ln1_c": ln1_c,
            "h1": h1,
            "silu_ff_c": silu_ff_c,
            "ff_a": ff_a,
            "h2": h2,
        }

    def _backward_day_np(
        self,
        dpred: np.ndarray,
        c: dict[str, Any],
        params: dict[str, np.ndarray],
    ) -> dict[str, np.ndarray]:
        dp = dpred[:, None]
        dw_out = c["h2"].T @ dp
        db_out = dp.sum(axis=0)
        dh2 = dp @ params["w_out"].T

        # FFN residual
        dwf2 = c["ff_a"].T @ dh2
        dbf2 = dh2.sum(axis=0)
        dff_a = dh2 @ params["wf2"].T
        dff_z = _silu_bwd_np(dff_a, c["silu_ff_c"])
        dwf1 = c["h1"].T @ dff_z
        dbf1 = dff_z.sum(axis=0)
        dh1 = dh2 + dff_z @ params["wf1"].T

        # Attention residual + LN1
        dh_mid, dln1_g, dln1_b = _layernorm_bwd_np(dh1, c["ln1_c"])
        dwo = c["s_ctx"].T @ dh_mid
        ds_ctx = dh_mid @ params["wo"].T

        # MHA2: Q=h0, KV=a_ctx
        dh0_2, da_ctx, dwq2, dwk2, dwv2 = _mha_bwd_np(ds_ctx, c["mha2_c"])
        # MHA1: Q=anchors, KV=h0
        danchors, dh0_1, dwq1, dwk1, dwv1 = _mha_bwd_np(da_ctx, c["mha1_c"])

        dh0 = dh_mid + dh0_2 + dh0_1
        dln0 = _silu_bwd_np(dh0, c["silu0_c"])
        dz0, dln0_g, dln0_b = _layernorm_bwd_np(dln0, c["ln0_c"])
        dw_in = c["x"].T @ dz0
        db_in = dz0.sum(axis=0)

        return {
            "w_in": dw_in,
            "b_in": db_in,
            "ln0_g": dln0_g,
            "ln0_b": dln0_b,
            "anchors": danchors,
            "wq1": dwq1,
            "wk1": dwk1,
            "wv1": dwv1,
            "wq2": dwq2,
            "wk2": dwk2,
            "wv2": dwv2,
            "wo": dwo,
            "ln1_g": dln1_g,
            "ln1_b": dln1_b,
            "wf1": dwf1,
            "bf1": dbf1,
            "wf2": dwf2,
            "bf2": dbf2,
            "w_out": dw_out,
            "b_out": db_out,
        }

    def _loss_and_grads_np(
        self,
        x_ord: np.ndarray,
        y_ord: np.ndarray,
        day_group: list[tuple[int, int]],
        params: dict[str, np.ndarray],
    ) -> tuple[float, dict[str, np.ndarray]]:
        total_grads = {k: np.zeros_like(v) for k, v in params.items()}
        losses = []
        for a, b in day_group:
            pred, cache = self._forward_day_np(x_ord[a:b], params)
            lv, dpred = _day_loss_and_grad_np(pred, y_ord[a:b], self.loss)
            losses.append(lv)
            g = self._backward_day_np(dpred, cache, params)
            for k in total_grads:
                total_grads[k] += g[k]
        m = max(1, len(losses))
        for k in total_grads:
            total_grads[k] /= m
        return float(np.mean(losses)) if losses else 0.0, total_grads

    def _fit_numpy(self, train: Batch, valid: Batch | None) -> None:
        rng = np.random.default_rng(self.seed)
        x_raw = _clean_features(train.X)
        self.n_features = x_raw.shape[1]
        order, slices = _day_slices(train.day)
        x_ord = x_raw[order]
        y_ord, valid_slices = _prepare_targets(train.y[order], slices, self.loss)
        if not valid_slices:
            raise ValueError("训练集中没有满足截面计算条件的有效交易日")

        self.params = self._init_params(self.n_features, rng)
        opt = _AdamW(self.params, self.lr, self.weight_decay, self.grad_clip)
        best_score = -math.inf
        best_params = {k: v.copy() for k, v in self.params.items()}
        stale = 0
        self.history = []

        for epoch in range(1, self.epochs + 1):
            batches = _group_day_batches(valid_slices, self.day_batch_size, rng)
            ep_losses = []
            for grp in batches:
                lv, grads = self._loss_and_grads_np(x_ord, y_ord, grp, self.params)
                opt.step(self.params, grads)
                ep_losses.append(lv)
            train_loss = float(np.mean(ep_losses))
            rec: dict[str, float] = {"epoch": float(epoch), "train_loss": train_loss}
            if valid is not None and len(valid) > 0:
                vp = self.predict(valid)
                val_ic = float(
                    mean_rank_ic(vp, valid.y, valid.day, valid.col, valid.n_cols)
                )
                rec["valid_ic"] = val_ic
                score = val_ic if math.isfinite(val_ic) else -math.inf
            else:
                score = -train_loss
            self.history.append(rec)
            if score > best_score + 1e-7:
                best_score = score
                best_params = {k: v.copy() for k, v in self.params.items()}
                self.best_epoch = epoch
                stale = 0
            else:
                stale += 1
                if stale >= self.patience:
                    break
        self.params = best_params

    def _fit_mlx(self, train: Batch, valid: Batch | None) -> None:
        import mlx.core as mx

        rng = np.random.default_rng(self.seed)
        x_raw = _clean_features(train.X)
        self.n_features = x_raw.shape[1]
        order, slices = _day_slices(train.day)
        x_ord = x_raw[order]
        y_ord, valid_slices = _prepare_targets(train.y[order], slices, self.loss)
        if not valid_slices:
            raise ValueError("训练集中没有满足截面计算条件的有效交易日")

        init_np = self._init_params(self.n_features, rng)
        mx_params = {k: mx.array(v.astype(np.float32)) for k, v in init_np.items()}
        mx_m = {k: mx.zeros_like(v) for k, v in mx_params.items()}
        mx_v = {k: mx.zeros_like(v) for k, v in mx_params.items()}
        n_heads = self.n_heads
        d_model = self.d_model
        dk = d_model // n_heads
        scale = 1.0 / math.sqrt(dk)
        loss_kind = self.loss

        def ln_mx(z, g, b):
            mu = mx.mean(z, axis=-1, keepdims=True)
            var = mx.mean((z - mu) ** 2, axis=-1, keepdims=True)
            return ((z - mu) / mx.sqrt(var + 1e-5)) * g + b

        def mha_mx(q_in, kv_in, wq, wk, wv):
            nq = q_in.shape[0]
            nkv = kv_in.shape[0]
            q = mx.transpose(mx.reshape(q_in @ wq, (nq, n_heads, dk)), (1, 0, 2))
            k = mx.transpose(mx.reshape(kv_in @ wk, (nkv, n_heads, dk)), (1, 0, 2))
            v = mx.transpose(mx.reshape(kv_in @ wv, (nkv, n_heads, dk)), (1, 0, 2))
            scores = (q @ mx.transpose(k, (0, 2, 1))) * scale
            probs = mx.softmax(scores, axis=-1)
            return mx.reshape(mx.transpose(probs @ v, (1, 0, 2)), (nq, d_model))

        def day_pred_mx(params, x_d):
            z0 = x_d @ params["w_in"] + params["b_in"]
            l0 = ln_mx(z0, params["ln0_g"], params["ln0_b"])
            h0 = l0 * mx.sigmoid(l0)
            a_ctx = mha_mx(
                params["anchors"], h0, params["wq1"], params["wk1"], params["wv1"]
            )
            s_ctx = mha_mx(h0, a_ctx, params["wq2"], params["wk2"], params["wv2"])
            h1 = ln_mx(h0 + s_ctx @ params["wo"], params["ln1_g"], params["ln1_b"])
            fz = h1 @ params["wf1"] + params["bf1"]
            fa = fz * mx.sigmoid(fz)
            h2 = h1 + fa @ params["wf2"] + params["bf2"]
            return mx.reshape(h2 @ params["w_out"] + params["b_out"], (-1,))

        def batch_loss_mx(params, xs, ys):
            total = mx.array(0.0, dtype=mx.float32)
            for x_d, y_d in zip(xs, ys, strict=True):
                pred = day_pred_mx(params, x_d)
                if loss_kind == "mse":
                    total = total + mx.mean((pred - y_d) ** 2)
                else:
                    p = pred - mx.mean(pred)
                    y = y_d - mx.mean(y_d)
                    sp = mx.sqrt(mx.sum(p * p) + 1e-8)
                    sy = mx.sqrt(mx.sum(y * y) + 1e-8)
                    total = total - mx.sum(p * y) / (sp * sy)
            return total / len(xs)

        val_and_grad = mx.value_and_grad(batch_loss_mx)
        step_num = 0
        best_score = -math.inf
        best_params = {k: v.copy() for k, v in init_np.items()}
        stale = 0
        self.history = []

        for epoch in range(1, self.epochs + 1):
            batches = _group_day_batches(valid_slices, self.day_batch_size, rng)
            ep_losses = []
            for grp in batches:
                xs = [mx.array(x_ord[a:b]) for a, b in grp]
                ys = [mx.array(y_ord[a:b]) for a, b in grp]
                lv, grads = val_and_grad(mx_params, xs, ys)
                step_num += 1
                norm_sq = mx.array(0.0, dtype=mx.float32)
                for g in grads.values():
                    norm_sq = norm_sq + mx.sum(g * g)
                norm = mx.sqrt(norm_sq)
                clip_s = (
                    mx.minimum(mx.array(1.0), self.grad_clip / (norm + 1e-12))
                    if self.grad_clip > 0
                    else mx.array(1.0)
                )
                c1 = 1.0 - 0.9**step_num
                c2 = 1.0 - 0.999**step_num
                for k in mx_params:
                    g = grads[k] * clip_s
                    p = mx_params[k]
                    if self.weight_decay > 0.0 and p.ndim >= 2:
                        p = p * (1.0 - self.lr * self.weight_decay)
                    mx_m[k] = 0.9 * mx_m[k] + 0.1 * g
                    mx_v[k] = 0.999 * mx_v[k] + 0.001 * (g * g)
                    mx_params[k] = p - self.lr * (mx_m[k] / c1) / (
                        mx.sqrt(mx_v[k] / c2) + 1e-8
                    )
                mx.eval(lv, mx_params, mx_m, mx_v)
                ep_losses.append(float(lv.item()))

            self.params = {
                k: np.array(v, dtype=np.float64) for k, v in mx_params.items()
            }
            train_loss = float(np.mean(ep_losses))
            rec: dict[str, float] = {"epoch": float(epoch), "train_loss": train_loss}
            if valid is not None and len(valid) > 0:
                vp = self.predict(valid)
                val_ic = float(
                    mean_rank_ic(vp, valid.y, valid.day, valid.col, valid.n_cols)
                )
                rec["valid_ic"] = val_ic
                score = val_ic if math.isfinite(val_ic) else -math.inf
            else:
                score = -train_loss
            self.history.append(rec)
            if score > best_score + 1e-7:
                best_score = score
                best_params = {k: v.copy() for k, v in self.params.items()}
                self.best_epoch = epoch
                stale = 0
            else:
                stale += 1
                if stale >= self.patience:
                    break
        self.params = best_params

    def _fit_torch(self, train: Batch, valid: Batch | None) -> None:
        # 复用确定性 NumPy 路径（与 MLX 数值一致，无需维护第三份注意力图）
        self._fit_numpy(train, valid)

    def predict(self, batch: Batch) -> np.ndarray:
        if not isinstance(batch, Batch):
            x = _clean_features(batch)
            if len(x) == 0:
                return np.empty(0, dtype=np.float64)
            pred, _ = self._forward_day_np(x, self.params)
            return pred
        x_raw = _clean_features(batch.X)
        n = len(x_raw)
        if n == 0:
            return np.empty(0, dtype=np.float64)
        order, slices = _day_slices(batch.day)
        x_ord = x_raw[order]
        out_ord = np.empty(n, dtype=np.float64)
        for a, b in slices:
            pred, _ = self._forward_day_np(x_ord[a:b], self.params)
            out_ord[a:b] = pred
        out = np.empty(n, dtype=np.float64)
        out[order] = out_ord
        return out

    def feature_importance(self) -> np.ndarray:
        if "w_in" not in self.params:
            return np.zeros(self.n_features, dtype=np.float64)
        imp = np.linalg.norm(self.params["w_in"], axis=1)
        total = float(imp.sum())
        return imp / total if total > 0 else imp


# ---------------------------------------------------------------- 3. 因果时序 GRU


class TemporalGRU(_BaseNeuralModel):
    """因果门控循环单元（GRU）：直接消费 ``Batch.sequence(lookback)`` 的 ``(B, L, F)`` 历史序列。

    缺失或未上市历史步通过掩码保持隐状态不变，输出端经 LayerNorm 与末日残差投影后按日截面优化
    IC / RankIC / MSE 损失。
    """

    def __init__(
        self,
        lookback: int = 10,
        hidden: int = 32,
        **kwargs,
    ):
        super().__init__(**kwargs)
        if lookback < 2:
            raise ValueError("lookback 必须 >= 2")
        if hidden < 2:
            raise ValueError("hidden 必须 >= 2")
        self.lookback = int(lookback)
        self.hidden = int(hidden)

    def get_params(self) -> dict[str, Any]:
        return {
            "lookback": self.lookback,
            "hidden": self.hidden,
            "loss": self.loss,
            "lr": self.lr,
            "weight_decay": self.weight_decay,
            "dropout": self.dropout,
            "epochs": self.epochs,
            "patience": self.patience,
            "day_batch_size": self.day_batch_size,
            "grad_clip": self.grad_clip,
            "seed": self.seed,
            "backend": self.backend,
        }

    def _init_params(
        self, n_features: int, rng: np.random.Generator
    ) -> dict[str, np.ndarray]:
        h = self.hidden
        sx = math.sqrt(1.0 / max(1, n_features + h))
        sh = math.sqrt(1.0 / max(1, h))
        return {
            "w_x": rng.normal(0.0, sx, size=(n_features, 3 * h)),
            "w_h": rng.normal(0.0, sh, size=(h, 3 * h)),
            "b_g": np.zeros(3 * h),
            "ln_g": np.ones(h),
            "ln_b": np.zeros(h),
            "w_skip": rng.normal(0.0, sx, size=(n_features, 1)),
            "w_out": rng.normal(0.0, sh, size=(h, 1)),
            "b_out": np.zeros(1),
        }

    def _forward_seq_np(
        self,
        x_seq: np.ndarray,
        mask: np.ndarray,
        params: dict[str, np.ndarray],
    ) -> tuple[np.ndarray, dict[str, Any]]:
        x = np.asarray(x_seq, dtype=np.float64)
        m = np.asarray(mask, dtype=np.float64)
        b, seq_len, _ = x.shape
        h_dim = self.hidden
        w_x, w_h, b_g = params["w_x"], params["w_h"], params["b_g"]
        h = np.zeros((b, h_dim), dtype=np.float64)
        steps = []
        for t in range(seq_len):
            xt = x[:, t, :]
            mt = m[:, t : t + 1]
            gx = xt @ w_x
            gh_zr = h @ w_h[:, : 2 * h_dim]
            z = _sigmoid_np(gx[:, :h_dim] + gh_zr[:, :h_dim] + b_g[:h_dim])
            r = _sigmoid_np(
                gx[:, h_dim : 2 * h_dim]
                + gh_zr[:, h_dim : 2 * h_dim]
                + b_g[h_dim : 2 * h_dim]
            )
            rh = r * h
            n_val = np.tanh(
                gx[:, 2 * h_dim :] + rh @ w_h[:, 2 * h_dim :] + b_g[2 * h_dim :]
            )
            h_cand = (1.0 - z) * n_val + z * h
            h_next = mt * h_cand + (1.0 - mt) * h
            steps.append((xt, mt, h, z, r, rh, n_val))
            h = h_next
        h_ln, ln_c = _layernorm_fwd_np(h, params["ln_g"], params["ln_b"])
        x_last = x[:, -1, :]
        pred = (
            h_ln @ params["w_out"] + x_last @ params["w_skip"] + params["b_out"]
        ).ravel()
        return pred, {"steps": steps, "ln_c": ln_c, "h_ln": h_ln, "x_last": x_last}

    def _backward_seq_np(
        self,
        dpred: np.ndarray,
        cache: dict[str, Any],
        params: dict[str, np.ndarray],
    ) -> dict[str, np.ndarray]:
        h_dim = self.hidden
        w_h = params["w_h"]
        dp = dpred[:, None]
        dw_out = cache["h_ln"].T @ dp
        dw_skip = cache["x_last"].T @ dp
        db_out = dp.sum(axis=0)
        dh_ln = dp @ params["w_out"].T
        dh, dln_g, dln_b = _layernorm_bwd_np(dh_ln, cache["ln_c"])

        dw_x = np.zeros_like(params["w_x"])
        dw_h = np.zeros_like(params["w_h"])
        db_g = np.zeros_like(params["b_g"])

        for xt, mt, h_prev, z, r, rh, n_val in reversed(cache["steps"]):
            dh_cand = dh * mt
            dh_prev = dh * (1.0 - mt)
            dz = dh_cand * (h_prev - n_val) * z * (1.0 - z)
            dn = dh_cand * (1.0 - z) * (1.0 - n_val * n_val)
            drh = dn @ w_h[:, 2 * h_dim :].T
            dr = drh * h_prev * r * (1.0 - r)
            dg = np.concatenate([dz, dr, dn], axis=1)
            dw_x += xt.T @ dg
            db_g += dg.sum(axis=0)
            dw_h[:, : 2 * h_dim] += h_prev.T @ dg[:, : 2 * h_dim]
            dw_h[:, 2 * h_dim :] += rh.T @ dn
            dh_prev += (
                dh_cand * z + drh * r + dg[:, : 2 * h_dim] @ w_h[:, : 2 * h_dim].T
            )
            dh = dh_prev

        return {
            "w_x": dw_x,
            "w_h": dw_h,
            "b_g": db_g,
            "ln_g": dln_g,
            "ln_b": dln_b,
            "w_skip": dw_skip,
            "w_out": dw_out,
            "b_out": db_out,
        }

    def _loss_and_grads_np(
        self,
        x_ord: np.ndarray,
        m_ord: np.ndarray,
        y_ord: np.ndarray,
        day_group: list[tuple[int, int]],
        params: dict[str, np.ndarray],
    ) -> tuple[float, dict[str, np.ndarray]]:
        total_grads = {k: np.zeros_like(v) for k, v in params.items()}
        losses = []
        for a, b in day_group:
            pred, cache = self._forward_seq_np(x_ord[a:b], m_ord[a:b], params)
            lv, dpred = _day_loss_and_grad_np(pred, y_ord[a:b], self.loss)
            losses.append(lv)
            g = self._backward_seq_np(dpred, cache, params)
            for k in total_grads:
                total_grads[k] += g[k]
        m = max(1, len(losses))
        for k in total_grads:
            total_grads[k] /= m
        return float(np.mean(losses)) if losses else 0.0, total_grads

    def _fit_numpy(self, train: Batch, valid: Batch | None) -> None:
        rng = np.random.default_rng(self.seed)
        x_seq, mask = train.sequence(self.lookback)
        x_seq = _clean_features(x_seq)
        self.n_features = x_seq.shape[2]
        order, slices = _day_slices(train.day)
        x_ord = x_seq[order]
        m_ord = mask[order]
        y_ord, valid_slices = _prepare_targets(train.y[order], slices, self.loss)
        if not valid_slices:
            raise ValueError("训练集中没有满足截面计算条件的有效交易日")

        self.params = self._init_params(self.n_features, rng)
        opt = _AdamW(self.params, self.lr, self.weight_decay, self.grad_clip)
        best_score = -math.inf
        best_params = {k: v.copy() for k, v in self.params.items()}
        stale = 0
        self.history = []

        valid_seq = (
            valid.sequence(self.lookback)
            if (valid is not None and len(valid) > 0)
            else None
        )
        for epoch in range(1, self.epochs + 1):
            batches = _group_day_batches(valid_slices, self.day_batch_size, rng)
            ep_losses = []
            for grp in batches:
                lv, grads = self._loss_and_grads_np(
                    x_ord, m_ord, y_ord, grp, self.params
                )
                opt.step(self.params, grads)
                ep_losses.append(lv)
            train_loss = float(np.mean(ep_losses))
            rec: dict[str, float] = {"epoch": float(epoch), "train_loss": train_loss}
            if valid is not None and valid_seq is not None:
                vp, _ = self._forward_seq_np(
                    _clean_features(valid_seq[0]), valid_seq[1], self.params
                )
                val_ic = float(
                    mean_rank_ic(vp, valid.y, valid.day, valid.col, valid.n_cols)
                )
                rec["valid_ic"] = val_ic
                score = val_ic if math.isfinite(val_ic) else -math.inf
            else:
                score = -train_loss
            self.history.append(rec)
            if score > best_score + 1e-7:
                best_score = score
                best_params = {k: v.copy() for k, v in self.params.items()}
                self.best_epoch = epoch
                stale = 0
            else:
                stale += 1
                if stale >= self.patience:
                    break
        self.params = best_params

    def _fit_mlx(self, train: Batch, valid: Batch | None) -> None:
        import mlx.core as mx

        rng = np.random.default_rng(self.seed)
        x_seq, mask = train.sequence(self.lookback)
        x_seq = _clean_features(x_seq)
        self.n_features = x_seq.shape[2]
        order, slices = _day_slices(train.day)
        x_ord = x_seq[order]
        m_ord = mask[order].astype(np.float32)
        y_ord, valid_slices = _prepare_targets(train.y[order], slices, self.loss)
        if not valid_slices:
            raise ValueError("训练集中没有满足截面计算条件的有效交易日")

        init_np = self._init_params(self.n_features, rng)
        mx_params = {k: mx.array(v.astype(np.float32)) for k, v in init_np.items()}
        mx_m = {k: mx.zeros_like(v) for k, v in mx_params.items()}
        mx_v = {k: mx.zeros_like(v) for k, v in mx_params.items()}
        h_dim = self.hidden
        seq_len = self.lookback
        loss_kind = self.loss

        def seq_pred_mx(params, x_d, m_d):
            b = x_d.shape[0]
            h = mx.zeros((b, h_dim), dtype=mx.float32)
            w_x, w_h, b_g = params["w_x"], params["w_h"], params["b_g"]
            for t in range(seq_len):
                xt = x_d[:, t, :]
                mt = mx.reshape(m_d[:, t], (b, 1))
                gx = xt @ w_x
                gh_zr = h @ w_h[:, : 2 * h_dim]
                z = mx.sigmoid(gx[:, :h_dim] + gh_zr[:, :h_dim] + b_g[:h_dim])
                r = mx.sigmoid(
                    gx[:, h_dim : 2 * h_dim]
                    + gh_zr[:, h_dim : 2 * h_dim]
                    + b_g[h_dim : 2 * h_dim]
                )
                n_val = mx.tanh(
                    gx[:, 2 * h_dim :]
                    + (r * h) @ w_h[:, 2 * h_dim :]
                    + b_g[2 * h_dim :]
                )
                h_cand = (1.0 - z) * n_val + z * h
                h = mt * h_cand + (1.0 - mt) * h
            mu = mx.mean(h, axis=-1, keepdims=True)
            var = mx.mean((h - mu) ** 2, axis=-1, keepdims=True)
            h_ln = ((h - mu) / mx.sqrt(var + 1e-5)) * params["ln_g"] + params["ln_b"]
            return mx.reshape(
                h_ln @ params["w_out"]
                + x_d[:, -1, :] @ params["w_skip"]
                + params["b_out"],
                (-1,),
            )

        def batch_loss_mx(params, xs, ms, ys):
            total = mx.array(0.0, dtype=mx.float32)
            for x_d, m_d, y_d in zip(xs, ms, ys, strict=True):
                pred = seq_pred_mx(params, x_d, m_d)
                if loss_kind == "mse":
                    total = total + mx.mean((pred - y_d) ** 2)
                else:
                    p = pred - mx.mean(pred)
                    y = y_d - mx.mean(y_d)
                    sp = mx.sqrt(mx.sum(p * p) + 1e-8)
                    sy = mx.sqrt(mx.sum(y * y) + 1e-8)
                    total = total - mx.sum(p * y) / (sp * sy)
            return total / len(xs)

        val_and_grad = mx.value_and_grad(batch_loss_mx)
        step_num = 0
        best_score = -math.inf
        best_params = {k: v.copy() for k, v in init_np.items()}
        stale = 0
        self.history = []
        valid_seq = (
            valid.sequence(self.lookback)
            if (valid is not None and len(valid) > 0)
            else None
        )

        for epoch in range(1, self.epochs + 1):
            batches = _group_day_batches(valid_slices, self.day_batch_size, rng)
            ep_losses = []
            for grp in batches:
                xs = [mx.array(x_ord[a:b]) for a, b in grp]
                ms = [mx.array(m_ord[a:b]) for a, b in grp]
                ys = [mx.array(y_ord[a:b]) for a, b in grp]
                lv, grads = val_and_grad(mx_params, xs, ms, ys)
                step_num += 1
                norm_sq = mx.array(0.0, dtype=mx.float32)
                for g in grads.values():
                    norm_sq = norm_sq + mx.sum(g * g)
                norm = mx.sqrt(norm_sq)
                clip_s = (
                    mx.minimum(mx.array(1.0), self.grad_clip / (norm + 1e-12))
                    if self.grad_clip > 0
                    else mx.array(1.0)
                )
                c1 = 1.0 - 0.9**step_num
                c2 = 1.0 - 0.999**step_num
                for k in mx_params:
                    g = grads[k] * clip_s
                    p = mx_params[k]
                    if self.weight_decay > 0.0 and p.ndim >= 2:
                        p = p * (1.0 - self.lr * self.weight_decay)
                    mx_m[k] = 0.9 * mx_m[k] + 0.1 * g
                    mx_v[k] = 0.999 * mx_v[k] + 0.001 * (g * g)
                    mx_params[k] = p - self.lr * (mx_m[k] / c1) / (
                        mx.sqrt(mx_v[k] / c2) + 1e-8
                    )
                mx.eval(lv, mx_params, mx_m, mx_v)
                ep_losses.append(float(lv.item()))

            self.params = {
                k: np.array(v, dtype=np.float64) for k, v in mx_params.items()
            }
            train_loss = float(np.mean(ep_losses))
            rec: dict[str, float] = {"epoch": float(epoch), "train_loss": train_loss}
            if valid is not None and valid_seq is not None:
                vp, _ = self._forward_seq_np(
                    _clean_features(valid_seq[0]), valid_seq[1], self.params
                )
                val_ic = float(
                    mean_rank_ic(vp, valid.y, valid.day, valid.col, valid.n_cols)
                )
                rec["valid_ic"] = val_ic
                score = val_ic if math.isfinite(val_ic) else -math.inf
            else:
                score = -train_loss
            self.history.append(rec)
            if score > best_score + 1e-7:
                best_score = score
                best_params = {k: v.copy() for k, v in self.params.items()}
                self.best_epoch = epoch
                stale = 0
            else:
                stale += 1
                if stale >= self.patience:
                    break
        self.params = best_params

    def _fit_torch(self, train: Batch, valid: Batch | None) -> None:
        self._fit_numpy(train, valid)

    def predict(self, batch: Batch) -> np.ndarray:
        if not isinstance(batch, Batch):
            raise TypeError("TemporalGRU.predict 需要 Batch（以获取因果历史序列）")
        if len(batch) == 0:
            return np.empty(0, dtype=np.float64)
        x_seq, mask = batch.sequence(self.lookback)
        pred, _ = self._forward_seq_np(_clean_features(x_seq), mask, self.params)
        return pred

    def feature_importance(self) -> np.ndarray:
        if "w_x" not in self.params:
            return np.zeros(self.n_features, dtype=np.float64)
        imp = np.linalg.norm(self.params["w_x"], axis=1) + np.abs(
            self.params["w_skip"].ravel()
        )
        total = float(imp.sum())
        return imp / total if total > 0 else imp
