"""每 tab 一个 spawn 常驻进程；调度线程只落盘与转发事件。"""

import logging
import logging.handlers
import multiprocessing as mp
import os
import queue
import resource
import shutil
import signal
import sys
import threading
import time
import uuid
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from ashare.factor import groupbt
from ashare.factor.library import RESEARCH_FIELDS
from ashare.ledger import code_version

from .analysis import SignalDiagnostics, evaluate_signals, run_variant
from .config import (
    expand_settings,
    job_concurrency,
    max_workers,
    ops_threads,
    parallel_budget,
)
from .language import parse
from .workers import PendingFinishes, start_worker

LOG = logging.getLogger("ashare.platform")


def configure_logging(root):
    directory = Path(root) / "logs"
    directory.mkdir(exist_ok=True, parents=True)
    logger = logging.getLogger("ashare.platform")
    if not logger.handlers:
        handler = logging.handlers.RotatingFileHandler(
            directory / "platform.log", maxBytes=4 << 20, backupCount=3
        )
        handler.setFormatter(
            logging.Formatter("%(asctime)s %(process)d %(levelname)s %(message)s")
        )
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False


class PanelCache:
    """只读 mmap 按字段缓存，整个 tab 的数据版本固定；没有调用写数据接口。"""

    def __init__(self, root, *, include_actions=True):
        import ashare.data

        self.data = ashare.data.open(root)
        self.include_actions = include_actions
        meta = self.data.panel([], include_actions=include_actions)
        available = np.asarray(meta.dates)
        allowed = available[available < groupbt.VALIDATION[1]]
        if not len(allowed):
            raise ValueError("研究窗口没有数据")
        self.end = str(allowed[-1])
        self.dates, self.symbols = allowed, meta.symbols
        self.version = meta.version
        self.arrays = {}
        self.diagnostics = {}
        self.context = {}  # 与表达式无关的只读上下文（回测的证券简称、日历等）

    @property
    def shape(self):
        return len(self.dates), len(self.symbols)

    def ensure(self, fields):
        fields = set(fields)
        wanted = fields - self.arrays.keys()
        raw = wanted - {"industry_l1", "benchmark_open", "benchmark_close"}
        if "industry_l1" in wanted and "industry" not in self.arrays:
            raw.add("industry")
        if raw:
            kwargs = {"end": self.end}
            if not getattr(self, "include_actions", True):
                kwargs["include_actions"] = False
            panel = self.data.panel(sorted(raw), **kwargs)
            self.arrays.update({name: panel[name] for name in raw})
        if "industry_l1" in wanted:
            a = self.arrays["industry"].astype(np.int64)
            a[a <= 0] = -1
            self.arrays["industry_l1"] = a
        benchmark = wanted & {"benchmark_open", "benchmark_close"}
        if benchmark:
            import polars as pl

            frame = self.data.table(
                "index_daily", end=self.end, symbols=["000300.SH"]
            ).collect()
            for name in benchmark:
                prices = frame.select(
                    "date", pl.col(name.removeprefix("benchmark_"))
                ).rows()
                lookup = dict(prices)
                self.arrays[name] = np.array(
                    [lookup.get(day, np.nan) for day in self.dates]
                )
        for value in self.arrays.values():
            value.flags.writeable = False
        if RESEARCH_FIELDS.keys() & fields:
            self.version = self.data.research_version

    def __getitem__(self, name):
        return self.arrays[name]

    def version_for(self, expression):
        """同批多个表达式可使用不同来源。价格表达式继续使用原行情版本。"""
        if RESEARCH_FIELDS.keys() & expression.fields:
            return self.data.research_version
        return self.data.version


def rss_bytes():
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return value if sys.platform == "darwin" else value * 1024


def prepare_signals(runs, panel, folder, progress):
    """同摘要只求值一次，配置变体及两个窗口共享只读信号文件。"""
    folder.mkdir(parents=True, exist_ok=True)
    panel.diagnostics.clear()
    expressions = [parse(run["source"])[0].expression for run in runs]
    panel.ensure(set(groupbt.FIELDS).union(*(e.fields for e in expressions)))
    prepared = {}
    evaluated = iter(evaluate_signals({e.digest: e for e in expressions}, panel))
    for index, expression in enumerate(expressions):
        progress(index, "evaluate")
        if expression.digest not in prepared:
            digest, alpha = next(evaluated)
            assert digest == expression.digest
            path = folder / f"{expression.digest}.npy"
            np.save(path, alpha, allow_pickle=False)
            prepared[expression.digest] = str(path)
            del alpha
        runs[index] = dict(
            runs[index],
            signal=prepared[expression.digest],
            ordinal=index,
            base_version=panel.data.version,
            signal_version=panel.version_for(expression),
        )
        progress(index, "prepared")
    return runs


def calculate_run(run, panel, job, outgoing, backtests=None, backtest_seconds=None):
    started = time.perf_counter()
    if "base_version" in run and panel.data.version != run["base_version"]:
        raise RuntimeError("行情版本已变化，不能与旧信号混合回测，请重新提交")
    alpha = np.load(run["signal"], mmap_mode="r", allow_pickle=False)
    timings = {}
    summary, arrays = run_variant(
        None,
        panel,
        run["settings"],
        lambda phase: outgoing.put(
            (job, "progress", {"ordinal": run["ordinal"], "phase": phase})
        ),
        signal=alpha,
        timings=timings,
        diagnostics=panel.diagnostics.setdefault(
            (run["signal"], run["settings"]["universe"], run["settings"]["trade_at"]),
            SignalDiagnostics(),
        ),
        backtests=backtests,
    )
    if backtest_seconds is not None:
        timings["shared.backtest"] = backtest_seconds
    return dict(
        run=run["id"],
        summary=summary,
        arrays=arrays,
        elapsed=time.perf_counter() - started + (backtest_seconds or 0.0),
        data_version=run.get("signal_version", panel.version),
        timings=timings,
    )


def calculate_many(runs, panel, job, outgoing, parallel):
    """同一任务显式共享行情计算；信号按文件身份复用，结束后全部释放。"""
    signals, factors, configurations = {}, [], []
    for run in runs:
        path = run["signal"]
        if path not in signals:
            signals[path] = np.load(path, mmap_mode="r", allow_pickle=False)
        for part, window in (("is", groupbt.IS), ("validation", groupbt.VALIDATION)):
            options = {k: v for k, v in run["settings"].items() if k != "benchmark"}
            if part == "validation":
                options["sub_universes"] = False
            configurations.append(options | {"window": window, "record_holdings": True})
            factors.append(signals[path])
    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=parallel) as executor:
        ready, futures = {}, []

        def publish(i, backtests, seconds):
            result = calculate_run(runs[i], panel, job, outgoing, backtests, seconds)
            outgoing.put((job, "result", result))

        def completed(index, result):
            ready[index] = result
            i = index // 2
            if 2 * i in ready and 2 * i + 1 in ready:
                backtests = {"is": ready.pop(2 * i), "validation": ready.pop(2 * i + 1)}
                futures.append(
                    executor.submit(publish, i, backtests, time.perf_counter() - start)
                )

        groupbt.run_many(
            factors,
            panel,
            configurations,
            workers=parallel,
            on_result=completed,
            executor=executor,
        )
        for future in as_completed(futures):
            future.result()


_CHILD = None


def init_child(data_root, fields, outgoing):
    global _CHILD
    import panelops

    panelops.set_num_threads(1)
    panel = PanelCache(data_root)
    panel.ensure(fields)
    _CHILD = (panel, outgoing)


def child_run(run, job):
    panel, outgoing = _CHILD
    result = calculate_run(run, panel, job, outgoing)
    outgoing.put((job, "memory", {"pid": os.getpid(), "rss": rss_bytes()}))
    return result


def _run_children(runs, job, children, panel, data_root, outgoing):
    # 每个 Future 都持有完整结果，发送后及时释放，不带到下一次任务。
    with ProcessPoolExecutor(
        max_workers=children,
        mp_context=mp.get_context("spawn"),
        initializer=init_child,
        # 子进程只读已算好的信号。不要重复加载财报和资金流，也不要覆盖父进程的信号版本。
        initargs=(data_root, set(panel.arrays) - RESEARCH_FIELDS.keys(), outgoing),
    ) as executor:
        pending = {executor.submit(child_run, run, job) for run in runs}
        for future in as_completed(pending):
            pending.remove(future)
            outgoing.put((job, "result", future.result()))
            del future


def worker_main(incoming, outgoing, data_root, result_root, concurrency, mode):
    # 独立进程组保证取消时协调进程和所有子进程一起回收。
    os.setsid()
    configure_logging(result_root)
    import panelops

    panelops.set_num_threads(ops_threads())
    panel = None
    while True:
        message = incoming.get()
        if message is None:
            break
        job, runs, children, parallel = message
        started = time.perf_counter()
        try:
            if panel is None:
                panel = PanelCache(data_root)
            before = time.perf_counter()
            runs = prepare_signals(
                runs,
                panel,
                Path(result_root) / "work" / job,
                lambda index, phase, current=job: outgoing.put(
                    (current, "progress", {"ordinal": index, "phase": phase})
                ),
            )
            evaluate_seconds = time.perf_counter() - before
            if mode == "processes" and children >= 2:
                _run_children(runs, job, children, panel, data_root, outgoing)
            else:
                calculate_many(
                    runs, panel, job, outgoing, parallel if mode == "threads" else 1
                )
            elapsed = time.perf_counter() - started
            LOG.info(
                "任务完成 mode=%s variants=%d elapsed=%.3f evaluation=%.3f peak_rss=%d fields=%d children=%d",
                mode,
                len(runs),
                elapsed,
                evaluate_seconds,
                rss_bytes(),
                len(panel.arrays),
                children,
            )
            outgoing.put(
                (
                    job,
                    "complete",
                    {
                        "elapsed": elapsed,
                        "evaluation_seconds": evaluate_seconds,
                        "rss": rss_bytes(),
                    },
                )
            )
        except Exception:
            LOG.exception("任务失败 job=%s", job)
            outgoing.put(
                (
                    job,
                    "failed",
                    {
                        "message": "运行失败，请稍后重试",
                        "elapsed": time.perf_counter() - started,
                    },
                )
            )
        finally:
            # 诊断只供本次任务的多个变体共享，面板字段继续复用。
            if panel is not None:
                panel.diagnostics.clear()


class Manager:
    def __init__(
        self,
        store,
        *,
        limit=None,
        data_root=None,
        concurrency=None,
        mode=None,
        idle_seconds=None,
    ):
        self.store, self.data_root = store, data_root
        self.limit = max_workers() if limit is None else limit
        self.concurrency = (
            max(1, min(8, concurrency)) if concurrency else parallel_budget()
        )
        self.mode = mode or os.environ.get("ASHARE_PLATFORM_EXECUTOR", "threads")
        if self.mode not in ("threads", "processes"):
            raise ValueError("运行模式须为 threads 或 processes")
        self.idle_seconds = (
            float(os.environ.get("ASHARE_PLATFORM_IDLE_SECONDS", "60"))
            if idle_seconds is None
            else idle_seconds
        )
        self.context = mp.get_context("spawn")
        self.tabs = {}
        self.unfinished = PendingFinishes()
        self.lock = threading.RLock()
        self.stopping = threading.Event()
        self.monitor = threading.Thread(
            target=self._monitor, daemon=True, name="platform-results"
        )
        self.store.recover()
        self.monitor.start()

    def create_tab(self, tab=None):
        with self.lock:
            key = tab or uuid.uuid4().hex
            if key not in self.tabs:
                self.tabs[key] = {
                    "job": None,
                    "last_job": None,
                    "process": None,
                    "input": None,
                    "output": None,
                    "pending": None,
                    "slots": 0,
                    "parallel": 0,
                    "idle_at": time.monotonic(),
                }
            return key

    def submit(self, tab, source, settings, name):
        variants = parse(source)
        configs = expand_settings(settings, len(variants))
        pairs = [(v, c) for c in configs for v in variants]
        with self.lock:
            if tab not in self.tabs:
                raise ValueError("研究 tab 已关闭，请重新打开")
            state = self.tabs[tab]
            if state["job"]:
                raise ValueError("当前 tab 正在运行，请完成或取消后重试")
            job, runs = self.store.begin(
                tab, name, pairs, code_version(Path(__file__).parent)
            )
            state.update(job=job, last_job=job, started=time.monotonic(), pending=runs)
            try:
                self.store.event(job, {"kind": "queued"})
            except Exception:
                self._abort(state)
                raise
            self._schedule()
            return job

    def _schedule(self):
        pending = sorted(
            (s for s in self.tabs.values() if s["pending"]), key=lambda s: s["started"]
        )
        for state in pending:
            if self.unfinished.items:
                return
            try:
                self._dispatch(state)
            except Exception:
                LOG.exception("调度失败 job=%s", state["job"])
                self._abort(state)

    def _dispatch(self, state):
        # 协调进程和计算名额分别记账。已有任务的线程数在执行途中无法调小。
        peers = [s for s in self.tabs.values() if s is not state]
        available = self.limit - sum(s["slots"] for s in peers if s["job"])
        if available <= 0:
            return
        remaining = self.concurrency - sum(s["parallel"] for s in peers)
        if remaining <= 0 and (
            state["process"] is not None
            or any(s["pending"] and s["process"] is not None for s in peers)
        ):
            # 只预热下一项，避免等待中的每个 tab 都启动一个解释器。
            return
        for other in peers:
            if not other["job"] and other["process"]:
                self._stop_process(other)
        if state["process"] is None:
            process, incoming, outgoing = start_worker(
                self.context,
                worker_main,
                self.data_root,
                str(self.store.root),
                self.concurrency,
                self.mode,
            )
            state.update(process=process, input=incoming, output=outgoing)
            state["slots"] = 1
        if remaining <= 0:
            # 协调进程可提前启动，但没有名额时不发送任务或加载面板。
            return
        others = sum(bool(s["job"]) for s in peers)
        # 同时打开的 tab 可以并行开始首次计算。单 tab 仍可用满整机预算。
        contenders = min(
            self.limit - 1, sum(bool(s["job"]) or s["last_job"] is None for s in peers)
        )
        parallel = min(
            remaining,
            job_concurrency(self.concurrency, len(state["pending"]), contenders),
        )
        children = 0
        if self.mode == "processes":
            parallel = min(parallel, max(1, available - 1))
            if parallel >= 2:
                children = parallel
        state.update(slots=1 + children, parallel=parallel)
        LOG.info(
            "调度 job=%s variants=%d parallel=%d budget=%d other_jobs=%d ops_threads=%d mode=%s",
            state["job"],
            len(state["pending"]),
            parallel,
            self.concurrency,
            others,
            ops_threads(),
            self.mode,
        )
        state["input"].put((state["job"], state["pending"], children, parallel))
        state["pending"] = None

    def _stop_process(self, state):
        process = state["process"]
        if process is not None:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except (ProcessLookupError, PermissionError):
                process.terminate()
            process.join(timeout=2)
            if process.is_alive():
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    process.kill()
                process.join(timeout=2)
            for key in ("input", "output"):
                state[key].cancel_join_thread()
                state[key].close()
            state.update(process=None, input=None, output=None, slots=0)

    def _finish(self, state, status, elapsed=None):
        self._record_finish(state["job"], status, elapsed)
        self._release(state)

    def _record_finish(self, job, status, elapsed):
        # 事件先写、再标结束：状态一离开 running，这个任务的事件就已经全了。原来顺序相反，
        # 轮询到「已结束」立刻读事件的调用方偶尔漏掉最后这条（2026-11-14 ci-local 上
        # test_benchmark_switch_recomputes_display_only 失败一次）。
        self.store.event(
            job,
            {
                "kind": "memory",
                "pid": os.getpid(),
                "rss": rss_bytes(),
                "role": "server",
            },
        )
        self.store.finish(job, status, elapsed)

    def _release(self, state):
        job = state["job"]
        shutil.rmtree(self.store.root / "work" / job, ignore_errors=True)
        state.update(
            job=None,
            pending=None,
            slots=1 if state["process"] else 0,
            parallel=0,
            idle_at=time.monotonic(),
        )

    def _abort(self, state, status="failed"):
        self._stop_process(state)
        if state["job"]:
            elapsed = time.monotonic() - state["started"]
            self.unfinished.record(self._record_finish, state["job"], status, elapsed)
            self._release(state)

    def cancel(self, job):
        with self.lock:
            for state in self.tabs.values():
                if state["job"] == job:
                    self._abort(state, "cancelled")
                    return True
        return False

    def close_tab(self, tab):
        with self.lock:
            state = self.tabs.get(tab)
            if state is None:
                return
            if state["job"]:
                self.cancel(state["job"])
            self._stop_process(state)
            del self.tabs[tab]

    def _monitor(self):
        while not self.stopping.wait(0.05):
            with self.lock:
                self.unfinished.retry(self._record_finish)
                for state in list(self.tabs.values()):
                    process = state["process"]
                    if process is None:
                        continue
                    try:
                        while True:
                            job, kind, payload = state["output"].get_nowait()
                            if state["job"] != job:
                                continue
                            if kind == "result":
                                try:
                                    self.store.save(**payload)
                                finally:
                                    del payload
                            elif kind in ("complete", "failed"):
                                self.store.event(job, {"kind": "timing", **payload})
                                self._finish(
                                    state, kind, time.monotonic() - state["started"]
                                )
                            else:
                                self.store.event(job, {"kind": kind, **payload})
                    except queue.Empty:
                        pass
                    except Exception:
                        LOG.exception("结果落盘失败")
                        self._abort(state)
                    if state["process"] is not None and not process.is_alive():
                        self._abort(state)
                    if (
                        state["process"]
                        and not state["job"]
                        and time.monotonic() - state["idle_at"] >= self.idle_seconds
                    ):
                        self._stop_process(state)
                self._schedule()

    @property
    def running(self):
        with self.lock:
            return sum(bool(s["job"]) for s in self.tabs.values())

    def close(self):
        self.stopping.set()
        self.monitor.join(timeout=5)
        for tab in list(self.tabs):
            self.close_tab(tab)
