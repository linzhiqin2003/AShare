"""SQLite WAL 元数据、可续传事件和逐试验 NPZ；SQL 值始终使用绑定参数。"""

import hashlib
import json
import logging
import sqlite3
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import wait as wait_futures
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from .analysis import checks
from .holdings import archive_arrays, write_archive

LOG = logging.getLogger(__name__)
EVENT_PAGE = 128
_HOLDINGS_BYTES = 64 << 20  # 包括写入中的持仓数组。单个超大档案只允许独占。


def dumps(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _correlation(dates, x, other, y):
    # 只有日期轴完全相同且严格递增时，交集才是两边的原顺序。
    # 旧档案可能缺日、乱序或重复，仍按 intersect1d 取每个日期的首次记录。
    dates = np.asarray(dates)
    if not (
        dates.ndim == 1
        and x.shape == y.shape == dates.shape
        and dates.dtype == other.dtype
        and dates.dtype.kind in "USiu"
        and np.array_equal(dates, other)
        and np.all(dates[1:] > dates[:-1])
    ):
        _, ix, iy = np.intersect1d(dates, other, return_indices=True)
        x, y = x[ix], y[iy]
    valid = np.isfinite(x) & np.isfinite(y)
    if valid.sum() < 3:
        return None
    x, y = x[valid], y[valid]
    if np.std(x) == 0 or np.std(y) == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


class _HoldingsWrite:
    """入队不等于提交成功。登记完成前不持有 Store 或持仓数组。"""

    __slots__ = ("condition", "job")

    def __init__(self, condition):
        self.condition = condition
        self.job = None

    def __call__(self):
        # 只有提前取到任务的线程需要等提交结果。提交端只发布一次
        # 完整的任务元组，失败时留空，拒绝的任务不会更改预算。
        job = self.job
        if job is None:
            with self.condition:
                job = self.job
            if job is None:
                return
        owner, run, path, holdings, size = job
        temporary = path.with_name(f"{run}.tmp")
        try:
            write_archive(temporary, holdings)
            temporary.replace(path)
        except Exception:
            LOG.exception("持仓档案写入失败 run=%s", run)
            temporary.unlink(missing_ok=True)
        finally:
            with self.condition:
                owner._pending.pop(run, None)
                owner._pending_bytes -= size
                self.condition.notify_all()


class Store:
    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "series").mkdir(exist_ok=True)
        (self.root / "holdings").mkdir(exist_ok=True)
        # 持仓档案约 0.2 s/变体，只有打开持仓页才读：放到后台写，读取时等它写完。
        self._writer = ThreadPoolExecutor(max_workers=2, thread_name_prefix="holdings")
        self._pending = {}
        self._pending_lock = threading.Condition()
        self._pending_bytes = 0
        with self.connect() as db:
            db.executescript("""
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS entries(
                    id TEXT PRIMARY KEY, expression_id TEXT NOT NULL,
                    name TEXT NOT NULL, source TEXT NOT NULL, settings TEXT NOT NULL,
                    category TEXT NOT NULL DEFAULT '自定义', status TEXT NOT NULL DEFAULT 'pending',
                    latest TEXT, sharpe REAL, validation REAL, turnover REAL, fitness REAL,
                    annual_return REAL, drawdown REAL, coverage REAL, updated REAL NOT NULL);
                CREATE INDEX IF NOT EXISTS entry_expression ON entries(expression_id);
                CREATE INDEX IF NOT EXISTS entry_sort ON entries(sharpe, id);
                CREATE TABLE IF NOT EXISTS jobs(id TEXT PRIMARY KEY, tab TEXT NOT NULL,
                    status TEXT NOT NULL, total INTEGER NOT NULL, created REAL NOT NULL, elapsed REAL);
                CREATE TABLE IF NOT EXISTS runs(id TEXT PRIMARY KEY, job TEXT NOT NULL,
                    entry TEXT NOT NULL, ordinal INTEGER NOT NULL, label TEXT NOT NULL,
                    status TEXT NOT NULL, summary TEXT, version TEXT NOT NULL, data_version TEXT,
                    elapsed REAL, FOREIGN KEY(entry) REFERENCES entries(id));
                CREATE INDEX IF NOT EXISTS run_job ON runs(job, ordinal);
                CREATE TABLE IF NOT EXISTS events(seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    job TEXT NOT NULL, payload TEXT NOT NULL);
                CREATE INDEX IF NOT EXISTS event_job ON events(job, seq);
            """)
            for table, additions in {
                "entries": {
                    "family": "TEXT NOT NULL DEFAULT ''",
                    "t": "REAL",
                    "margin": "REAL",
                    "holding_days": "REAL",
                },
                "runs": {"benchmark": "TEXT", "holdings_expected": "INTEGER"},
            }.items():
                columns = {row[1] for row in db.execute(f"PRAGMA table_info({table})")}
                for name, kind in additions.items():
                    if name not in columns:
                        db.execute(f"ALTER TABLE {table} ADD COLUMN {name} {kind}")
            from .language import family_id, parse

            for row in db.execute(
                "SELECT id,source,expression_id FROM entries WHERE family=''"
            ).fetchall():
                try:
                    family = family_id(parse(row["source"])[0].expression)
                except ValueError:
                    family = row["expression_id"]
                db.execute(
                    "UPDATE entries SET family=? WHERE id=?", (family, row["id"])
                )
            db.execute("""UPDATE entries SET t=(SELECT json_extract(summary,'$.is.t') FROM runs WHERE id=entries.latest),
                       margin=(SELECT json_extract(summary,'$.is.margin') FROM runs WHERE id=entries.latest)
                       WHERE latest IS NOT NULL AND (t IS NULL OR margin IS NULL)""")
            db.execute("CREATE INDEX IF NOT EXISTS entry_family ON entries(family)")

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.root / "platform.sqlite3", timeout=30)
        try:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA foreign_keys=ON")
            with db:
                yield db
        finally:
            db.close()

    def recover(self):
        with self.connect() as db:
            jobs = db.execute("SELECT id FROM jobs WHERE status='running'").fetchall()
        for job in jobs:
            self.finish(job["id"], "interrupted")

    def begin(self, tab, name, variants, version):
        from .language import family_id, registry

        registered = {factor.expression.digest for factor in registry().values()}
        job = uuid.uuid4().hex
        runs = []
        with self.connect() as db:
            db.execute(
                "INSERT INTO jobs VALUES(?,?,?,?,?,NULL)",
                (job, tab, "running", len(variants), time.time()),
            )
            for i, (variant, settings) in enumerate(variants):
                config = dumps(
                    dict(
                        sorted(
                            (k, v)
                            for k, v in settings.items()
                            if k != "benchmark" and not (k == "rebalance" and v == 1)
                        )
                    )
                )
                expression_id = variant.expression.digest
                entry = hashlib.sha256((expression_id + config).encode()).hexdigest()
                run = uuid.uuid4().hex
                label = " · ".join(
                    (
                        *variant.parameters,
                        settings["group_neutralize"] or "无",
                        f"调仓{settings.get('rebalance', 1)}天",
                    )
                )
                db.execute(
                    """INSERT INTO entries(id,expression_id,name,source,settings,updated)
                              VALUES(?,?,?,?,?,?) ON CONFLICT(id) DO NOTHING""",
                    (entry, expression_id, name, variant.source, config, time.time()),
                )
                db.execute(
                    "UPDATE entries SET family=? WHERE id=?",
                    (family_id(variant.expression), entry),
                )
                if expression_id in registered:
                    db.execute(
                        "UPDATE entries SET category='登记因子' WHERE id=?", (entry,)
                    )
                # 名字属于表达式，不把配置拼进名字；修改同步到同表达式的所有配置。
                db.execute(
                    "UPDATE entries SET name=? WHERE expression_id=?",
                    (name, expression_id),
                )
                db.execute(
                    "INSERT INTO runs(id,job,entry,ordinal,label,status,summary,version,data_version,elapsed,benchmark) VALUES(?,?,?,?,?,'running',NULL,?,NULL,NULL,?)",
                    (
                        run,
                        job,
                        entry,
                        i,
                        label,
                        dumps(version),
                        settings.get("benchmark"),
                    ),
                )
                runs.append(
                    {
                        "id": run,
                        "entry": entry,
                        "label": label,
                        "source": variant.source,
                        "settings": settings,
                    }
                )
            self._event(db, job, {"kind": "started", "total": len(runs)})
        return job, runs

    def rename_tab(self, tab, name):
        """重命名最近一次运行的表达式，同一表达式的配置条目同步。"""
        with self.connect() as db:
            db.execute(
                """UPDATE entries SET name=? WHERE expression_id IN (
                    SELECT e.expression_id FROM entries e JOIN runs r ON r.entry=e.id
                    WHERE r.job=(SELECT id FROM jobs WHERE tab=? ORDER BY created DESC LIMIT 1))""",
                (name, tab),
            )

    @staticmethod
    def _event(db, job, payload):
        db.execute("INSERT INTO events(job,payload) VALUES(?,?)", (job, dumps(payload)))

    def event(self, job, payload):
        with self.connect() as db:
            self._event(db, job, payload)

    def poll_events(self, job, after):
        """用同一个 SQLite 读视图取任务状态和事件，空页也能区分运行中和已结束。"""
        status, batch = None, []
        with self.connect() as db:
            for row in db.execute(
                """SELECT j.status,e.seq,e.payload FROM jobs j
                   LEFT JOIN events e ON e.job=j.id AND e.seq>?
                   WHERE j.id=? ORDER BY e.seq LIMIT ?""",
                (after, job, EVENT_PAGE),
            ):
                status = row["status"]
                if row["seq"] is not None:
                    batch.append({"id": row["seq"], **json.loads(row["payload"])})
        return status, batch

    def events(self, job, after):
        return self.poll_events(job, after)[1]

    def trials(self):
        with self.connect() as db:
            return db.execute("SELECT count(*) FROM entries").fetchone()[0]

    def correlations(self, entry, dates, pnl, job=None, *, family=None):
        with self.connect() as db:
            rows = db.execute(
                """SELECT e.id,e.name,e.latest,e.sharpe FROM entries e
                   WHERE e.latest IS NOT NULL AND e.id!=?
                   AND e.family != coalesce(?, (SELECT family FROM entries WHERE id=?))
                   AND NOT EXISTS (SELECT 1 FROM runs r WHERE r.entry=e.id AND r.job=?)""",
                (entry, family, entry, job),
            ).fetchall()
        values = []
        for row in rows:
            with np.load(
                self.root / "series" / f"{row['latest']}.npz", allow_pickle=False
            ) as old:
                value = _correlation(
                    dates, pnl, old["is.dates"], old["is.pnl.long_short"]
                )
                if value is None:
                    continue
                values.append(
                    {
                        "entry": row["id"],
                        "name": row["name"],
                        "value": value,
                        "sharpe": row["sharpe"],
                    }
                )
        return sorted(values, key=lambda r: -abs(r["value"]))

    def save(self, run, summary, arrays, elapsed, data_version, timings=None):
        started = time.perf_counter()
        with self.connect() as db:
            row = db.execute("SELECT * FROM runs WHERE id=?", (run,)).fetchone()
            if not row or row["status"] != "running":
                return False
        correlation = self.correlations(
            row["entry"], arrays["is.dates"], arrays["is.pnl.long_short"], row["job"]
        )
        summary["correlations"] = correlation[:20]
        summary["checks"] = checks(summary, self.trials(), correlation)
        summary["trial_count"] = self.trials()
        holdings = archive_arrays(arrays)
        if holdings:
            self._write_holdings_later(run, holdings)
        path = self.root / "series" / f"{run}.npz"
        temporary = path.with_suffix(".tmp")
        with temporary.open("wb") as stream:
            np.savez_compressed(stream, **arrays)
        temporary.replace(path)
        a = summary["is"]
        status = (
            "fail" if any(r["status"] == "fail" for r in summary["checks"]) else "pass"
        )
        with self.connect() as db:
            db.execute(
                "UPDATE runs SET status='complete',summary=?,elapsed=?,data_version=?,holdings_expected=? WHERE id=?",
                (dumps(summary), elapsed, data_version, bool(holdings), run),
            )
            db.execute(
                """UPDATE entries SET latest=?,status=?,sharpe=?,validation=?,turnover=?,fitness=?,
                       annual_return=?,drawdown=?,coverage=?,updated=? WHERE id=?""",
                (
                    run,
                    status,
                    a["sharpe"],
                    summary["validation"]["sharpe"],
                    a["turnover"],
                    a["fitness"],
                    a["return"],
                    a["maxdrawdown"],
                    a["coverage"],
                    time.time(),
                    row["entry"],
                ),
            )
            db.execute(
                "UPDATE entries SET t=?,margin=?,holding_days=? WHERE id=?",
                (a["t"], a["margin"], a.get("holding_days"), row["entry"]),
            )
            self._event(
                db,
                row["job"],
                {"kind": "variant", "run": run, "ordinal": row["ordinal"]},
            )
        if timings is not None:
            self.event(
                row["job"],
                {
                    "kind": "stages",
                    "ordinal": row["ordinal"],
                    "seconds": timings | {"persistence": time.perf_counter() - started},
                },
            )
        return True

    def _write_holdings_later(self, run, holdings):
        path = self.root / "holdings" / f"{run}.npz"
        size = sum(v.nbytes for v in holdings.values())
        task = _HoldingsWrite(self._pending_lock)
        job = (self, run, path, holdings, size)
        with self._pending_lock:
            while self._pending and self._pending_bytes + size > _HOLDINGS_BYTES:
                self._pending_lock.wait()
            total = self._pending_bytes + size
            self._pending[run] = self._writer.submit(task)
            self._pending_bytes = total
            task.job = job

    def wait_holdings(self, run=None, timeout=60):
        """等某个（或全部）后台持仓档案写完；读持仓和关闭服务前调用。"""
        with self._pending_lock:
            futures = (
                list(self._pending.values())
                if run is None
                else [f for f in [self._pending.get(run)] if f is not None]
            )
        if futures:
            _, pending = wait_futures(futures, timeout=timeout)
            return not pending
        return True

    def close(self):
        self.wait_holdings()
        self._writer.shutdown(wait=True)

    def finish(self, job, status, elapsed=None):
        if status == "complete":
            # 结束时刷新独立因子的相关性；同批和数值参数同族始终排除。
            with self.connect() as db:
                completed = db.execute(
                    "SELECT id,entry,summary FROM runs WHERE job=? AND status='complete'",
                    (job,),
                ).fetchall()
            trials = self.trials()
            for row in completed:
                # completed 已按状态筛选，文件名只取库内 ID。关闭本次试验的
                # 归档后再扫描对照组，只读相关性用到的两列。
                with np.load(
                    self.root / "series" / f"{row['id']}.npz", allow_pickle=False
                ) as file:
                    dates, pnl = file["is.dates"], file["is.pnl.long_short"]
                summary = json.loads(row["summary"])
                correlation = self.correlations(row["entry"], dates, pnl, job)
                summary.update(
                    correlations=correlation[:20],
                    checks=checks(summary, trials, correlation),
                    trial_count=trials,
                )
                entry_status = (
                    "fail"
                    if any(c["status"] == "fail" for c in summary["checks"])
                    else "pass"
                )
                with self.connect() as db:
                    db.execute(
                        "UPDATE runs SET summary=? WHERE id=?",
                        (dumps(summary), row["id"]),
                    )
                    db.execute(
                        "UPDATE entries SET status=? WHERE id=? AND latest=?",
                        (entry_status, row["entry"], row["id"]),
                    )
        with self.connect() as db:
            changed = db.execute(
                "UPDATE jobs SET status=?,elapsed=? WHERE id=? AND status='running'",
                (status, elapsed, job),
            )
            if not changed.rowcount:
                return
            db.execute(
                "UPDATE runs SET status=? WHERE job=? AND status='running'",
                (status, job),
            )
            self._event(db, job, {"kind": status, "elapsed": elapsed})

    def job(self, job):
        with self.connect() as db:
            row = db.execute("SELECT * FROM jobs WHERE id=?", (job,)).fetchone()
            if row is None:
                return None
            runs = db.execute(
                """SELECT r.id,r.ordinal,r.label,r.status,r.summary,r.elapsed,r.benchmark,e.settings
                                 FROM runs r JOIN entries e ON e.id=r.entry WHERE job=? ORDER BY ordinal""",
                (job,),
            ).fetchall()
        return dict(row) | {
            "runs": [
                dict(r)
                | {
                    "summary": json.loads(r["summary"]) if r["summary"] else None,
                    "settings": json.loads(r["settings"])
                    | ({"benchmark": r["benchmark"]} if r["benchmark"] else {}),
                }
                for r in runs
            ]
        }

    @contextmanager
    def open_series(self, run):
        """按需解压已完成试验的单个成员，调用方在上下文内取值。"""
        # ID 来自数据库；不允许用户提供任意文件路径。
        with self.connect() as db:
            row = db.execute("SELECT status FROM runs WHERE id=?", (run,)).fetchone()
        if row is None or row["status"] != "complete":
            yield None
            return
        with np.load(self.root / "series" / f"{run}.npz", allow_pickle=False) as file:
            yield file

    def series(self, run):
        with self.open_series(run) as file:
            if file is None:
                return None
            return {k: file[k] for k in file.files}

    def best(self):
        from .language import registry

        with self.connect() as db:
            names = {
                r[0]: r[1]
                for r in db.execute(
                    "SELECT name,max(sharpe) FROM entries GROUP BY name HAVING max(sharpe) IS NOT NULL"
                )
            }
            expressions = dict(
                db.execute(
                    "SELECT expression_id,max(sharpe) FROM entries GROUP BY expression_id HAVING max(sharpe) IS NOT NULL"
                )
            )
        for factor in registry().values():
            if factor.expression.digest in expressions:
                names[factor.name] = max(
                    names.get(factor.name, -float("inf")),
                    expressions[factor.expression.digest],
                )
        return names

    def entry(self, entry):
        with self.connect() as db:
            row = db.execute(
                "SELECT e.*,r.summary,r.benchmark FROM entries e LEFT JOIN runs r ON r.id=e.latest WHERE e.id=?",
                (entry,),
            ).fetchone()
        if row is None:
            return None
        return dict(row) | {
            "settings": json.loads(row["settings"])
            | ({"benchmark": row["benchmark"]} if row["benchmark"] else {}),
            "summary": json.loads(row["summary"]) if row["summary"] else None,
        }

    def _matrix_series(self, ids):
        series = {}
        with self.connect() as db:
            rows = db.execute(
                "SELECT id,latest FROM entries WHERE latest IS NOT NULL AND id IN ("
                + ",".join("?" for _ in ids)
                + ")",
                ids,
            ).fetchall()
        for row in rows:
            with np.load(
                self.root / "series" / f"{row['latest']}.npz", allow_pickle=False
            ) as file:
                series[row["id"]] = (file["is.dates"], file["is.pnl.long_short"])
        return series

    def correlation_matrix(self, ids, *, series=None):
        # 限制到当前页可展示的条目。对比页传入已读的样本内序列，
        # 避免再次打开同一归档或读到并发更新后的另一个版本。
        if len(ids) > 12 or len(set(ids)) != len(ids):
            raise ValueError("相关矩阵最多选择 12 个不同因子")
        if series is None:
            series = self._matrix_series(ids)
        matrix = [[None for _ in ids] for _ in ids]
        for i, left in enumerate(ids):
            for j in range(i, len(ids)):
                right = ids[j]
                if left not in series or right not in series:
                    continue
                value = _correlation(*series[left], *series[right])
                if value is not None:
                    matrix[i][j] = matrix[j][i] = round(value, 4)
        return {"ids": ids, "matrix": matrix}

    def library(
        self,
        *,
        search="",
        status="",
        universe="",
        neutralize="",
        category="",
        rebalance="",
        metric="sharpe",
        minimum=None,
        maximum=None,
        sharpe_min=None,
        turnover_max=None,
        t_min=None,
        sort="updated",
        descending=True,
        group="none",
        offset=0,
        limit=50,
    ):
        columns = {
            "name",
            "source",
            "status",
            "sharpe",
            "validation",
            "turnover",
            "fitness",
            "annual_return",
            "drawdown",
            "coverage",
            "updated",
            "t",
            "margin",
            "universe",
            "neutralize",
            "decay",
            "rebalance",
            "holding_days",
        }
        if (
            sort not in columns
            or metric
            not in columns
            - {
                "name",
                "source",
                "status",
                "updated",
                "universe",
                "neutralize",
                "decay",
                "rebalance",
            }
            or group not in ("none", "expression", "config", "rebalance")
        ):
            raise ValueError("不支持的列表选项")
        clauses, args = [], []
        if search:
            clauses.append("(name LIKE ? ESCAPE '\\' OR source LIKE ? ESCAPE '\\')")
            escaped = (
                search.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            )
            args += [f"%{escaped}%"] * 2
        for value, sql in [
            (status, "status"),
            (universe, "json_extract(settings,'$.universe')"),
            (
                neutralize,
                "coalesce(json_extract(settings,'$.group_neutralize'),'none')",
            ),
            (category, "category"),
            (
                rebalance,
                "CAST(coalesce(json_extract(settings,'$.rebalance'),1) AS TEXT)",
            ),
        ]:
            if value:
                values = value.split(",")
                if len(values) > 16:
                    raise ValueError("筛选项过多")
                clauses.append(sql + " IN (" + ",".join("?" for _ in values) + ")")
                args.extend(values)
        for value, op in ((minimum, ">="), (maximum, "<=")):
            if value is not None:
                clauses.append(f"{metric}{op}?")
                args.append(value)
        for column, op, value in (
            ("sharpe", ">=", sharpe_min),
            ("turnover", "<=", turnover_max),
            ("t", ">=", t_min),
        ):
            if value is not None:
                clauses.append(f"{column}{op}?")
                args.append(value)
        where = " WHERE " + " AND ".join(clauses) if clauses else ""
        group_key = {
            "expression": "expression_id",
            "config": "settings",
            "none": None,
            "rebalance": "rebalance",
        }[group]
        sort_sql = {
            "universe": "json_extract(settings,'$.universe')",
            "neutralize": "json_extract(settings,'$.group_neutralize')",
            "decay": "json_extract(settings,'$.decay')",
            "rebalance": "coalesce(json_extract(settings,'$.rebalance'),1)",
        }.get(sort, sort)
        order = (
            f"{group_key}," if group_key else ""
        ) + f"{sort_sql} {'DESC' if descending else 'ASC'},id"
        with self.connect() as db:
            # 一个读事务，计数、分组和分页看到同一版筛选结果。
            db.execute("BEGIN")
            facets = {
                key: {}
                for key in ("status", "universe", "neutralize", "category", "rebalance")
            }
            population = db.execute(
                "SELECT status,json_extract(settings,'$.universe'),coalesce(json_extract(settings,'$.group_neutralize'),'none'),category,CAST(coalesce(json_extract(settings,'$.rebalance'),1) AS TEXT),count(*) FROM entries"
                + where
                + " GROUP BY 1,2,3,4,5",
                args,
            )
            for values in population:
                for index, key in enumerate(facets):
                    value = values[index]
                    facets[key][value] = facets[key].get(value, 0) + values[5]
            counts = facets["status"]
            rows = db.execute(
                "SELECT id,name,source,settings,expression_id,status,sharpe,validation,turnover,holding_days,fitness,annual_return,drawdown,coverage,t,margin,latest,coalesce(json_extract(settings,'$.rebalance'),1) AS rebalance FROM entries"
                + where
                + f" ORDER BY {order} LIMIT ? OFFSET ?",
                [*args, limit, offset],
            ).fetchall()
            groups = []
            if group_key and rows:
                visible = list(dict.fromkeys(row[group_key] for row in rows))
                group_where = where + (" AND " if where else " WHERE ")
                group_sql = (
                    "coalesce(json_extract(settings,'$.rebalance'),1)"
                    if group == "rebalance"
                    else group_key
                )
                group_where += f"{group_sql} IN ({','.join('?' for _ in visible)})"
                # 只传当前页会画的分组头；每个分组的计数仍基于全部已筛选条目。
                groups = [
                    dict(r)
                    for r in db.execute(
                        f"SELECT {group_sql} AS key,count(*) AS count FROM entries"
                        + group_where
                        + f" GROUP BY {group_sql}",
                        [*args, *visible],
                    )
                ]
        return {
            "items": [dict(r) | {"settings": json.loads(r["settings"])} for r in rows],
            "total": sum(counts.values()),
            "counts": counts,
            "groups": groups,
            "facets": facets,
            "offset": offset,
            "limit": limit,
        }
