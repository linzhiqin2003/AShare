"""独立发布的只读 A 股扩展字段。按白名单构造文件，永不复制研究目录。"""

from __future__ import annotations

import hashlib
import json
import re

import numpy as np
import polars as pl

from .pit_fields import ALL_PIT, PIT_HELP

FORMAT = "ashare.stock_fields/1"
EXTENDED = "ashare.stock_fields/2"
SHA = re.compile("[0-9a-f]{64}")
SUBSET_FILE = ".subset.json"
MINUTE_GROUPS = frozenset(
    {"minute_5", "minute_1", "minute_1_am", "minute_1_pm", "minute_1_post"}
)
METADATA_KEYS_V1 = frozenset({"fields.csv", "axes.json", "README.md"})
METADATA_KEYS_V2 = METADATA_KEYS_V1 | frozenset(
    {
        "quality.csv",
        "annual.csv",
        "sources.csv",
        "columns.csv",
        "source_columns.csv",
        "scope.csv",
        "financial_checks.csv",
        "context.csv",
        "report_audit.csv",
        "price_audit.csv",
        "frequency_days.csv",
    }
)
SUBSET_PRESETS = ("meta", "core", "non-minute", "minute", "all")
SOURCE_ERROR = "下载版仅提供预置字段、disclosed 和 270 天期限。自定义字段、严格回放或原始事件请使用本地源档案。"


class MissingFieldGroupError(FileNotFoundError):
    """局部下载的 cn-fields 缺少所请求文件时抛出，携带精确拉取命令提示。"""

    def __init__(self, key: str, group: str):
        self.key = key
        self.group = group
        self.hint = (
            f"运行 ashare data oss pull --scope cn-fields --fields-groups {group}"
        )
        super().__init__(f"扩展字段文件 {key} 尚未下载（分组 {group}）；请{self.hint}")


def _encoded(value):
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False, indent=2)
        + "\n"
    ).encode()


def _digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _files(years, edition=FORMAT):
    files = {
        "fields.csv",
        "axes.json",
        "README.md",
        *(
            f"financial/{name}.parquet"
            for name in (ALL_PIT if edition == EXTENDED else PIT_HELP)
        ),
        *(f"moneyflow/{year}.parquet" for year in years),
    }
    if edition == EXTENDED:
        from .equity_fields import GROUPS
        from .field_audit import TABLES
        from .field_context import TABLES as CONTEXT
        from .field_price_audit import paths

        files.update(("quality.csv", "annual.csv", "sources.csv", "columns.csv"))
        files.add("source_columns.csv")
        files.add("scope.csv")
        files.add("financial_checks.csv")
        files.update(TABLES.values())
        files.update(CONTEXT.values())
        files.add("context.csv")
        files.add("report_audit.csv")
        files.add("price_audit.csv")
        files.add("frequency_days.csv")
        files.update(f"audit/frequency/{year}.parquet" for year in years)
        files.update(paths(years))
        files.update(
            f"equity/{group}/{year}.parquet" for group in GROUPS for year in years
        )
    return files


def _check_folder(folder):
    if folder.is_symlink() or not folder.is_dir():
        raise ValueError(f"无效的发布目录 {folder.name}")


def _regular(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"发布文件缺失或为软链接 {path.name}")


def _file_info(path):
    _regular(path)
    return dict(size=path.stat().st_size, sha256=_digest(path))


def parse_pointer(raw):
    data = json.loads(raw)
    if (
        not isinstance(data, dict)
        or set(data) != {"version"}
        or not isinstance(data["version"], str)
        or not SHA.fullmatch(data["version"])
    ):
        raise ValueError("扩展字段版本必须是清单的 SHA-256")
    return data["version"]


def read_pointer(root):
    _check_folder(root)
    pointer = root / "current.json"
    _regular(pointer)
    return parse_pointer(pointer.read_bytes())


def _manifest(folder, version):
    if not isinstance(version, str) or not SHA.fullmatch(version):
        raise ValueError("扩展字段版本无效")
    _check_folder(folder.parent)
    _check_folder(folder)
    path = folder / "manifest.json"
    _regular(path)
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != version:
        raise ValueError("扩展字段清单摘要不符")
    meta = json.loads(raw)
    if (
        not isinstance(meta, dict)
        or meta.get("format") not in (FORMAT, EXTENDED)
        or meta.get("policy") != "disclosed"
        or meta.get("max_age_days") != 270
    ):
        raise ValueError("扩展字段格式或时间口径不兼容")
    years = meta.get("years")
    if (
        not isinstance(years, list)
        or not years
        or any(not isinstance(x, str) or not re.fullmatch("[0-9]{4}", x) for x in years)
        or sorted(set(years)) != years
        or len(years) > 200
    ):
        raise ValueError("扩展字段交易年无效")
    files = meta.get("files")
    if not isinstance(files, dict) or set(files) != _files(years, meta["format"]):
        raise ValueError("发布文件目录与预置字段不符")
    if meta["format"] == EXTENDED:
        from .catalog import FIELDS
        from .equity_fields import EQUITY_FIELDS
        from .moneyflow import FLOW_HELP

        expected = {
            "base_fields": len(FIELDS),
            "financial_fields": len(ALL_PIT),
            "flow_fields": len(FLOW_HELP),
            "equity_fields": len(EQUITY_FIELDS),
        }
        if any(meta.get(k) != v for k, v in expected.items()):
            raise ValueError("发布字段数量与登记簿不符")
    for entry in files.values():
        if (
            not isinstance(entry, dict)
            or type(entry.get("size")) is not int
            or entry["size"] <= 0
            or not isinstance(entry.get("sha256"), str)
            or not SHA.fullmatch(entry["sha256"])
        ):
            raise ValueError("发布文件摘要无效")
    return meta


def validate_release(folder, version):
    """传输前后核对确切文件集合和内容。文件名绝不取自外部输入。"""
    meta = _manifest(folder, version)
    actual = set()
    dirs = {
        "/".join(key.split("/")[:i])
        for key in meta["files"]
        for i in range(1, key.count("/") + 1)
    }
    for path in folder.rglob("*"):
        key = path.relative_to(folder).as_posix()
        if path.is_symlink():
            raise ValueError(f"发布目录不得有软链接 {key}")
        if path.is_dir() and key in dirs:
            continue
        actual.add(key)
    if actual != set(meta["files"]) | {"manifest.json"}:
        raise ValueError("发布目录有缺失或非白名单文件")
    for key, expected in meta["files"].items():
        if _file_info(folder / key) != expected:
            raise ValueError(f"发布文件校验失败 {key}")
    return meta


def parse_manifest_bytes(raw, version):
    """独立校验清单原始字节与版本摘要，供按需拉取前做规划。"""
    if not isinstance(version, str) or not SHA.fullmatch(version):
        raise ValueError("扩展字段版本无效")
    if hashlib.sha256(raw).hexdigest() != version:
        raise ValueError("扩展字段清单摘要不符")
    meta = json.loads(raw)
    if (
        not isinstance(meta, dict)
        or meta.get("format") not in (FORMAT, EXTENDED)
        or meta.get("policy") != "disclosed"
        or meta.get("max_age_days") != 270
    ):
        raise ValueError("扩展字段格式或时间口径不兼容")
    years = meta.get("years")
    if (
        not isinstance(years, list)
        or not years
        or any(not isinstance(x, str) or not re.fullmatch("[0-9]{4}", x) for x in years)
        or sorted(set(years)) != years
        or len(years) > 200
    ):
        raise ValueError("扩展字段交易年无效")
    files = meta.get("files")
    if not isinstance(files, dict) or set(files) != _files(years, meta["format"]):
        raise ValueError("发布文件目录与预置字段不符")
    for entry in files.values():
        if (
            not isinstance(entry, dict)
            or type(entry.get("size")) is not int
            or entry["size"] <= 0
            or not isinstance(entry.get("sha256"), str)
            or not SHA.fullmatch(entry["sha256"])
        ):
            raise ValueError("发布文件摘要无效")
    return meta


def parse_fields_years(spec, available_years):
    """解析年份筛选：支持 None、'2020:2026'、'2024,2025' 或组合。"""
    avail = list(available_years)
    if spec is None or (isinstance(spec, str) and not spec.strip()):
        return avail
    tokens = (
        [t.strip() for t in spec.split(",") if t.strip()]
        if isinstance(spec, str)
        else [str(t).strip() for t in spec if str(t).strip()]
    )
    if not tokens:
        return avail
    avail_set = set(avail)
    chosen = set()
    for token in tokens:
        if ":" in token:
            parts = token.split(":")
            if len(parts) != 2 or not all(re.fullmatch(r"[0-9]{4}", p) for p in parts):
                raise ValueError(f"非法年份区间 {token!r}，格式应为 YYYY:YYYY")
            lo, hi = parts
            if lo > hi:
                raise ValueError(f"年份区间起止倒置 {token!r}")
            matched = [y for y in avail if lo <= y <= hi]
            if not matched:
                raise ValueError(
                    f"年份区间 {token!r} 不在发布范围 {avail[0]}..{avail[-1]} 内"
                )
            chosen.update(matched)
        else:
            if not re.fullmatch(r"[0-9]{4}", token):
                raise ValueError(f"非法年份 {token!r}，应为四位数字")
            if token not in avail_set:
                raise ValueError(
                    f"年份 {token!r} 不在发布范围 {avail[0]}..{avail[-1]} 内"
                )
            chosen.add(token)
    return sorted(chosen)


def _key_year(key):
    stem = key.rsplit("/", 1)[-1].removesuffix(".parquet")
    return stem if re.fullmatch(r"[0-9]{4}", stem) else None


def file_group_hint(key):
    """把清单内相对路径映射回最小 --fields-groups 名称，用于缺文件提示。"""
    if key.startswith("financial/"):
        return "financial"
    if key.startswith("moneyflow/"):
        return "moneyflow"
    if key.startswith("equity/"):
        parts = key.split("/")
        return parts[1] if len(parts) >= 3 else "equity"
    if key.startswith("context/"):
        return "context"
    if key.startswith("audit/"):
        return "audit"
    return "meta"


def resolve_subset_keys(meta, *, groups=None, years=None):
    """按分组预设与年份计算需要拉取的白名单文件集合。"""
    all_files = set(meta["files"])
    edition = meta["format"]
    meta_keys = (
        METADATA_KEYS_V2 if edition == EXTENDED else METADATA_KEYS_V1
    ) & all_files
    selected_years = set(parse_fields_years(years, meta["years"]))

    def year_ok(key):
        y = _key_year(key)
        return y is None or y in selected_years

    if groups is None or (isinstance(groups, str) and not groups.strip()):
        tokens = ["all"]
    elif isinstance(groups, str):
        tokens = [t.strip() for t in groups.split(",") if t.strip()]
    else:
        tokens = [str(t).strip() for t in groups if str(t).strip()]
    if not tokens:
        tokens = ["all"]

    equity_groups = set()
    if edition == EXTENDED:
        from .equity_fields import GROUPS

        equity_groups = set(GROUPS)

    chosen = set(meta_keys)
    normalized = []
    for tok in tokens:
        if tok not in normalized:
            normalized.append(tok)
        if tok == "meta":
            continue
        if tok == "all":
            chosen.update(k for k in all_files if year_ok(k))
        elif tok == "core":
            chosen.update(
                k
                for k in all_files
                if k.startswith("financial/")
                or (k.startswith("moneyflow/") and year_ok(k))
            )
        elif tok == "non-minute":
            chosen.update(
                k
                for k in all_files
                if k.startswith(("financial/", "context/"))
                or (k.startswith("moneyflow/") and year_ok(k))
                or (
                    k.startswith("equity/")
                    and k.split("/")[1] not in MINUTE_GROUPS
                    and year_ok(k)
                )
            )
        elif tok == "minute":
            if edition != EXTENDED:
                raise ValueError("第一版下载包不包含分钟扩展组")
            chosen.update(
                k
                for k in all_files
                if (
                    k.startswith("equity/")
                    and k.split("/")[1] in MINUTE_GROUPS
                    and year_ok(k)
                )
                or (k.startswith("audit/frequency/") and year_ok(k))
            )
        elif tok == "financial":
            chosen.update(k for k in all_files if k.startswith("financial/"))
        elif tok.startswith("financial:"):
            field_name = tok.split(":", 1)[1]
            key = f"financial/{field_name}.parquet"
            if key not in all_files:
                raise ValueError(f"未知财报字段 {field_name!r}")
            chosen.add(key)
        elif tok == "moneyflow":
            chosen.update(
                k for k in all_files if k.startswith("moneyflow/") and year_ok(k)
            )
        elif tok == "context":
            if edition != EXTENDED:
                raise ValueError("第一版下载包不包含 context 附表")
            chosen.update(k for k in all_files if k.startswith("context/"))
        elif tok == "audit":
            if edition != EXTENDED:
                raise ValueError("第一版下载包不包含 audit 核查表")
            chosen.update(k for k in all_files if k.startswith("audit/") and year_ok(k))
        elif tok == "equity":
            if edition != EXTENDED:
                raise ValueError("第一版下载包不包含 equity 扩展组")
            chosen.update(
                k for k in all_files if k.startswith("equity/") and year_ok(k)
            )
        else:
            group_name = tok.split(":", 1)[1] if tok.startswith("equity:") else tok
            if edition == EXTENDED and group_name in equity_groups:
                prefix = f"equity/{group_name}/"
                chosen.update(
                    k for k in all_files if k.startswith(prefix) and year_ok(k)
                )
            else:
                raise ValueError(
                    f"未知字段分组 {tok!r}；可用预设：{', '.join(SUBSET_PRESETS)}、"
                    "financial、moneyflow、context、audit、equity 或具体 equity 组名"
                )
    info = {
        "groups": normalized,
        "years": sorted(selected_years),
        "complete": chosen == all_files,
        "file_count": len(chosen),
        "total_files": len(all_files),
    }
    return chosen, info


def validate_subset(folder, version, expected_keys):
    """校验局部子集发布目录：禁止软链接和白名单外文件，逐文件核对已选内容。"""
    meta = _manifest(folder, version)
    allowed = set(meta["files"]) | {"manifest.json", SUBSET_FILE}
    dirs = {
        "/".join(key.split("/")[:i])
        for key in meta["files"]
        for i in range(1, key.count("/") + 1)
    }
    for path in folder.rglob("*"):
        key = path.relative_to(folder).as_posix()
        if path.is_symlink():
            raise ValueError(f"发布目录不得有软链接 {key}")
        if path.is_dir() and key in dirs:
            continue
        if key not in allowed:
            raise ValueError(f"发布目录含非白名单文件 {key}")
    for key in sorted(expected_keys):
        if key not in meta["files"]:
            raise ValueError(f"清单未登记文件 {key}")
        if _file_info(folder / key) != meta["files"][key]:
            raise ValueError(f"发布文件校验失败 {key}")
    return meta


def panel_compatible(meta, axes, base, *, strict=False):
    """核对下载版字段与当前基础面板是否兼容。

    精确版本一致时为 exact=True；若基础面板仅向前追加了新交易日或新上市证券
    （历史日期前缀逐日严格相同、历史证券全部保留且未缺失），允许安全向前兼容读取，
    超出字段覆盖末日的新交易日与新股自动留 NaN。
    """
    if not base or not isinstance(base, dict):
        return False, "缺少基础面板元数据，请先同步 cn-panel", {}
    base_dates = base.get("dates")
    base_symbols = base.get("symbols")
    if not isinstance(base_dates, list) or not isinstance(base_symbols, list):
        return False, "基础面板元数据不完整，请同步 cn-panel,cn-fields", {}
    fields_dates = axes.get("dates") if isinstance(axes, dict) else None
    fields_symbols = axes.get("symbols") if isinstance(axes, dict) else None
    if not isinstance(fields_dates, list) or not isinstance(fields_symbols, list):
        return False, "下载版字段缺少日期或证券轴", {}
    if base.get("version") == meta.get("panel_version"):
        if (
            fields_dates == base_dates
            and fields_symbols == base_symbols
            and meta.get("years") == _years(base_dates)
        ):
            return (
                True,
                None,
                {
                    "exact": True,
                    "coverage_end": fields_dates[-1] if fields_dates else None,
                    "behind_days": 0,
                },
            )
        return False, "下载版字段与基础面板的交易日、证券轴不一致", {}
    if strict:
        return False, "下载版字段与基础面板版本不一致，请同步 cn-panel,cn-fields", {}
    # 向前演化兼容：历史日期前缀必须逐日一致，历史证券必须完整保留，且年份为前缀。
    if (
        fields_dates
        and len(base_dates) >= len(fields_dates)
        and base_dates[: len(fields_dates)] == fields_dates
        and set(fields_symbols) <= set(base_symbols)
        and meta.get("years") == _years(fields_dates)
        and _years(base_dates)[: len(meta["years"])] == meta["years"]
    ):
        return (
            True,
            None,
            {
                "exact": False,
                "coverage_end": fields_dates[-1],
                "behind_days": len(base_dates) - len(fields_dates),
            },
        )
    return False, "下载版字段与基础面板版本不一致，请同步 cn-panel,cn-fields", {}


def _years(dates):
    return sorted({str(day)[:4] for day in dates})


class Published:
    """在打开行情时固定版本，延迟报告损坏，避免影响仅请求基础字段的读者。"""

    def __init__(self, root, base, *, strict_panel=False):
        self.error = None
        self._verified = {}
        self._quality = None
        self.exact_panel_match = False
        self.coverage_end = None
        self.behind_days = 0
        self.subset = None
        self._available_years = frozenset()
        try:
            self.version = read_pointer(root)
            self.folder = root / self.version
            self.meta = _manifest(self.folder, self.version)
            self._available_years = frozenset(self.meta["years"])
            subset_path = self.folder / SUBSET_FILE
            if subset_path.is_file() and not subset_path.is_symlink():
                loaded = json.loads(subset_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    self.subset = loaded
            axes = json.loads(self.file("axes.json").read_bytes())
            ok, reason, compat = panel_compatible(
                self.meta, axes, base, strict=strict_panel
            )
            if not ok:
                raise ValueError(reason)
            self.exact_panel_match = bool(compat["exact"])
            self.coverage_end = compat["coverage_end"]
            self.behind_days = int(compat["behind_days"])
            from .field_cache import FieldMmapCache

            self.cache = FieldMmapCache(
                root,
                panel_version=str(base.get("version") or ""),
                fields_version=self.version,
                available_years=self._available_years,
                base_dates=base.get("dates") or (),
                base_symbols=base.get("symbols") or (),
            )
        except (OSError, ValueError, KeyError, TypeError) as exc:
            self.cache = None
            self.error = str(exc)

    @property
    def is_subset(self):
        return bool(self.subset and not self.subset.get("complete", False))

    def research_version(self, base_version):
        """精确底板版本返回原版号；底板向前演化时结合底板版本避免缓存串账。"""
        self.require()
        if self.exact_panel_match:
            return self.version
        return hashlib.sha256(
            json.dumps(
                ["published_compat", base_version, self.version], allow_nan=False
            ).encode()
        ).hexdigest()

    def status_info(self):
        """面向 status / Agent 的紧凑状态摘要。"""
        if self.error is not None:
            return {"available": False, "error": self.error}
        return {
            "available": True,
            "edition": 2 if self.meta["format"] == EXTENDED else 1,
            "version": self.version,
            "panel_version": self.meta["panel_version"],
            "exact_panel_match": self.exact_panel_match,
            "coverage_end": self.coverage_end,
            "behind_days": self.behind_days,
            "is_subset": self.is_subset,
            "groups": list(self.subset.get("groups", ())) if self.subset else ["all"],
            "years": list(self.subset.get("years", self.meta["years"]))
            if self.subset
            else list(self.meta["years"]),
            "mmap_cache": self.cache.stats() if self.cache is not None else None,
        }

    def require(self):
        if self.error is not None:
            raise ValueError(f"无法打开 cn-fields，{self.error}")

    def file(self, key):
        if key not in self.meta["files"]:
            raise ValueError("下载清单未登记该文件")
        path = self.folder / key
        if not path.exists() and self.is_subset:
            group = file_group_hint(key)
            raise MissingFieldGroupError(key, group)
        for parent in path.parents:
            _check_folder(parent)
            if parent == self.folder:
                break
        _regular(path)
        stat = path.stat()
        signature = (
            stat.st_dev,
            stat.st_ino,
            stat.st_size,
            stat.st_ctime_ns,
            stat.st_mtime_ns,
        )
        if self._verified.get(key) != signature:
            if _file_info(path) != self.meta["files"][key]:
                raise ValueError(f"下载版字段校验失败 {key}")
            self._verified[key] = signature
        return path

    def quality(self, name):
        self.require()
        if self.meta["format"] != EXTENDED:
            return None
        if self._quality is None:
            frame = pl.read_csv(
                self.file("quality.csv"),
                infer_schema_length=None,
                schema_overrides={"首日": pl.String, "末日": pl.String},
            )
            from .catalog import FIELDS
            from .equity_fields import EQUITY_FIELDS
            from .moneyflow import FLOW_HELP

            expected = set(FIELDS) | set(ALL_PIT) | set(FLOW_HELP) | set(EQUITY_FIELDS)
            if len(frame) != len(expected) or set(frame["字段"]) != expected:
                raise ValueError("发布质量表含有重复、缺少或未知字段")
            self._quality = {r["字段"]: r for r in frame.iter_rows(named=True)}
        return dict(self._quality[name])

    def equity(self, group, w, names):
        """按年文件中只读所需数值列。存储顺序允许按证券分批，严禁键冲突。"""
        from .equity_read import KEYS, empty

        self.require()
        if self.meta["format"] != EXTENDED or not set(names) <= group.items.keys():
            raise ValueError("下载版不含所请求的个股字段")
        if not len(w.dates) or not len(w.symbols):
            return empty(names)
        frames = []
        for year in _years(w.dates):
            if year not in self._available_years:
                continue
            path = self.file(f"equity/{group.key}/{year}.parquet")
            frame = (
                pl.scan_parquet(path)
                .select(*KEYS, *names)
                .filter(pl.col("trade_date").is_between(pl.lit(w.start), pl.lit(w.end)))
                .filter(pl.col("ts_code").is_in(w.symbols.tolist()))
                .collect()
            )
            if (
                frame.schema != empty(names).schema
                or frame.select(pl.struct(KEYS).is_duplicated().any()).item()
            ):
                raise ValueError(f"{group.key} 下载字段格式不符或证券日冲突")
            frames.append(frame)
        return pl.concat(frames, how="vertical") if frames else empty(names)

    def flows(self, panel, names):
        out = {}
        missing_names = []
        years = (
            [y for y in _years(panel.dates) if y in self._available_years]
            if panel.dates.size and panel.symbols.size
            else []
        )
        year_paths = [self.file(f"moneyflow/{year}.parquet") for year in years]
        cache = getattr(self, "cache", None)
        for name in names:
            cached = (
                cache.get(name, panel.dates, panel.symbols)
                if cache is not None and panel.dates.size and panel.symbols.size
                else None
            )
            if cached is not None:
                out[name] = cached
            else:
                out[name] = np.full(panel.shape, np.nan)
                missing_names.append(name)
        if missing_names and panel.dates.size and panel.symbols.size:
            rows = pl.DataFrame(
                {"trade_date": panel.dates, "_r": np.arange(len(panel.dates))}
            )
            cols = pl.DataFrame(
                {"ts_code": panel.symbols, "_c": np.arange(len(panel.symbols))}
            )
            for path in year_paths:
                data = pl.read_parquet(
                    path, columns=["trade_date", "ts_code", *missing_names]
                )
                data = data.join(rows, on="trade_date").join(cols, on="ts_code")
                r, c = data["_r"].to_numpy(), data["_c"].to_numpy()
                for name in missing_names:
                    out[name][r, c] = data[name].to_numpy()
            for name in missing_names:
                out[name].flags.writeable = False
                if cache is not None:
                    cache.put(name, panel.dates, panel.symbols, out[name])
        else:
            for name in missing_names:
                out[name].flags.writeable = False
        return out


def _intervals(dates, symbols, values):
    """有效值相等的连续交易日构成一段。跨缺失重新开段，首尾均包含。"""
    valid = np.isfinite(values)
    change = values[1:] != values[:-1]
    edge = valid.copy()
    edge[1:] &= change
    col, first = np.nonzero(edge.T)
    valid[:-1] &= change
    last_col, last = np.nonzero(valid.T)
    if not np.array_equal(col, last_col) or np.any(last < first):
        raise ValueError("财报区间不配对")
    return pl.DataFrame(
        {
            "ts_code": symbols[col],
            "first_date": dates[first],
            "last_date": dates[last],
            "value": values[first, col],
        }
    )


class PublishedMatrix:
    """只读展开请求区间内的预置科目。区间外和相邻区间的空档保持 NaN。"""

    def __init__(self, release, panel, names):
        self.release = release
        self.dates = panel.dates
        self.symbols = panel.symbols
        self.keys = frozenset(names)

    def __getitem__(self, name):
        shape = len(self.dates), len(self.symbols)
        if all(shape):
            path = self.release.file(f"financial/{name}.parquet")
            cache = getattr(self.release, "cache", None)
            if cache is not None:
                cached = cache.get(name, self.dates, self.symbols)
                if cached is not None:
                    return cached
        result = np.full(shape, np.nan)
        if all(shape):
            codes = pl.DataFrame({"ts_code": self.symbols, "idx": np.arange(shape[1])})
            data = (
                pl.scan_parquet(path)
                .filter(
                    (pl.col("first_date") <= str(self.dates[-1]))
                    & (pl.col("last_date") >= str(self.dates[0]))
                )
                .join(codes.lazy(), on="ts_code", maintain_order="left")
                .collect()
            )
            start = self.dates.searchsorted(data["first_date"].to_numpy().astype("U8"))
            stop = self.dates.searchsorted(
                data["last_date"].to_numpy().astype("U8"), side="right"
            )
            col = data["idx"].to_numpy()
            if np.any(stop <= start) or np.any(
                (col[:-1] == col[1:]) & (stop[:-1] > start[1:])
            ):
                raise ValueError("财报日期区间为空或重叠")
            # 每只股票按生效日升序保存。起点给行号，显式终点阻止停牌外的空档或过期值续填。
            index = np.zeros(shape, np.int32)
            index[start, col] = np.arange(1, len(start) + 1, dtype=np.int32)
            np.maximum.accumulate(index, axis=0, out=index)
            ends = np.r_[0, stop].astype(np.int32)
            lookup = np.r_[np.nan, data["value"].to_numpy()]
            for lo in range(0, shape[0], 256):
                ix = index[lo : lo + 256]
                values = lookup[ix]
                values[ends[ix] <= np.arange(lo, lo + len(ix))[:, None]] = np.nan
                result[lo : lo + len(ix)] = values
            if cache is not None:
                cache.put(name, self.dates, self.symbols, result)
        result.flags.writeable = False
        return result
