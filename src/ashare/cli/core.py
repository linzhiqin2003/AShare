"""稳定输出、错误映射、路径和进程入口。"""

import argparse
import hashlib
import importlib
import io
import json
import math
import os
import re
import sys
import tempfile
import traceback
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from pathlib import Path

SCHEMA = "ashare.cli/1"
REPOSITORY = Path(__file__).resolve().parents[3]


class CLIError(Exception):
    def __init__(
        self, message, code=1, category="usage", hint="运行 ashare help --json 查看参数"
    ):
        super().__init__(message)
        self.code, self.category, self.hint = code, category, hint


def _sensitive_values():
    # 每份输出只扫描一次环境，日序列和帮助可包含数千个字符串。
    return tuple(
        value
        for key, value in os.environ.items()
        if value
        and re.search(
            r"TOKEN|SECRET|PASSWORD|API_KEY|ACCESS_KEY|ASHARE_OSS_BUCKET", key, re.I
        )
    )


def clean(value, secrets=None):
    if secrets is None:
        secrets = _sensitive_values()
    if isinstance(value, dict):
        return {redact_secrets(k, secrets): clean(v, secrets) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v, secrets) for v in value]
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (str, Path)):
        return redact_secrets(value, secrets)
    if hasattr(value, "isoformat"):
        return value.isoformat()
    if hasattr(value, "tolist"):
        return clean(value.tolist(), secrets)
    return value


def dumps(value):
    return json.dumps(clean(value), ensure_ascii=False, allow_nan=False)


def redact_secrets(text, secrets=None):
    text = str(text)
    for value in _sensitive_values() if secrets is None else secrets:
        text = text.replace(value, "<redacted>")
    return text


def redact(text):
    text = redact_secrets(text)
    text = re.sub(r"(?<![\w:])(?:[A-Za-z]:[\\/]|/)[^\s\"'<>，；）]+", "<path>", text)
    return text


def classify(error):
    from ashare.data import MissingFieldGroupError
    from ashare.paths import DataLocationError

    if isinstance(error, CLIError):
        return error
    if isinstance(error, MissingFieldGroupError):
        return CLIError(
            f"扩展字段分组 {error.group} 尚未下载",
            2,
            "data_unavailable",
            error.hint,
        )
    if isinstance(error, (DataLocationError, FileNotFoundError, PermissionError)):
        return CLIError(
            "数据或文件不可用；请检查数据位置、挂载状态和文件权限",
            2,
            "data_unavailable",
            "运行 ashare status --json；缺面板时运行 ashare data build-panel",
        )
    if isinstance(error, (ValueError, KeyError, TypeError)):
        return CLIError(redact(str(error)), 1, "usage")
    if isinstance(error, KeyboardInterrupt):
        return CLIError("任务已取消", 3, "refused", "用 ashare jobs show JOB 查看状态")
    return CLIError(
        "计算未完成", 4, "calculation", "检查输入与数据；使用 --debug 查看脱敏诊断"
    )


def calculate(function, *args, **kwargs):
    """参数校验完成后的计算边界；后端的数值错误不冒充用法错误。"""
    try:
        return function(*args, **kwargs)
    except ValueError as error:
        raise CLIError(
            "计算无法完成：" + redact(str(error)),
            4,
            "calculation",
            "检查有效样本与设置；使用 --debug 查看脱敏诊断",
        ) from error


class Parser(argparse.ArgumentParser):
    def error(self, message):
        raise CLIError("参数不正确：" + redact(message))

    def _parse_optional(self, value):
        # 来源 CL1：负号开头的表达式不能被 argparse 当成选项。
        if re.match(r"^-[\w.(]", value):
            return None
        return super()._parse_optional(value)


def make_parser():
    from .registry import COMMANDS, GLOBAL

    root = Parser(prog="ashare", description="AShare 研究命令行", add_help=False)
    parsers, branches = {"": root}, {}
    for command in COMMANDS:
        parts = command.name.split()
        for index in range(len(parts)):
            parent = " ".join(parts[:index])
            name = " ".join(parts[: index + 1])
            if name not in parsers:
                sub = branches.setdefault(parent, None)
                if sub is None:
                    sub = branches[parent] = parsers[parent].add_subparsers(
                        dest=f"level{index}", required=True
                    )
                parsers[name] = sub.add_parser(
                    parts[index], add_help=False, description=command.description
                )
        parser = parsers[command.name]
        for argument in (*command.arguments, *GLOBAL):
            parser.add_argument(*argument.flags, **argument.options)
        parser.set_defaults(command=command.name)
    return root


def readonly_uri(path):
    """无 WAL 时 immutable 避免创建 sidecar；有活动 WAL 时仍读取已提交事务。"""
    path = Path(path).resolve()
    wal = path.with_name(path.name + "-wal")
    try:
        active = wal.stat().st_size > 0
    except FileNotFoundError:
        active = False
    suffix = "" if active else "&immutable=1"
    return path.as_uri() + "?mode=ro" + suffix


def result_root():
    from ashare.platform.config import platform_dir

    return platform_dir(service=True)


@contextmanager
def store():
    from ashare.platform.storage import Store

    value = Store(result_root())
    try:
        yield value
    finally:
        value.close()


def configure():
    from ashare.paths import DEFAULT_DATA_ROOT

    # 从仓库或安装脚本以外的目录启动时也能找到数据。
    os.environ.setdefault("ASHARE_DATA_DIR", str(DEFAULT_DATA_ROOT))
    os.environ.setdefault("MPLCONFIGDIR", str(REPOSITORY / ".cache/mpl"))
    os.environ.setdefault("POLARS_MAX_THREADS", "2")
    os.environ.setdefault("RAYON_NUM_THREADS", "2")
    os.environ.setdefault("GIT_OPTIONAL_LOCKS", "0")


def dispatch(args):
    from .registry import REGISTRY

    command = REGISTRY[args.command]
    module, name = command.handler.split(":")
    handler = getattr(importlib.import_module("ashare.cli." + module), name)
    if command.heavy:
        from .jobs import execute

        return execute(args, handler)
    return handler(args)


def _extract_max_bytes(tokens):
    """在 `--` 之前提取 `--max-bytes`，保持与全局布尔开关一致的任意位置行为。"""
    stop = tokens.index("--") if "--" in tokens else len(tokens)
    kept, raw_value = [], None
    i = 0
    while i < stop:
        tok = tokens[i]
        if tok == "--max-bytes":
            if i + 1 >= stop:
                raise CLIError("--max-bytes 缺少字节数参数")
            raw_value = tokens[i + 1]
            i += 2
            continue
        if tok.startswith("--max-bytes="):
            raw_value = tok.split("=", 1)[1]
            i += 1
            continue
        kept.append(tok)
        i += 1
    kept.extend(tokens[stop:])
    if raw_value is None:
        env = os.environ.get("ASHARE_CLI_MAX_BYTES", "").strip()
        if not env:
            return kept, 0
        raw_value = env
    try:
        budget = int(raw_value)
    except ValueError as exc:
        raise CLIError("--max-bytes 须为非负整数") from exc
    if budget < 0:
        raise CLIError("--max-bytes 须为非负整数")
    return kept, budget


def _compact_preview(value, *, depth=0):
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        return value if len(value) <= 120 else value[:117] + "..."
    if isinstance(value, list):
        if depth >= 2:
            return {"count": len(value)}
        sample = [_compact_preview(v, depth=depth + 1) for v in value[:3]]
        out = {"count": len(value)}
        if sample:
            out["sample"] = sample
        return out
    if isinstance(value, dict):
        if depth >= 2 or len(value) > 12:
            return {"count": len(value), "keys": list(value.keys())[:10]}
        return {k: _compact_preview(v, depth=depth + 1) for k, v in value.items()}
    return str(value)[:120]


def _save_overflow(command_name, text, suffix):
    folder = result_root() / "cli_outputs"
    folder.mkdir(parents=True, exist_ok=True)
    slug = (
        re.sub(r"[^A-Za-z0-9_-]+", "-", command_name or "output").strip("-") or "output"
    )
    encoded = (text + "\n").encode("utf-8")
    digest = hashlib.sha256(encoded).hexdigest()[:12]
    target = folder / f"{slug}-{digest}.{suffix}"
    fd, tmp = tempfile.mkstemp(dir=folder, prefix=f".{target.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(encoded)
        os.replace(tmp, target)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return target


def _apply_json_budget(command_name, payload, max_bytes):
    raw = dumps(payload)
    if max_bytes <= 0:
        return raw
    total_bytes = len(raw.encode("utf-8"))
    if total_bytes <= max_bytes:
        return raw
    artifact = _save_overflow(command_name, raw, "json")
    data = clean(payload.get("data"))
    summary = _compact_preview(data)
    envelope = {
        "schema": SCHEMA,
        "command": command_name,
        "truncated": True,
        "total_bytes": total_bytes,
        "budget_bytes": max_bytes,
        "artifact": str(artifact),
        "summary": summary,
        "hint": "输出超过字节上限，完整 JSON 已保存到 artifact；可用 --limit/--offset/--output 或直接读取该文件",
    }
    encoded = dumps(envelope)
    if len(encoded.encode("utf-8")) > max_bytes:
        if isinstance(data, dict):
            envelope["summary"] = {
                k: (len(v) if isinstance(v, (list, dict)) else type(v).__name__)
                for k, v in list(data.items())[:12]
            }
        elif isinstance(data, list):
            envelope["summary"] = {"count": len(data)}
        else:
            envelope["summary"] = {"type": type(data).__name__}
        encoded = dumps(envelope)
    return encoded


def main(argv=None):
    configure()
    tokens = list(sys.argv[1:] if argv is None else argv)
    json_mode, debug = "--json" in tokens, "--debug" in tokens
    foreground = "--foreground" in tokens
    tokens = [v for v in tokens if v not in ("--json", "--debug", "--foreground")]
    command_name = ""
    try:
        tokens, max_bytes = _extract_max_bytes(tokens)
        # 帮助也走唯一登记表，不让 argparse 输出另一种 JSON 契约。
        if not tokens:
            tokens = ["help"]
        if "--help" in tokens and "--" not in tokens:
            tokens = ["help", " ".join(v for v in tokens if v != "--help")]
        parser = make_parser()
        args, rest = parser.parse_known_args(tokens)
        from .registry import REGISTRY

        command_name = args.command
        if rest and not REGISTRY[command_name].forward:
            raise CLIError("不支持的参数：" + " ".join(rest))
        args.forward_args = rest[1:] if rest[:1] == ["--"] else rest
        args.json, args.debug, args.foreground = json_mode, debug, foreground
        args.max_bytes = max_bytes
        args.progress_stream = sys.stderr
        captured = io.StringIO()
        with redirect_stdout(captured), redirect_stderr(captured):
            data = dispatch(args)
        payload = {"schema": SCHEMA, "command": command_name, "data": data}
        if json_mode:
            print(_apply_json_budget(command_name, payload, max_bytes))
        else:
            from .discovery import render

            text = render(command_name, clean(data))
            if max_bytes > 0 and len(text.encode("utf-8")) > max_bytes:
                artifact = _save_overflow(command_name, text, "txt")
                total_bytes = len(text.encode("utf-8"))
                preview = text.encode("utf-8")[: max(160, max_bytes // 2)].decode(
                    "utf-8", "ignore"
                )
                print(
                    f"{preview}\n...（输出共 {total_bytes} 字节，超出上限 {max_bytes}，完整内容已保存至 {artifact}）"
                )
            else:
                print(text)
        return 0
    except (Exception, KeyboardInterrupt) as error:
        failure = classify(error)
        payload = {
            "schema": SCHEMA,
            "command": command_name,
            "error": failure.category,
            "message": redact(str(failure)),
            "hint": redact(failure.hint),
        }
        if debug:
            print(redact(traceback.format_exc()), file=sys.stderr)
        print(
            dumps(payload)
            if json_mode
            else f"错误：{payload['message']}\n{payload['hint']}",
            file=sys.stderr,
        )
        return failure.code
