"""已有入口直接调用；捕获输出后装入统一契约，不运行 shell 文本。"""

import importlib
import inspect
import io
import json
import os
import subprocess
import sys
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from functools import cache

from .core import REPOSITORY, CLIError, clean, redact
from .registry import FORWARDS


@contextmanager
def _quiet_child_output(fd):
    """ossutil 子进程直接继承描述符，绕过 Python 重定向。保留上层报告的错误。"""
    saved = os.dup(fd)
    try:
        with open(os.devnull, "wb") as sink:
            os.dup2(sink.fileno(), fd)
            yield
    finally:
        os.dup2(saved, fd)
        os.close(saved)


def invoke(module, argv):
    target = importlib.import_module(module).main
    output, errors = io.StringIO(), io.StringIO()
    previous = sys.argv
    code = 0
    try:
        sys.argv = [module, *argv]
        with redirect_stdout(output), redirect_stderr(errors):
            try:
                result = (
                    target(argv)
                    if "argv" in inspect.signature(target).parameters
                    else target()
                )
                code = result if isinstance(result, int) else 0
            except SystemExit as exit:
                code = exit.code if isinstance(exit.code, int) else 1
                if code == 2:
                    raise CLIError(
                        "转调参数不正确：" + redact(errors.getvalue().strip()),
                        hint="在 -- 后加 --help 查看原入口参数",
                    ) from None
    finally:
        sys.argv = previous
    if code:
        detail = (
            errors.getvalue().strip()
            or output.getvalue().strip()
            or f"原入口退出 {code}"
        )
        status, category = 4, "calculation"
        if module == "ashare.data.spec.__main__" and code == 2:
            status, category = 2, "data_unavailable"
        if module == "ashare.paper.ops.cli":
            from ashare.paper.ops.context import Exit

            status, category = {
                Exit.USAGE: (1, "usage"),
                Exit.BUSY: (3, "refused"),
                Exit.NOT_READY: (2, "data_unavailable"),
            }.get(code, (status, category))
        raise CLIError(
            "转调命令未完成：" + redact(detail),
            status,
            category,
            "检查输入和数据，或在 -- 后加 --help 查看原入口参数",
        )
    try:
        data = json.loads(output.getvalue())
    except json.JSONDecodeError:
        data = {"text": redact(output.getvalue().strip())}
    return {"module": module, "result": data}


def run(args):
    module, prefix = FORWARDS[args.command]
    extra = list(args.forward_args)
    if args.command == "paper plugins" and args.json and extra[:1] == ["list"]:
        extra.append("--json")
    # 老数据入口的全局 --root/--market 必须在子命令之前。
    before = []
    if module in ("ashare.data.__main__", "ashare.data.crypto.__main__"):
        for option in ("--root", "--market"):
            if option in extra:
                index = extra.index(option)
                if index + 1 == len(extra):
                    raise CLIError(option + " 缺少值")
                before.extend(extra[index : index + 2])
                del extra[index : index + 2]
    if args.command == "platform serve" and "--help" not in extra:
        # 原入口在缺少前端时只打印提示并返回成功；保留参数错误优先级。
        try:
            native_parser(module).parse_args([*prefix, *extra])
        except SystemExit:
            raise CLIError("平台服务参数不正确") from None
        if not (REPOSITORY / "src/ashare/platform/static/index.html").exists():
            raise CLIError("网页尚未构建", 2, "data_unavailable", "在仓库运行 make web")
    argv = [*before, *prefix, *extra]
    if args.command == "data oss" and args.json:
        with _quiet_child_output(1), _quiet_child_output(2):
            return invoke(module, argv)
    return invoke(module, argv)


def service(args):
    target = {
        "install": "platform-service",
        "restart": "platform-restart",
        "stop": "platform-stop",
        "status": "platform-status",
    }[args.action]
    result = subprocess.run(
        ["make", "-C", str(REPOSITORY), target],
        text=True,
        capture_output=True,
        timeout=120,
    )
    if result.returncode:
        raise CLIError(
            "常驻服务命令失败", 4, "calculation", "检查网页是否已构建、服务是否已安装"
        )
    return {"action": args.action, "output": redact(result.stdout)}


@cache
def native_parser(module):
    """从既有入口取得参数定义，在 parse_args 边界停止，绝不执行命令。

    老入口没有 parser() 工厂；复用它实际构建的 argparse 树，避免帮助里抄一份参数。
    """
    import argparse

    class Captured(BaseException):
        def __init__(self, parser):
            self.parser = parser

    def capture(parser, *args, **kwargs):
        raise Captured(parser)

    original = argparse.ArgumentParser.parse_args
    entry = importlib.import_module(module)
    if hasattr(entry, "parser"):
        return entry.parser()
    target = entry.main
    previous = sys.argv
    try:
        argparse.ArgumentParser.parse_args = capture
        sys.argv = [module]
        try:
            target([]) if "argv" in inspect.signature(target).parameters else target()
        except Captured as captured:
            return captured.parser
    finally:
        argparse.ArgumentParser.parse_args = original
        sys.argv = previous
    raise RuntimeError("转调入口没有提供参数解析边界")


def argument_metadata(command):
    module, prefix = FORWARDS[command]
    return _describe_parser(native_parser(module), prefix)


def _describe_parser(parser, prefix):
    import argparse
    from pathlib import Path

    actions = []
    for token in [*prefix, None]:
        for action in parser._actions:
            if isinstance(action, argparse._SubParsersAction):
                if token in action.choices:
                    parser = action.choices[token]
                    break
                if token is None:
                    actions.append(
                        {
                            "flags": [action.dest],
                            "choices": list(action.choices),
                            "required": action.required,
                            "default": None,
                            "subcommands": {
                                k: _describe_parser(v, [])
                                for k, v in action.choices.items()
                            },
                        }
                    )
            elif action.dest != "help":
                row = {
                    "flags": action.option_strings or [action.dest],
                    "default": "<repo>/" + str(action.default.relative_to(REPOSITORY))
                    if isinstance(action.default, Path)
                    and action.default.is_relative_to(REPOSITORY)
                    else clean(action.default),
                    "required": action.required,
                    "nargs": action.nargs,
                    "help": action.help,
                }
                if action.choices is not None:
                    row["choices"] = list(action.choices)
                if action.type:
                    row["type"] = getattr(action.type, "__name__", "value")
                if row not in actions:
                    actions.append(row)
    return actions
