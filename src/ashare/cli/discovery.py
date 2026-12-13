"""从登记表和领域常量生成帮助，不维护第二份命令列表。"""

from .core import CLIError, dumps
from .registry import COMMANDS


def help_command(args):
    selected = [
        c.describe()
        for c in COMMANDS
        if not args.topic or c.name == args.topic or c.name.startswith(args.topic + " ")
    ]
    if not selected:
        raise CLIError("没有这个命令或主题")
    return {
        "commands": selected,
        "exit_codes": {
            "0": "成功",
            "1": "用法或表达式错误",
            "2": "数据不可用",
            "3": "规则拒绝",
            "4": "计算失败",
        },
    }


def guide(args):
    from ashare.factor import windows
    from ashare.platform.config import CHOICES, DEFAULTS
    from ashare.platform.language import OPERATORS

    from .data import ADJUSTED_FIELDS, fields
    from .expressions import RULES

    topics = {
        "workflows": [
            "alpha check 检查改写，alpha sweep 用 weights_only 批量筛选 IS，按日盈亏相关去重。冻结后才用 --validate-top。",
            "alpha run 同时评估样本内和验证期，默认入库；使用返回的 entry 调 alpha corr、library compare、backtest entry。",
            "data oss status 查看共享数据，spec check 验证数据包，crypto metrics status 检查合约指标。",
            "paper plugins list 查看插件，paper daily status 检查日常流水线。",
        ],
        "operators": [
            {"name": k, "signature": v[1], "description": v[2]}
            for k, v in OPERATORS.items()
        ]
        + [
            {
                "name": k,
                "signature": f"{k}(x, d)",
                "description": f"CLI 等价改写为 {v['equivalent']}，alpha sweep 支持 d=[5,20,60]",
            }
            for k, v in RULES.items()
        ],
        "rewrites": RULES,
        "windows": {
            "is": windows.IS,
            "validation": windows.VALIDATION,
            "test": windows.TEST,
            "rule": "窗口含起不含止。alpha sweep 在求值前截断到 IS；冻结后 --validate-top K 才追加验证，不改变排序。alpha test 必须 --once；按规范表达式摘要原子登记，只许一次。eval/mine 默认不看 TEST。",
        },
        "universe": {"choices": CHOICES["universe"], "default": DEFAULTS["universe"]},
        "neutralize": {
            "choices": CHOICES["group_neutralize"],
            "default": DEFAULTS["group_neutralize"],
        },
        "costs": {
            "alpha": "groupbt 收益为未扣交易成本的研究口径，年化 240 日；G1 因子最高组；信号滞后一个交易日。",
            "backtest": "策略回测调用 panelbt，按配置扣佣金、印花税、过户费和滑点；capital 单位万元。",
        },
        "pitfalls": [
            "data quote 默认未复权，可选 --adjusted。alpha 表达式的 open/high/low/close/volume/vwap 自动复权，勿重复调整。",
            "decay 只作用于连续权重（alpha sweep 的 weights_only 或 alpha run --weights-portfolio），不改变分组多空。",
            "alpha sweep 未扣成本，margin 单位 bp；低于 15 bp 须特别核对真实交易成本。",
            "结果库使用 platform_dir(service=True)，与网页常驻服务共享。",
            "--json 成功在 stdout，错误在 stderr；先检查退出码。",
            "转调命令在 -- 后加 --help 查看原生用法。",
        ],
    }
    if args.topic in ("fields", "all"):
        items = fields()["items"]
        for item in items:
            if item["name"] in ADJUSTED_FIELDS:
                op = "除以" if item["name"] == "volume" else "乘以"
                item.update(
                    quote="面板默认未复权，可用 --adjusted",
                    alpha=f"自动复权，原始值{op} adj_factor",
                )
        topics["fields"] = items
    if args.topic in ("commands", "all"):
        topics["commands"] = [c.describe() for c in COMMANDS]
    if args.topic != "all" and args.topic not in topics:
        raise CLIError("未知主题", hint="可用主题：" + ", ".join(topics))
    return topics if args.topic == "all" else {args.topic: topics[args.topic]}


def timing(args):
    from ashare.factor.timing.settings import STAGES, Settings

    if args.action == "check":
        if not args.path:
            raise CLIError("timing check 需要研究设定 JSON 路径")
        settings = Settings.load(args.path)
        return {
            "settings_hash": settings.hash,
            "symbol": settings.value["symbol"],
            "stages": settings.value["stages"],
        }
    if args.path:
        raise CLIError("timing guide 不接受路径，检查设定请用 timing check")
    return {
        "stages": STAGES,
        "guide": "用 timing check FILE 只读校验 UTC 设定，随后通过 Study.evaluate 挖掘。验证每候选一次，确认整份名单一次；预约失败不重试。",
        "reference": "docs/TIMING_EVAL.md",
    }


def render(command, data):
    if command == "help":
        return "usage: ashare <command> [options]\n\n" + "\n".join(
            f"ashare {c['name']:<22} {c['description']}" for c in data["commands"]
        )
    if command == "alpha check":
        lines = ["表达式通过：" + data["rewritten"]]
        lines += [
            f"字段：{', '.join(v['fields'])}；回看 {v['lookback']} 日；摘要 {v['digest'][:12]}"
            for v in data["variants"]
        ]
        lines += [f"改写 {r['operator']} → {r['equivalent']}" for r in data["rewrites"]]
        return "\n".join(lines + data["warnings"])
    if command == "alpha run":
        lines = [f"任务 {data['job']}；{'已入库' if data['saved'] else '未入库'}"]
        for row in data["items"]:
            summary = row["summary"]
            lines.append(
                f"{row['entry'] or '临时结果'}  夏普 样本内 {summary['is']['sharpe']} / 验证 {summary['validation']['sharpe']}"
            )
        lines += [f"改写 {r['operator']} → {r['equivalent']}" for r in data["rewrites"]]
        return "\n".join(lines + data["warnings"])
    return json_text(data)


def json_text(data):
    import json

    return json.dumps(json.loads(dumps(data)), ensure_ascii=False, indent=2)
