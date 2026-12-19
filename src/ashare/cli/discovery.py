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
            "memory status 查看历史探索地图与累计试验数；alpha check 检查改写，alpha sweep 用 weights_only 批量筛选 IS（可配 --gpu / --gpu-full、--max-library-corr 与 --hypothesis），按日盈亏相关去重。冻结后才用 --validate-top。",
            "alpha run 同时评估样本内和验证期，默认入库；使用返回的 entry 调 alpha corr、library compare、backtest entry。",
            "portfolio combine 在样本内去重加权合成多因子，ml fuse 滚动训练多模型（ridge/lgbm/mlp/cs_attn/gru）并因果融合为统一 Alpha 面板 NPZ，portfolio optimize（支持 --signal）接入风险模型与 Rust 凸优化跑真实 A 股成本回测并自动登记 Tearsheet 到报告中心。",
            "report factor / report compare 生成离线 HTML + PNG 并登记到报告中心，stdout 仅返回精简指标与告警，浏览器打开 Web 报告查看器即可查阅。",
            "data oss status 查看共享数据，拉取扩展字段可按需用 --fields-groups core / moneyflow / financial 和 --fields-years；热字段自动走版本化 mmap 缓存。",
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
            "--json 成功在 stdout，错误在 stderr；先检查退出码。Agent 调用建议设 --max-bytes 或 ASHARE_CLI_MAX_BYTES 防止超长输出撑爆上下文。",
            "data fields 查询 8,987 个扩展字段时，优先用 --summary、--group、--limit 或 --output 写文件，避免全量打印。",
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
        "guide": "用 timing check FILE 只读校验 UTC 设定，用 btc catalog、btc sweep、btc evaluate 和 btc combine 或 Study.evaluate 挖掘。验证每候选一次，确认整份名单一次；预约失败不重试。",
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
    if command == "report factor":
        m_is, m_va = data["metrics"]["is"], data["metrics"]["validation"]
        lines = [
            f"因子报告 {data['title']}（{data.get('id') or '未登记'}）",
            f"表达式：{data['expression']}",
            f"夏普：样本内 {m_is.get('sharpe')} / 验证 {m_va.get('sharpe')}；年化 {m_is.get('return')} / {m_va.get('return')}",
        ]
        if data.get("alerts"):
            lines.append("提示：" + "；".join(a["title"] for a in data["alerts"]))
        if data.get("html"):
            lines.append("HTML：" + data["html"])
        if data.get("viewer_url"):
            lines.append("查看器：" + data["viewer_url"])
        return "\n".join(lines)
    if command == "report compare":
        blend = data.get("blend") or {}
        lines = [
            f"对比报告 {data['title']}（{data['count']} 个因子，{data.get('id') or '未登记'}）",
            f"等权组合样本内夏普：{blend.get('sharpe')}，平均相关：{blend.get('avg_pairwise_corr')}",
        ]
        if data.get("html"):
            lines.append("HTML：" + data["html"])
        if data.get("viewer_url"):
            lines.append("查看器：" + data["viewer_url"])
        return "\n".join(lines)
    if command == "report list":
        if not data.get("items"):
            return "报告中心暂无报告。可用 ashare report factor / report compare 生成。"
        return "\n".join(
            f"{item['id']}  [{item['kind']}]  {item['title']}  ({item['created_at']})"
            for item in data["items"]
        )
    if command == "memory status":
        lines = [
            f"探索记忆：{data['total_sessions']} 次扫描，累计 {data['total_sims']} 组回测，"
            f"{data['unique_expressions']} 个唯一表达式（通过 {data['passed_expressions']}），"
            f"Bonferroni t 门槛 {data['bonferroni_t_threshold']}"
        ]
        for row in data.get("by_group", [])[:8]:
            lines.append(
                f"  组 {row['group']:<14} 表达式 {row['unique_exprs']} / 通过 {row['passed']} / 最高夏普 {row['best_sharpe']}"
            )
        return "\n".join(lines)
    if command == "ml fuse":
        is_m = data.get("is") or {}
        lines = [
            f"ML/DL 融合 {data['title']}（{data['features']} 特征，{data['blend']}）",
            f"样本内夏普：{is_m.get('sharpe')}，年化：{is_m.get('return')}，IC：{is_m.get('ic')}",
            "模型权重："
            + "，".join(f"{k}={v:.2f}" for k, v in (data.get("weights") or {}).items()),
            f"Alpha 信号：{data['signal_path']}",
        ]
        if data.get("viewer_url"):
            lines.append("查看器：" + data["viewer_url"])
        return "\n".join(lines)
    if command == "portfolio optimize":
        is_m = data.get("is") or {}
        opt = data.get("optimization") or {}
        lines = [
            f"多因子组合 {data['title']}（{len(data['factors'])} 因子 · {data['mode']}）",
            f"样本内真实回测：年化 {is_m.get('annual_return')} / 夏普 {is_m.get('sharpe')} / 最大回撤 {is_m.get('max_drawdown')}",
            f"优化求解：{opt.get('solved')}/{opt.get('rebalances')} 期成功（放松 {opt.get('relaxed')} 期，模型 {opt.get('risk_model')}）",
        ]
        if data.get("viewer_url"):
            lines.append("查看器：" + data["viewer_url"])
        return "\n".join(lines)
    return json_text(data)


def json_text(data):
    import json

    return json.dumps(json.loads(dumps(data)), ensure_ascii=False, indent=2)
