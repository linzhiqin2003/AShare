"""两个代理目录的研究手册必须同步，所有命令模板都能被当前解析器识别。"""

import re
import shlex
from pathlib import Path

import yaml

from ashare.cli.core import make_parser
from ashare.cli.forward import native_parser
from ashare.cli.registry import COMMANDS, FORWARDS

ROOT = Path(__file__).resolve().parents[2]
FILES = [
    ROOT / parent / "skills/ashare-cli/SKILL.md" for parent in (".agents", ".claude")
]


def test_identical_regular_skills_with_valid_frontmatter():
    assert all(p.is_file() and not p.is_symlink() for p in FILES)
    assert FILES[0].read_bytes() == FILES[1].read_bytes()
    text = FILES[0].read_text(encoding="utf-8")
    assert len(text.splitlines()) < 220
    start, header, body = text.split("---\n", 2)
    assert not start and body.strip()
    meta = yaml.safe_load(header)
    assert meta["name"] == "ashare-cli"
    assert isinstance(meta["description"], str) and meta["description"].strip()
    assert (
        re.search("[一-龥]", meta["description"]) and "A-share" in meta["description"]
    )
    private = ["/" + name + "/" for name in ("Users", "home")]
    private += [
        "ashare" + "data",
        "oss://",
        "private key",
        "api_key",
        "access_key",
        "token",
        "password",
        "secret",
    ]
    assert not any(word.casefold() in text.casefold() for word in private)


def test_skill_commands_registered_and_parseable():
    text = FILES[0].read_text(encoding="utf-8")
    _, _, body = text.split("---\n", 2)
    commands = {cmd.name for cmd in COMMANDS}
    parser = make_parser()
    found = set()
    # 同时检查行内示例和代码块，不运行任何命令（尤其是 --once、上传和取消）。
    for match in re.finditer(r"(?<![\w/.-])ashare[ \t]+([^`\n]+)", body):
        invocation = match.group(1)
        tokens = shlex.split(invocation)
        assert "--json" in tokens, invocation
        args, rest = parser.parse_known_args(tokens)
        assert args.command in commands, invocation
        found.add(args.command)
        if args.command in FORWARDS:
            module, prefix = FORWARDS[args.command]
            extra = rest[1:] if rest[:1] == ["--"] else rest
            if "--help" not in extra:
                native_parser(module).parse_args([*prefix, *extra])
        else:
            assert rest == [], invocation
    assert {
        "status",
        "guide",
        "alpha sweep",
        "alpha run",
        "alpha test",
        "data oss",
        "paper daily",
    } <= found
