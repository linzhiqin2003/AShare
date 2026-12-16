"""在新解释器里检查两个插件入口，避免 pytest 自身已导入的模块干扰。"""

import json
import subprocess
import sys

import pytest


@pytest.mark.parametrize(
    ("module", "argv"),
    [
        ("ashare.paper", ["plugins", "list", "--json"]),
        ("ashare.cli", ["paper", "plugins", "list", "--json"]),
    ],
)
def test_plugin_list_without_market_runtime(module, argv):
    code = """
import runpy
import sys
from importlib import metadata

# 第三方插件可以有自己的行情依赖。这里只检查内置插件。
metadata.entry_points = lambda **kw: ()
sys.argv = sys.argv[1:]
try:
    runpy.run_module(sys.argv[0], run_name="__main__", alter_sys=True)
except SystemExit as error:
    assert error.code == 0
unexpected = {"ashare.paper.runner", "ashare.paper.source", "ashare.paper.storage",
              "ashare.paper.ops.context"}.intersection(sys.modules)
assert not unexpected, sorted(unexpected)
"""
    result = subprocess.run(
        [sys.executable, "-c", code, module, *argv], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
    listing = json.loads(result.stdout)
    if module == "ashare.cli":
        assert listing["schema"] == "ashare.cli/1"
        assert listing["command"] == "paper plugins"
        listing = listing["data"]["result"]
    assert set(listing["brokers"]) == {"paper", "paperbroker"}
    assert listing["brokers"]["paper"]["is_live"] is False
    assert set(listing["feeds"]) == {"tushare_rt", "replay", "minute"}
    assert set(listing["hooks"]) == {"audit_log"}
