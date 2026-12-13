# 用与 uv sync 相同的项目环境生成启动脚本。
CLI_PYTHON := $(or $(UV_PROJECT_ENVIRONMENT),.venv)/bin/python
.PHONY: install-cli uninstall-cli
install-cli:
	@"$(CLI_PYTHON)" bench/cli/install.py --bin-dir "$(CLI_BIN_DIR)"
uninstall-cli:
	@"$(CLI_PYTHON)" bench/cli/install.py --bin-dir "$(CLI_BIN_DIR)" --uninstall
