"""python -m ashare.cli；spawn 重导入时不执行。"""

from . import main

if __name__ == "__main__":
    raise SystemExit(main())
