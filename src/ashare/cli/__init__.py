"""统一的研究命令行；导入不会提交任务或创建子进程。"""


def main(argv=None):
    from .core import main as run

    return run(argv)
