"""转债因子研究。只读样本内面板，不修改股票研究台的任务或留出台账。"""

from dataclasses import fields
from threading import Lock

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field


class CBRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    expressions: list[str] = Field(min_length=1, max_length=8)
    config: dict = Field(default_factory=dict)


def routes(data_root):
    router = APIRouter(prefix="/api/cb")
    running = Lock()

    @router.get("/fields")
    def describe():
        from ashare.factor.cb import catalog

        return catalog()

    @router.post("/research")
    def run(body: CBRequest):
        from ashare.factor.cb import CBConfig, Clause, research

        if not running.acquire(blocking=False):
            raise HTTPException(409, "已有可转债检验正在运行")
        try:
            opts = body.config.copy()
            if opts.keys() - {f.name for f in fields(CBConfig)}:
                raise HTTPException(422, "未知转债研究参数")
            try:
                if "clauses" in opts:
                    if not isinstance(opts["clauses"], list):
                        raise ValueError("条款须为数组")
                    opts["clauses"] = tuple(Clause(**row) for row in opts["clauses"])
                config = CBConfig(**opts)
            except (TypeError, OverflowError):
                raise HTTPException(422, "转债研究参数类型无效") from None
            return research(
                body.expressions, config, root=data_root, curves=True, limit=8
            )
        except FileNotFoundError:
            raise HTTPException(
                503, "缺少转债或正股面板，请检查数据目录与覆盖日期"
            ) from None
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None
        finally:
            running.release()

    return router
