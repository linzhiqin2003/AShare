from typing import Any

from numpy.typing import NDArray

BUILD_MARKER: str
SOURCE_SHA256: str
VALIDATION_CHUNK: int

class ExposureCache:
    def __init__(self, rows: int, pools: int, cache_prices: bool = False) -> None: ...

def _numpy_sums(probes: list[NDArray]) -> NDArray: ...
def run_weights_batch(
    returns: NDArray,
    buy: NDArray,
    sell: NDArray,
    targets: list[tuple[NDArray, NDArray, int, int, float, float, bool]],
) -> list[dict[str, Any]]: ...
def run_group_weights(
    factor: NDArray,
    logcap: NDArray,
    industry: NDArray,
    vectors: list[NDArray],
    universes: list[NDArray],
    price: NDArray,
    close: NDArray,
    adjustment: NDArray,
    buy: NDArray,
    sell: NDArray,
    options: tuple[int, int, int, int, int, bool, bool, bool, int, bool, bool],
    cache: ExposureCache | None = None,
    variants: list[tuple[int, bool, bool, int]] | None = None,
) -> list[dict[str, Any]] | list[list[dict[str, Any]]]: ...

_ProductMarket = tuple[
    list[NDArray],
    list[NDArray],
    list[NDArray],
    list[float],
    list[bool],
    NDArray,
    tuple[NDArray, NDArray, NDArray, NDArray, NDArray],
    tuple[NDArray, NDArray, NDArray, list[NDArray]],
    Any,
]
_ProductSchedule = tuple[NDArray, NDArray, NDArray, NDArray]
_ProductOutput = tuple[dict[str, Any], dict[str, int | float]]

def simulate_futures_products(
    market: _ProductMarket,
    schedule: _ProductSchedule,
    weights: NDArray,
    kind: str,
    validate: bool,
) -> _ProductOutput: ...
def simulate_futures_products_batch(
    market: _ProductMarket,
    schedule: _ProductSchedule,
    weights_list: list[NDArray],
    kind: str,
    validate: bool,
    threads: int,
) -> list[_ProductOutput]: ...

_PortfolioSpec = tuple[
    tuple[tuple[float, float], ...],
    float | None,
    bool,
    float | None,
    int,
    float | None,
    int,
    float | None,
    float,
    float,
    float,
    bool,
]

def run(
    floats: list[NDArray],
    masks: list[NDArray],
    plans: list[tuple[NDArray, NDArray, NDArray, NDArray, int, NDArray]],
    vectors: list[NDArray],
    scalars: list[float],
    flags: list[bool],
    first_delist: NDArray,
    actions: tuple[NDArray, NDArray, NDArray, NDArray, NDArray],
    future: tuple[NDArray, NDArray, NDArray, list[NDArray]],
    validated: list[bool],
    context: tuple[bool, bool],
    threads: int,
    rule_spec: Any = None,
    portfolio_spec: _PortfolioSpec | None = None,
) -> list[dict[str, Any]]: ...
def run_batch(
    floats: list[NDArray],
    masks: list[NDArray],
    plans: list[tuple[NDArray, NDArray, NDArray, NDArray, int, NDArray]],
    vectors: list[NDArray],
    scalars: list[float],
    flags: list[bool],
    first_delist: NDArray,
    actions: tuple[NDArray, NDArray, NDArray, NDArray, NDArray],
    future: tuple[NDArray, NDArray, NDArray, list[NDArray]],
    validated: list[bool],
    context: tuple[bool, bool],
    threads: int,
    rule_spec: Any = None,
    portfolio_spec: _PortfolioSpec | None = None,
) -> dict[str, Any]: ...
def prepare_market(
    price: NDArray,
    close: NDArray,
    buy: NDArray,
    sell: NDArray,
    volume: NDArray,
    split: NDArray,
    dividend: NDArray,
    delist: NDArray,
    can_short: NDArray,
    validate: bool,
    action_days: NDArray | None = None,
    action_cols_in: NDArray | None = None,
    action_split_in: NDArray | None = None,
    action_div_in: NDArray | None = None,
) -> tuple[NDArray, NDArray, NDArray, NDArray, NDArray, NDArray]: ...
def extract_actions(
    split: NDArray, cash_div: NDArray, nan_as_none: bool, validate: bool
) -> tuple[NDArray, NDArray, NDArray, NDArray]: ...
def replace_nan(arr: NDArray, fill: float) -> NDArray: ...
def _fill_forward(source: NDArray) -> NDArray: ...
def validate_ohlc(open: NDArray, high: NDArray, low: NDArray) -> None: ...
def from_dense(
    weights: NDArray, limits: NDArray, validate: bool, kind: int = 0
) -> tuple[NDArray, NDArray, NDArray, NDArray, NDArray, bool, float]: ...
def validate_crypto(
    kind: NDArray,
    margin: NDArray,
    extras: list[NDArray],
    liquidation: list[NDArray],
    t: int,
) -> None: ...
def validate_futures(
    kind: NDArray,
    multiplier: NDArray,
    expiry: NDArray,
    settlement: NDArray,
    action_cols: NDArray,
    split: NDArray,
    dividend: NDArray,
    delist: NDArray,
    rates: list[tuple[str, NDArray]],
) -> None: ...
def check_plan(
    days: NDArray,
    indptr: NDArray,
    cols: NDArray,
    weights: NDArray,
    validate: bool,
    kind: int = 0,
) -> tuple[bool, bool, float]: ...
def run_batch_summary(
    floats: list[NDArray],
    masks: list[NDArray],
    plans: list[tuple[NDArray, NDArray, NDArray, NDArray, int, NDArray]],
    vectors: list[NDArray],
    scalars: list[float],
    flags: list[bool],
    first_delist: NDArray,
    actions: tuple[NDArray, NDArray, NDArray, NDArray, NDArray],
    future: tuple[NDArray, NDArray, NDArray, list[NDArray]],
    validated: list[bool],
    context: tuple[bool, bool],
    threads: int,
    rule_spec: Any = None,
    portfolio_spec: _PortfolioSpec | None = None,
) -> dict[str, Any]: ...

class Simulator:
    def __init__(self, *args: Any, **kwargs: Any) -> None: ...
    def held_cols(self) -> NDArray: ...
    def arrays(self) -> tuple[NDArray, ...]: ...
    def scalars(self) -> tuple[int, float, float, bool, bool]: ...
    def state_info(self, legacy_wallet: bool) -> tuple[Any, ...]: ...
    def opening_feasible(
        self, target: NDArray, prices: NDArray, flow: float
    ) -> bool: ...
    def step(
        self,
        cols: NDArray | None,
        weights: NDArray | None,
        limits: NDArray | None,
        flow: float | None,
    ) -> tuple[Any, ...]: ...
    def result(self) -> dict[str, Any]: ...
    def snapshot(self, digest: bytes | None = None) -> bytes: ...
    def load(self, blob: bytes, digest: bytes | None = None) -> None: ...
