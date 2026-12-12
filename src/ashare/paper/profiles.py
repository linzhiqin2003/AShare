"""将账户的回测设置换算为模拟券商的定点费率与整手规则。"""

from dataclasses import replace
from decimal import ROUND_HALF_UP, Decimal

from paperbroker import Costs, Instrument, Lots, MarketConfig, money


def _ppm(rate, scale=1_000_000):
    return int((Decimal(str(rate)) * scale).to_integral_value(rounding=ROUND_HALF_UP))


def _profile(symbol: str) -> Instrument:
    if symbol.startswith(("688", "689")) and symbol.endswith(".SH"):
        return Instrument(lots=Lots(step=1, minimum=200), profile_id="star-v1")
    if symbol.endswith(".BJ"):
        return Instrument(lots=Lots(step=1, minimum=100), profile_id="bse-v1")
    if (
        symbol.endswith(".SH") and symbol.startswith(("51", "52", "56", "58", "50"))
    ) or (symbol.endswith(".SZ") and symbol.startswith(("15", "16"))):
        return Instrument(tick=10, profile_id="fund-v1", costs=Costs(sell_tax_ppm=0))
    return Instrument()


def instrument(symbol: str, *, settings=None) -> Instrument:
    profile = _profile(symbol)
    if settings is None:
        return profile
    from ashare.platform.backtest.settings import DEFAULTS

    s = DEFAULTS | settings
    transfer = 0 if profile.profile_id == "fund-v1" else 10
    return replace(
        profile,
        costs=replace(
            profile.costs,
            commission_ppm=_ppm(s["commission"]),
            minimum=money(s["commission_min"]),
            fee_rate_buy_ppm=transfer,
            fee_rate_sell_ppm=transfer,
        ),
        lots=replace(profile.lots, minimum=max(profile.lots.step, profile.lots.minimum))
        if s["lots"] == "board"
        else Lots(step=1, minimum=1),
    )


def configuration(symbols: list[str], *, settings=None) -> MarketConfig:
    profiles = {s: instrument(s, settings=settings) for s in symbols}
    if settings is None:
        return MarketConfig(instruments=profiles)
    from ashare.platform.backtest.settings import DEFAULTS

    s = DEFAULTS | settings
    stock = instrument("600000.SH", settings=s)
    return MarketConfig(
        instruments=profiles,
        costs=stock.costs,
        lots=stock.lots,
        dividend_tax_ppm=_ppm(s["dividend_tax"]),
        slippage_ppm=_ppm(s["slippage_bps"], 100),
    )


def from_native(config: dict) -> tuple[float, MarketConfig]:
    config = config.copy()
    cash = config.pop("initial_cash") / 10_000
    config.pop("symbols")
    profiles = {}
    for raw in config.pop("instruments"):
        profile = raw.copy()
        name = profile.pop("name")
        profile["costs"], profile["lots"] = (
            Costs(**profile["costs"]),
            Lots(**profile["lots"]),
        )
        profiles[name] = Instrument(**profile)
    config["costs"], config["lots"] = Costs(**config["costs"]), Lots(**config["lots"])
    return cash, MarketConfig(**config, instruments=profiles)
