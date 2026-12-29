"""Lab program: many markets' trades as one account, in the Nautilus backtest engine.

It is started by `alpha_terminal.lab.run_lab("portfolio_test", ...)`, so the terminal never imports
Nautilus. The strategy script has already run, once a market, in the terminal; what arrives here is
its trades and the share of the account each should get. Nautilus holds the clock, the orders, the
fills, the positions, the commission and the account; the strategy below only decides sizes,
because a size depends on what the whole account is worth at that open.

Why it is built this way (the feed follows Project-ALPHA's `alpha_backtest.feed`):
- Prices reach Nautilus as quotes, in the order a day has them: the opens, then each price the
  script itself set inside a bar, then the closes. An order fills on the quote before it, so an
  entry at an open knows nothing of that day's high, low or close.
- Quotes are sent only for a market with a position or a fill that day; the others change nothing.
- One venue in hedging mode, so two trades in one market stay two trades.
- Prices and money carry 9 or more decimals. Cents would round every commission.
- Sizes carry up to 9 decimals, fewer in a market with a low price: Nautilus keeps a position as a
  double, which holds about 15 digits. With more, an exit can leave a rest of the position open.
  An instrument has one count of decimals for the whole test, so it is chosen from the market's
  lowest open, which may come later than a trade. It sets only how finely a size is rounded down: a
  market that later falls to a thousandth moves an earlier account by less than 1 part in a million.
- Daily bars do not say in what order prices inside a bar came. On one day, the exits of earlier
  trades are taken first, then the entries, then the exits of that day's trades; the caller says so.
- Never above 1x: an entry gets at most what the account is worth less what it already holds, less
  its commission. When several entries want more than that, each is cut by the same share.

Payload: `ts` in seconds, `open` and `close` as (days, markets), `capital`, `rate` and `trades`, a
list of {"market", "entry_day", "exit_day", "long", "entry_price", "exit_price", "entry_inside",
"exit_inside", "share"}. Answer: `equity` and `exposure`, one figure a day at the close, `fills`,
the numbers of the trades that were `cut`, not taken in a `full` account or not taken in an `empty`
one, and `highest_exposure`.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field
from decimal import Decimal

import numpy as np
from lab_io import ProgramError, serve
from nautilus_trader.backtest.engine import BacktestEngine, BacktestEngineConfig
from nautilus_trader.backtest.models import FeeModel
from nautilus_trader.common.config import LoggingConfig
from nautilus_trader.config import RiskEngineConfig, StrategyConfig
from nautilus_trader.model.data import QuoteTick
from nautilus_trader.model.enums import AccountType, AssetClass, CurrencyType, OmsType, OrderSide
from nautilus_trader.model.identifiers import InstrumentId, PositionId, Symbol, Venue
from nautilus_trader.model.instruments import Cfd
from nautilus_trader.model.objects import Currency, Money, Price, Quantity
from nautilus_trader.trading.strategy import Strategy

VENUE = Venue("SIM")
PRICE_DIGITS, MOST_SIZE_DIGITS, MONEY_DIGITS = 12, 9, 9
# The account's own unit: a dollar with more decimals than cents.
MONEY = Currency("ACC", MONEY_DIGITS, 0, "Account money", CurrencyType.FIAT)
MOST = 1e12  # Nautilus counts money and shares up to about 1.7e13; an account may still grow
DOUBLE_DIGITS = 14  # digits of a size that a double keeps with one to spare
GROWTH = 1000  # room in the count of digits for an account that grows
SECOND = 1_000_000_000
INSIDE, CLOSE = 12 * 3600 * SECOND, 23 * 3600 * SECOND


class ShareOfValue(FeeModel):
    """Commission as a share of the traded value, on each side."""

    def __init__(self, rate: float) -> None:
        super().__init__()
        self._rate = rate

    def get_commission(self, order, fill_qty, fill_px, instrument) -> Money:
        return Money(float(fill_qty) * float(fill_px) * self._rate, MONEY)


@dataclass
class Step:
    """What the account does once the quotes of one moment are in."""

    quotes: dict[int, float] = field(default_factory=dict)  # market number: price
    exits: list[int] = field(default_factory=list)  # of trades entered at an earlier moment
    entries: list[int] = field(default_factory=list)
    same: list[int] = field(default_factory=list)  # exits of trades entered at this moment
    day: int | None = None  # set on the closes: the day whose figures are taken


def plan(trades: list[dict], ts: np.ndarray, opened: np.ndarray, closed: np.ndarray) -> dict:
    """The moments of the test in time order, {nanoseconds: Step}."""
    steps: dict[int, Step] = defaultdict(Step)
    inside: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for number, trade in enumerate(trades):
        m, first, last = trade["market"], trade["entry_day"], trade["exit_day"]
        for day in range(first, last + 1):
            start = int(ts[day]) * SECOND
            if math.isfinite(opened[day, m]):
                steps[start].quotes[m] = opened[day, m]
            if math.isfinite(closed[day, m]):
                steps[start + CLOSE].quotes[m] = closed[day, m]
        # On one bar: exits of earlier trades, then entries, then exits of the same bar's trades.
        same = first == last
        if trade["entry_inside"]:
            inside[first].append((1, number))
        else:
            steps[int(ts[first]) * SECOND].entries.append(number)
        if trade["exit_inside"] or (same and trade["entry_inside"]):
            inside[last].append((2 if same else 0, number))
        else:
            step = steps[int(ts[last]) * SECOND]
            (step.same if same else step.exits).append(number)
    for day, fills in inside.items():
        # Each has a price of its own, so each has a moment of its own.
        for place, (kind, number) in enumerate(sorted(fills)):
            step = steps[int(ts[day]) * SECOND + INSIDE + place * 1000]
            price = trades[number]["entry_price" if kind == 1 else "exit_price"]
            step.quotes[trades[number]["market"]] = price
            (step.entries if kind == 1 else step.exits).append(number)
    for day, at in enumerate(ts):
        if (key := int(at) * SECOND + CLOSE) in steps:
            steps[key].day = day
    return dict(sorted(steps.items()))


class Account(Strategy):
    """Sends the planned orders and sizes each entry from the whole account."""

    def __init__(self, steps: dict, trades: list[dict], ids: list, rate: float, days: int) -> None:
        super().__init__(StrategyConfig(strategy_id="ACCOUNT-1"))
        self._steps, self._trades, self._ids, self._rate = steps, trades, ids, rate
        self._seen, self._waiting, self._step = 0, set(), None
        self._price: dict[int, float] = {}
        self._held: dict[int, tuple[int, float]] = {}  # trade: market, signed size
        self._same: list[int] = []  # exits that wait for this moment's entries to fill
        self._instruments: dict = {}
        self._market_of = {iid: m for m, iid in enumerate(ids)}
        self.equity, self.exposure = np.full(days, np.nan), np.full(days, np.nan)
        self.cut: list[int] = []
        self.full: list[int] = []  # not taken: every part of the account was in use
        self.empty: list[int] = []  # not taken: nothing was left in the account
        self.refused: list[str] = []
        self.highest = 0.0  # exposure over equity just after an entry

    def on_start(self) -> None:
        for number in sorted({t["market"] for t in self._trades}):
            self._instruments[number] = self.cache.instrument(self._ids[number])
            self.subscribe_quote_ticks(self._ids[number])

    def on_quote_tick(self, tick: QuoteTick) -> None:
        self._price[self._market_of[tick.instrument_id]] = float(tick.bid_price)
        self._seen += 1
        step = self._steps[tick.ts_event]
        if self._seen < len(step.quotes):
            return
        self._seen = 0
        if step.day is not None:
            worth = self._worth()
            self.equity[step.day] = worth
            self.exposure[step.day] = self._held_value() / worth if worth > 0 else np.nan
        self._step = step
        if not self._send_exits(step.exits):
            self._send_entries()

    def _worth(self) -> float:
        return float(self.portfolio.equity(VENUE)[MONEY])

    def _held_value(self) -> float:
        return sum(abs(size) * self._price[m] for m, size in self._held.values())

    def _send(self, number: int, side: OrderSide, size: Quantity, close: bool) -> None:
        order = self.order_factory.market(
            self._ids[self._trades[number]["market"]], side, size, reduce_only=close
        )
        self._waiting.add(order.client_order_id)
        self.submit_order(order, position_id=PositionId(f"T-{number}"))

    def _send_exits(self, numbers: list[int]) -> bool:
        going = [n for n in numbers if n in self._held]
        for number in going:
            market, size = self._held.pop(number)
            side = OrderSide.SELL if size > 0 else OrderSide.BUY
            digits = self._instruments[market].size_precision
            self._send(number, side, Quantity(abs(size), digits), close=True)
        return bool(going)

    def _send_entries(self) -> None:
        """Runs once the step's exits have filled, so their money is free."""
        step, self._step = self._step, None
        if step is None or not step.entries:
            return
        worth = self._worth()
        if worth <= 0:
            self.empty += step.entries
            return
        room = max(0.0, worth - self._held_value())
        wanted = {n: worth * self._trades[n]["share"] for n in step.entries}
        total = sum(wanted.values())
        scale = min(1.0, room / total) if total > 0 else 0.0
        sized = []
        for number, money in wanted.items():
            trade = self._trades[number]
            size = money * scale / (1 + self._rate) / self._price[trade["market"]]
            digits = self._instruments[trade["market"]].size_precision
            size = math.floor(size * 10**digits) / 10**digits
            # A cut of less than one part in a million is rounding, not a full account.
            if size <= 0 or scale < 1e-6:
                self.full.append(number)
                continue
            if size > MOST:
                raise ProgramError(
                    f"The account would hold more than {MOST:.0e} shares of a market priced at "
                    f"{self._price[trade['market']]:g}, more than Nautilus can count. "
                    "Use a smaller capital."
                )
            if scale < 1 - 1e-6:
                self.cut.append(number)
            sized.append((number, size, digits))
        self._same = step.same
        for number, size, _ in sized:
            long = self._trades[number]["long"]
            self._held[number] = (self._trades[number]["market"], size if long else -size)
        for number, size, digits in sized:
            side = OrderSide.BUY if self._trades[number]["long"] else OrderSide.SELL
            self._send(number, side, Quantity(size, digits), close=False)

    def on_order_filled(self, event) -> None:
        self._waiting.discard(event.client_order_id)
        if self._waiting:
            return
        if self._step is not None:
            self._send_entries()
            return
        if self._held and (worth := self._worth()) > 0:
            self.highest = max(self.highest, self._held_value() / worth)
        same, self._same = self._same, []
        self._send_exits(same)

    def on_order_rejected(self, event) -> None:
        self.refused.append(str(event.reason))

    def on_order_denied(self, event) -> None:
        self.refused.append(str(event.reason))


def _size_digits(opened: np.ndarray, capital: float) -> int:
    """The decimals of a size with which the largest likely position still fits in a double."""
    lowest = opened[opened > 0].min(initial=np.inf)
    whole = len(str(int(GROWTH * capital / lowest)))
    return min(MOST_SIZE_DIGITS, max(0, DOUBLE_DIGITS - whole))


def _instrument(iid: InstrumentId, size_digits: int) -> Cfd:
    """A plain carrier for one market. Nautilus's equity takes whole shares only; this does not."""
    return Cfd(
        instrument_id=iid,
        raw_symbol=iid.symbol,
        asset_class=AssetClass.EQUITY,
        quote_currency=MONEY,
        price_precision=PRICE_DIGITS,
        size_precision=size_digits,
        price_increment=Price(10**-PRICE_DIGITS, PRICE_DIGITS),
        size_increment=Quantity(10**-size_digits, size_digits),
        ts_event=0,
        ts_init=0,
        margin_init=Decimal(0),
        margin_maint=Decimal(0),
    )


def _quotes(steps: dict, instruments: dict[int, Cfd]) -> list[QuoteTick]:
    # Every order fills whole: size does not move the price.
    depth = {m: Quantity(MOST, i.size_precision) for m, i in instruments.items()}
    out = []
    for at, step in steps.items():
        for m, value in step.quotes.items():
            price = Price(value, PRICE_DIGITS)
            out.append(QuoteTick(instruments[m].id, price, price, depth[m], depth[m], at, at))
    return out


def _fills(engine: BacktestEngine) -> list[dict]:
    """Nautilus's own record of each closed trade."""
    return [
        {
            "trade": int(str(p.id).removeprefix("T-")),
            "size": float(p.peak_qty),
            "entry_price": float(p.avg_px_open),
            "exit_price": float(p.avg_px_close),
            "entry_ts": int(p.ts_opened) // SECOND,
            "exit_ts": int(p.ts_closed) // SECOND,
            "pnl": p.realized_pnl.as_double(),
            "commission": sum(c.as_double() for c in p.commissions()),
        }
        for p in engine.cache.positions_closed()
    ]


def main(request: dict) -> dict:
    trades, capital = request["trades"], request["capital"]
    ts, opened, closed = request["ts"], request["open"], request["close"]
    if capital > MOST:
        raise ProgramError(f"capital must be {MOST:.0e} or less: Nautilus cannot count more money.")
    ids = [InstrumentId(Symbol(f"M{m}"), VENUE) for m in range(opened.shape[1])]
    steps = plan(trades, ts, opened, closed)
    Currency.register(MONEY, overwrite=True)
    engine = BacktestEngine(
        BacktestEngineConfig(
            logging=LoggingConfig(bypass_logging=True),
            # Its guard refuses more than 100 orders in a second, and a test sends all the orders of
            # one open in the same instant. Sizes are kept at 1x by the strategy.
            risk_engine=RiskEngineConfig(bypass=True),
        )
    )
    engine.add_venue(
        venue=VENUE,
        oms_type=OmsType.HEDGING,
        account_type=AccountType.MARGIN,  # a cash account cannot sell short
        base_currency=MONEY,
        starting_balances=[Money(capital, MONEY)],
        default_leverage=Decimal(1),
        fee_model=ShareOfValue(request["rate"]),
        bar_execution=False,
    )
    instruments = {
        m: _instrument(ids[m], _size_digits(opened[:, m], capital))
        for m in sorted({t["market"] for t in trades})
    }
    for instrument in instruments.values():
        engine.add_instrument(instrument)
    engine.add_data(_quotes(steps, instruments))
    account = Account(steps, trades, ids, request["rate"], len(ts))
    engine.add_strategy(account)
    engine.run()
    done = _fills(engine)
    left_out = len(account.full) + len(account.empty)
    if len(done) + left_out != len(trades) or account.refused:
        why = f" ({account.refused[0].rstrip('. ')})" if account.refused else ""
        raise ProgramError(
            f"No result was made, because Nautilus closed {len(done)} of "
            f"{len(trades) - left_out} trades{why}; "
            "this is a fault of the test and not of the idea."
        )
    engine.dispose()
    return {
        "equity": account.equity,
        "exposure": account.exposure,
        "fills": sorted(done, key=lambda f: f["trade"]),
        "full": account.full,
        "empty": account.empty,
        "cut": account.cut,
        "highest_exposure": account.highest,
    }


if __name__ == "__main__":
    serve(main)
