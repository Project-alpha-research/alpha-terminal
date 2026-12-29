"""One view of the owner as stock, as an option and as no trade, side by side.

Example prompt: "I think NVDA goes to 108 in 20 days and I am wrong below 96. Stock, option or
nothing?"

    from alpha_terminal.options.view import one_view
    print(one_view("NVDA", target=108, days=20, wrong_at=96, risk=500))

Why it is built this way: the same view gives very different results as stock and as option, and
the difference is hard to see before the trade. So the size of each comes from the same money that
the owner is ready to lose, and the results stand in one table on the same day. The option's value
before its last day comes from a model, once with today's volatility and once with a lower one,
because it often falls after a report. Not trading is a choice too and has its own column. No column
is marked and no chance is given. It tests nothing: no ledger row and no try.
"""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta

from alpha_terminal.engine.costs import DEFAULT_COMMISSION_PCT
from alpha_terminal.options.chain import Chain, OptionsError
from alpha_terminal.options.explain import _above_zero, _finite_rate, _row
from alpha_terminal.options.model import at_expiry
from alpha_terminal.options.model import price as model_price
from alpha_terminal.options.source import SHARES, load_chain, read_expiry, today
from alpha_terminal.setup_lab import SetupLabError, load_bars
from alpha_terminal.sizing import position_size
from alpha_terminal.sizing.position import _count
from alpha_terminal.terminal_api import TerminalApi, TerminalApiError
from alpha_terminal.text import Reading, day

LIVES_LONGER = 1.5  # so that the option still has time left on the last day of the view
BEYOND_PCT = 10
EXAMPLE_FEE = 1.0
ROUNDING = 1e-9
HEADS = {"stock": "Stock", "option": "Option", "option_low": "", "nothing": "No trade"}


def _zero_or_more(value: object, sentence: str) -> float:
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        number = math.nan
    if not (math.isfinite(number) and number >= 0):
        raise OptionsError(sentence)
    return number


def _asked(view: dict) -> dict:
    """The owner's numbers, each checked before anything is asked for."""
    days, drop = view["days"], view["iv_drop"]
    if isinstance(days, bool) or not isinstance(days, int) or days < 1:
        raise OptionsError("days= must be a whole number above 0.")
    checked = {
        name: _above_zero(view[name], f"{name}= must be a number above 0.")
        for name in ("target", "wrong_at", "risk")
    }
    low = "iv_drop= must be a number from 0 to below 1, for example 0.2 for 20%."
    if (checked_drop := _zero_or_more(drop, low)) >= 1:
        raise OptionsError(low)
    pct = DEFAULT_COMMISSION_PCT if view["commission_pct"] is None else view["commission_pct"]
    return {
        **view,
        **checked,
        "iv_drop": checked_drop,
        "commission_pct": _zero_or_more(pct, "commission_pct= must be 0 or more."),
        "option_fee": _zero_or_more(view["option_fee"], "option_fee= must be 0 or more."),
        "rate": _finite_rate(view["rate"]),
    }


def _market(
    symbol: str, expiry: str | None, api: TerminalApi, now: datetime
) -> tuple[Chain | None, float, str, str]:
    """(the chain, the stock price, where it is from, why there is no chain)."""
    why = ""
    for asked in dict.fromkeys((expiry or "", "")):
        try:
            chain = load_chain(symbol, api, now, asked)
        except OptionsError as error:
            why = why or str(error)
            continue
        source = f"LSE's price of {chain.spot_at:%Y-%m-%d %H:%M} UTC"
        return (None if why else chain), chain.spot, source, why
    bars = load_bars(symbol, api=api, now=now)
    closed = day(int(bars["ts"].iloc[-1]))
    return None, float(bars["close"].iloc[-1]), f"the daily close of {closed}", why


def _days(count: int) -> str:
    return "1 day" if count == 1 else f"{count} days"


def _contract(chain: Chain, view: dict, kind: str, now: datetime) -> tuple[dict, int, str]:
    """(the chosen option with a usable price, the days until it expires, a nearer strike's fault).

    The last one is a sentence, and empty when the strike was given or is the nearest one.
    """
    days, expiry = view["days"], view["expiry"]
    table = chain.table
    if expiry is None:
        first = f"{today(now) + timedelta(days=math.ceil(LIVES_LONGER * days))}"
        later = table[table["kind"].eq(kind) & table["expiry"].ge(first)]
        if later.empty:
            raise OptionsError(
                f"LSE lists no {chain.symbol} {kind} that expires on {first} or later, "
                f"{LIVES_LONGER:g} times your {_days(days)}."
            )
        expiry = later["expiry"].min()
    left, passed_over = read_expiry(expiry, now)[1], ""
    if left < days:
        raise OptionsError(
            f"The option of {expiry} expires before the last day of your view, {_days(days)} away."
        )
    if view["strike"] is None:
        rows = table[table["kind"].eq(kind) & table["expiry"].eq(expiry)]
        if rows.empty:
            raise OptionsError(f"LSE lists no {chain.symbol} {kind} of {expiry}.")
        usable = rows[rows["why_not"].eq("")]
        closest, strike = (
            min(part["strike"], key=lambda k: (abs(k - chain.spot), k))
            for part in (rows, usable if len(usable) else rows)
        )
        if strike != closest:
            why = _row(chain, kind, closest, expiry)["why_not"]
            passed_over = f"The nearest strike, {closest:g}, is not used: {why}."
    else:
        strike = _above_zero(view["strike"], "strike= must be a number above 0.")
    row = _row(chain, kind, strike, expiry)
    name = f"{chain.symbol} {strike:g} {kind} of {expiry}"
    if row["why_not"]:
        raise OptionsError(f"No option column: {name}: {row['why_not']}.")
    if math.isnan(row["iv"]):
        raise OptionsError(f"No option column: {name}: LSE gives no volatility for this option.")
    return row, left, passed_over


def _option(chain: Chain, view: dict, kind: str, now: datetime) -> dict:
    row, left, passed_over = _contract(chain, view, kind, now)
    fees = 2 * view["option_fee"]
    each = row["price"] * SHARES + fees
    contracts = math.floor(view["risk"] / each + ROUNDING)
    if contracts < 1:
        with_fees = " with its fees" if fees else ""
        raise OptionsError(
            f"One contract costs {each:,.2f}{with_fees}, more than the {view['risk']:,.2f} you "
            "want to risk."
        )
    return {
        "kind": kind,
        "strike": float(row["strike"]),
        "expiry": row["expiry"],
        "price": float(row["price"]),
        "iv": float(row["iv"]),
        "traded": row["traded"],
        "days_left": left - view["days"],
        "contracts": contracts,
        "paid": contracts * row["price"] * SHARES,
        "fees": contracts * fees,
        "most_lost": contracts * each,
        "passed_over": passed_over,
    }


def _stock(symbol: str, view: dict, spot: float) -> tuple[dict | None, str]:
    """The shares that lose `risk` at the point where the view is wrong, or why there are none.

    `position_size` gets no `symbol`: it would read the market's daily bars for a worst day that
    this answer does not show. So a pair such as BTC/USD, which is bought in parts, is told here.
    """
    pct = view["commission_pct"]
    sized = position_size(
        view["risk"],
        entry=spot,
        stop=view["wrong_at"],
        risk_pct=100,
        commission_pct=pct,
        whole="/" not in symbol,
    )
    if not sized.data["shares"]:
        return None, f"No stock column: {sized.text}"
    data = sized.data
    return {"shares": data["shares"], "side": data["side"], "money": data["value"]}, ""


def _stock_result(stock: dict, spot: float, price: float, pct: float) -> float:
    way = 1 if stock["side"] == "long" else -1
    return stock["shares"] * (way * (price - spot) - pct / 100 * (spot + price))


def _option_result(option: dict, price: float, iv: float, rate: float) -> float:
    value = model_price(option["kind"], price, option["strike"], option["days_left"], iv, rate)
    return option["contracts"] * SHARES * value - option["paid"] - option["fees"]


def _results(view: dict, spot: float, stock: dict | None, option: dict | None) -> dict:
    """The table, the late move and the price beyond; a missing column has no key."""
    target, pct = view["target"], view["commission_pct"]
    table = []
    for word, price in (
        ("target", target),
        ("half the way", (spot + target) / 2),
        ("unchanged", spot),
        ("you are wrong", view["wrong_at"]),
    ):
        row: dict = {"word": word, "price": price}
        if stock:
            row["stock"] = _stock_result(stock, spot, price, pct)
        if option:
            low = option["iv"] * (1 - view["iv_drop"])
            row["option"] = _option_result(option, price, option["iv"], view["rate"])
            row["option_low"] = _option_result(option, price, low, view["rate"])
        table.append({**row, "nothing": 0.0})
    away = -1 if target > spot else 1
    beyond = view["wrong_at"] * (1 + away * BEYOND_PCT / 100)
    found = {"table": table, "late": {"nothing": 0.0}, "beyond": {"price": beyond}}
    if stock:
        found["late"]["stock"] = table[0]["stock"]
        found["beyond"]["stock"] = _stock_result(stock, spot, beyond, pct)
    if option:
        each = at_expiry(option["kind"], option["strike"], option["price"], target)
        found["late"]["option"] = each * SHARES * option["contracts"] - option["fees"]
        found["beyond"]["option"] = -option["most_lost"]
    return found


def _view_lines(symbol: str, view: dict, spot: float, source: str) -> list[str]:
    way = "up" if view["target"] > spot else "down"
    return [
        f"Your view: {symbol} goes from {spot:,.2f} {way} to {view['target']:,.2f} within "
        f"{_days(view['days'])}, and you are wrong at {view['wrong_at']:,.2f}. You are ready to "
        f"lose {view['risk']:,.2f}. The price now is {source}."
    ]


def _stock_lines(view: dict, stock: dict) -> list[str]:
    verb = "sell short" if stock["side"] == "short" else "buy"
    count = _count(stock["shares"], isinstance(stock["shares"], int))
    pct = view["commission_pct"]
    shown = f"{pct:.2f}" if round(pct, 2) == pct else f"{pct:g}"
    cost = (
        f"Commission {shown}% a side; it comes on top of the {view['risk']:,.2f}."
        if pct
        else "No commission is counted, so this column is not after costs."
    )
    line = f"Stock: {verb} {count}, {stock['money']:,.2f} in money. {cost}"
    if stock["side"] == "short":
        line += " What it costs to borrow the shares is not counted."
    return [line]


def _option_lines(view: dict, option: dict, symbol: str) -> list[str]:
    fee, count = view["option_fee"], option["contracts"]
    fees = f"Fee {fee:,.2f} for each contract and side"
    if fee == EXAMPLE_FEE:
        fees += ", an example: give option_fee= from your broker"
    named = f"{symbol} {option['strike']:g} {option['kind']} of {option['expiry']}"
    line = (
        f"Option: buy {count} {'contract' if count == 1 else 'contracts'} of the {named} at "
        f"{option['price']:,.2f}, {option['paid']:,.2f} in money. {fees}."
    )
    return [f"{line} {option['passed_over']}".rstrip()]


def _table_lines(view: dict, found: dict, last_day: str) -> list[str]:
    heads = {**HEADS, "option_low": f"Option, volatility {view['iv_drop']:.0%} lower"}
    names = [name for name in HEADS if name in found["table"][0]]
    lines = [
        f"The result in money after these costs on {last_day}, the last day of your view:",
        " | ".join(["Price", *(heads[name] for name in names)]),
    ]
    for row in found["table"]:
        cells = [f"{round(row[name], 2) + 0.0:+,.2f}" if row[name] else "0.00" for name in names]
        lines.append(" | ".join([f"{row['price']:,.2f} ({row['word']})", *cells]))
    return lines


def _later_lines(view: dict, found: dict, option: dict | None) -> list[str]:
    late, beyond = found["late"], found["beyond"]
    lines = []
    if option:
        stock = f"the stock {late['stock']:+,.2f}, " if "stock" in late else ""
        lines.append(
            f"If {view['target']:,.2f} comes only on the option's last day ({option['expiry']}): "
            f"{stock}the option {late['option']:+,.2f}, no trade 0.00."
        )
    ends = []
    if "stock" in beyond:
        ends.append(
            f"If the price opens {BEYOND_PCT}% beyond the point where you are wrong "
            f"({beyond['price']:,.2f}), the stock loses {-beyond['stock']:,.2f}."
        )
    if option:
        ends.append(f"The option never loses more than {option['most_lost']:,.2f}.")
    if ends:
        lines.append(" ".join(ends))
    return lines


def _notes(view: dict, stock: dict | None, option: dict | None) -> list[str]:
    lines = []
    if option:
        lines.append(
            "The option's values come from a model (Black, Scholes and Merton, a volatility of "
            f"{option['iv']:.0%}, a rate of {100 * view['rate']:g}%, no dividends). Its price is "
            f"the last trade and not a quote ({option['traded']:%Y-%m-%d %H:%M} UTC)."
        )
    if stock and option:
        lines.append("The two positions do not need the same money.")
    return [*lines, "No chance is given for any row."]


def one_view(
    symbol: str,
    target: float,
    days: int,
    wrong_at: float,
    risk: float,
    *,
    strike: float | None = None,
    expiry: str | None = None,
    commission_pct: float | None = None,
    option_fee: float = EXAMPLE_FEE,
    rate: float = 0.04,
    iv_drop: float = 0.2,
    api: TerminalApi | None = None,
    now: datetime | None = None,
) -> Reading:
    """What the stock, a bought option and no trade give when the view is right, late or wrong.

    A `target` above the price means buying the stock or a call, one below it selling short or a
    put. `days` are calendar days and `risk` is the money you are ready to lose at `wrong_at`.
    `option_fee` is money for each contract and side; `iv_drop` is how far the volatility falls in
    the second option column (0.2 is 20%).
    """
    symbol, api, now = symbol.strip().upper(), api or TerminalApi(), now or datetime.now(UTC)
    given = {"target": target, "days": days, "wrong_at": wrong_at, "risk": risk, "strike": strike}
    given |= {"commission_pct": commission_pct, "option_fee": option_fee, "rate": rate}
    try:
        view = _asked({**given, "iv_drop": iv_drop})
        view["expiry"] = None if expiry is None else read_expiry(expiry, now)[0]
        chain, spot, source, why = _market(symbol, view["expiry"], api, now)
        if math.isclose(view["target"], spot, rel_tol=ROUNDING):
            raise OptionsError(
                f"The target is the price now ({spot:,.2f}), so there is no view to show."
            )
        up = view["target"] > spot
        if (view["wrong_at"] >= spot) if up else (view["wrong_at"] <= spot):
            raise OptionsError(
                "wrong_at= must lie on the other side of the price than the target: the price is "
                f"{spot:,.2f} now."
            )
    except (OptionsError, SetupLabError, TerminalApiError) as error:
        return Reading(str(error), {})
    stock, no_stock = _stock(symbol, view, spot)
    option = None
    if chain is not None:
        try:
            option = _option(chain, view, "call" if up else "put", now)
        except OptionsError as error:
            why = str(error)
    found = _results(view, spot, stock, option)
    last_day = f"{today(now) + timedelta(days=view['days'])}"
    lines = _view_lines(symbol, view, spot, source)
    lines += _stock_lines(view, stock) if stock else [no_stock]
    lines += _option_lines(view, option, symbol) if option else [why]
    lines += _table_lines(view, found, last_day)
    lines += _later_lines(view, found, option)
    lines += _notes(view, stock, option)
    return Reading("\n".join(lines), {"price": spot, "stock": stock, "option": option, **found})
