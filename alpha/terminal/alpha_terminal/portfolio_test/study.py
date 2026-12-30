"""One strategy script on many markets as one account, beside holding the same markets equally.

A sweep gives each market an account of its own, and those results cannot be added up: one trader
has one account. Here the script's trades on every market share one account, which Nautilus keeps
in the lab (`alpha_terminal.lab`). Entries fill at the open of the bar the script names, every
size comes from what the account is worth at that open, and an entry never takes the account above
1x. This side runs the script, chooses the shares, works out the readings with the engine's own
statistics and writes the one ledger row.
"""

from __future__ import annotations

import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from lse_terminal.backtest.contract import Trade, run_pin_hash

from alpha_terminal.engine import run_store
from alpha_terminal.engine.costs import cost_pct
from alpha_terminal.engine.data_flags import Span, panel_faults
from alpha_terminal.engine.repeats import settings_key
from alpha_terminal.engine.state import call
from alpha_terminal.engine.stats import measured_bars_per_year
from alpha_terminal.lab import LabError, run_lab
from alpha_terminal.portfolio_test.readings import (
    Curve,
    as_curve,
    hold_equally,
    read_curve,
    sharpe_range,
)
from alpha_terminal.portfolio_test.report import facts, render
from alpha_terminal.portfolio_test.trades import Found, add_shares, find_trades
from alpha_terminal.research.bars_store import ResearchPanel, load_panel
from alpha_terminal.research.reading import ResearchError, look_key, record
from alpha_terminal.text import Reading

SIZES = ("equal", "risk")
SECONDS = 540.0  # the assistant's run_python stops at 600


@dataclass(frozen=True)
class PortfolioReading(Reading):
    """The text and the figures, with the trades and the daily worth of both accounts."""

    trades: list[Trade]
    equity_curve: Curve
    hold_curve: Curve

    __str__ = Reading.__str__


def _amount(value: object, name: str) -> float:
    try:
        number = math.nan if isinstance(value, bool) else float(value)
    except (TypeError, ValueError, OverflowError):
        number = math.nan
    if not (math.isfinite(number) and number > 0):
        raise ResearchError(f"{name} must be a number above 0, not {str(value)[:40]!r}.")
    return number


def _in_lab(
    panel: ResearchPanel, trades: list[dict], capital: float, rate: float, seconds: float
) -> dict:
    """Nautilus's answer, with the account's worth and exposure on every day."""
    days = len(panel.close)
    if trades:
        payload = {
            "ts": panel.close.index.as_unit("s").asi8,
            "open": panel.open.to_numpy(dtype=np.float64),
            "close": panel.close.to_numpy(dtype=np.float64),
            "capital": capital,
            "rate": rate,
            "trades": trades,
        }
        answer = run_lab("portfolio_test", payload, seconds)
    else:  # nothing to simulate: the account is cash
        nothing = {"fills": [], "cut": [], "full": [], "empty": [], "highest_exposure": 0.0}
        answer = {"equity": np.full(days, capital), "exposure": np.zeros(days), **nothing}
    # The lab marks a day only when a held market has a bar or a fill on it. A stock held over a
    # weekend beside a coin is still held, so the last mark stands until the next one; the mark of
    # the day the last trade ends is 0. An account worth nothing has no share in the market: 0.
    marked = ~np.isnan(answer["equity"])
    worth = pd.Series(answer["equity"]).ffill().fillna(capital).to_numpy(copy=True)
    share = pd.Series(np.nan_to_num(answer["exposure"])).where(marked).ffill().fillna(0.0)
    return {**answer, "equity": worth, "exposure": share.to_numpy(copy=True)}


def _as_trades(answer: dict, trades: list[dict]) -> list[Trade]:
    out = []
    for fill in answer["fills"]:
        planned = trades[fill["trade"]]
        cost = fill["entry_price"] * fill["size"]
        out.append(
            Trade(
                entry_ts=fill["entry_ts"] // 86400 * 86400,
                exit_ts=fill["exit_ts"] // 86400 * 86400,
                direction="long" if planned["long"] else "short",
                entry_price=fill["entry_price"],
                exit_price=fill["exit_price"],
                qty=fill["size"],
                pnl=fill["pnl"],
                pnl_pct=fill["pnl"] / cost * 100,
                bars_held=planned["bars_held"],
            )
        )
    return out


def _by_market(answer: dict, trades: list[dict], names: Sequence[str]) -> dict[str, float]:
    money: dict[str, float] = {}
    for fill in answer["fills"]:
        name = names[trades[fill["trade"]]["market"]]
        money[name] = money.get(name, 0.0) + fill["pnl"]
    return dict(sorted(money.items(), key=lambda item: -item[1]))


def _spans(
    answer: dict, planned: list[dict], trades: list[Trade], names: Sequence[str]
) -> dict[str, list[Span]]:
    """The first and the last day of each trade the account took, by market."""
    spans: dict[str, list[Span]] = {}
    for fill, trade in zip(answer["fills"], trades, strict=True):
        name = names[planned[fill["trade"]]["market"]]
        spans.setdefault(name, []).append((trade.entry_ts, trade.exit_ts))
    return spans


def _record(panel: ResearchPanel, script: str, data: dict, result: dict | None, **more) -> str:
    """One row a call, also when nothing could be tested; that row counts as no try."""
    pct = data["commission_pct"]
    options = {k: data[k] for k in ("symbols", "size", "capital", "commission_pct")}
    options["params"] = {str(k): str(v) for k, v in data["params"].items()}
    script_hash = run_pin_hash(script)
    days = np.repeat(panel.close.index.as_unit("s").asi8, panel.close.shape[1])
    bars = pd.DataFrame({"ts": days, "close": panel.close.to_numpy().ravel()})
    try:
        kept = {"script_sha256": run_store.store_script(script)}
        if result is not None:
            kept["result_sha256"] = run_store.store_result(result)
    except OSError as error:
        return f"Not recorded; not in the try count. The script could not be stored: {error}"
    return record(
        "portfolio_test",
        "PANEL:list",  # the ledger's name for a list of your own: it is no single market
        {k: data[k] for k in ("bars_from", "bars_to", "bar_count")},
        options,
        look_key(bars, {**options, "script": script_hash}),
        script_hash=script_hash,
        costs={
            "on": pct > 0,
            "pct": pct,
            "from": data["commission_from"],
            "total": data.get("commission_paid"),
        },
        settings_key=settings_key(
            "portfolio_test",
            **{**options, "symbols": sorted(options["symbols"])},  # one account in any order
            script=script_hash,
        ),
        trades=[] if result is None else result["trades"],
        **kept,
        **more,
    )


def _record_error(panel: ResearchPanel, script: str, data: dict, error: str) -> None:
    off = [] if data["commission_pct"] > 0 else ["costs-off"]
    _record(panel, script, data, None, labels=[*off, "error"], error=error)


def _record_result(panel: ResearchPanel, script: str, reading: dict, found: Found) -> str:
    """The row of a test that has figures; `reading` holds the data, the trades and the curve."""
    data, trades, curve, state = (reading[k] for k in ("data", "trades", "curve", "state"))
    stamps, worth = zip(*curve, strict=True)
    per_year = measured_bars_per_year(np.array(stamps, dtype=float))
    shown = ("return_pct", "alphaEarlierSharpe", "alphaRecentSharpe")
    labels = {
        "costs-off": not data["commission_pct"] > 0,
        "fills-outside-bar": bool(found.fills_outside),
        "lookahead-suspected": found.suspected,
    }
    return _record(
        panel,
        script,
        data,
        run_store.result_payload(stamps, worth, trades, data["capital"], per_year),
        variants=1,
        variant_sharpes=[] if state.per_bar_sharpe is None else [state.per_bar_sharpe],
        labels=[label for label, on in labels.items() if on],
        readings={
            "sharpeRatio": data["sharpe"],
            "totalTrades": data["taken"],
            "maxDrawdownPct": data["worst_fall_pct"],
            "netProfit": worth[-1] - data["capital"],
            "alphaLookaheadChecked": found.checked,
            "alphaLookaheadFlags": len(found.flagged),  # markets, and not cut points
            **found.best_price.readings,
            **{k: data[k] for k in shown},
        },
    )


def _asked(
    panel: ResearchPanel, size: str, capital: float, cost: tuple[float, str], params: Mapping
) -> dict:
    """What was tested: known before the first trade, so an error row can hold it too."""
    days = panel.close.index.as_unit("s").asi8
    return {
        "symbols": [m.symbol for m in panel.markets],
        "missing": [*panel.missing, *panel.short],
        "classes": sorted({m.asset_class for m in panel.markets}),
        "size": size,
        "capital": capital,
        "params": dict(params),
        "commission_pct": cost[0],
        "commission_from": cost[1],
        "bars_from": int(days[0]),
        "bars_to": int(days[-1]),
        "bar_count": len(days),
    }


def _account(answer: dict, found: Found, names: Sequence[str]) -> dict:
    """How the account was used."""
    return {
        "commission_paid": sum(f["commission"] for f in answer["fills"]),
        "found": len(found.trades),
        "taken": len(answer["fills"]),
        **{k: len(answer[k]) for k in ("cut", "full", "empty")},
        "inside": sum(t["entry_inside"] + t["exit_inside"] for t in found.trades),
        "mean_exposure": float(answer["exposure"].mean()),
        "highest_exposure": float(answer["exposure"].max()),
        "highest_at_entry": answer["highest_exposure"],
        "by_market": _by_market(answer, found.trades, names),
    }


def portfolio_test(
    script: str,
    symbols: Sequence[str],
    *,
    size: str = "equal",
    commission_pct: float | None = None,
    capital: float = 100_000.0,
    params: Mapping | None = None,
    seconds: float = SECONDS,
) -> PortfolioReading:
    """Trade `script` on every market of `symbols` with one account.

    `size="equal"` gives each trade 1/N of the account's worth at its entry, N the number of
    markets. `size="risk"` gives a calm market more and a wild one less, by the last 60 returns.
    The whole call takes at most about `seconds`; what did not fit is named.
    """
    start = time.monotonic()
    if size not in SIZES:
        raise ResearchError(f"size must be equal or risk, not {str(size)[:40]!r}.")
    if not isinstance(params or {}, Mapping):
        raise ResearchError("params must be a dictionary of names and values.")
    capital, seconds = _amount(capital, "capital"), _amount(seconds, "seconds")
    # One name given as text is one market, not a list of letters.
    panel = load_panel(None, [symbols] if isinstance(symbols, str) else symbols, min_days=2)
    if not panel.markets:
        raise ResearchError(
            "None of these markets is in the bars library. Run alpha-terminal scan to fill it."
        )
    with call("portfolio_test") as asked:
        cost = cost_pct({"commission_pct": commission_pct})
    rate = cost[0] / 100
    found, panel = find_trades(script, panel, params or {}, seconds)
    data = _asked(panel, size, capital, cost, params or {})
    if len(found.errors) == len(panel.markets):
        error = f"The script stopped on every market: {next(iter(found.errors.values()))}."
        _record_error(panel, script, data, error)
        raise ResearchError(error)
    data["risk_unknown"] = add_shares(found.trades, panel.close, size)
    left = max(1.0, seconds - (time.monotonic() - start))
    try:
        answer = _in_lab(panel, found.trades, capital, rate, left)
    except LabError as error:
        _record_error(panel, script, data, str(error))
        raise
    trades, curve = _as_trades(answer, found.trades), as_curve(panel.close.index, answer["equity"])
    hold = as_curve(panel.close.index, hold_equally(panel, capital, rate))
    data["hold"] = read_curve(hold, [], capital, len(hold))[0]
    figures, notes, state = read_curve(curve, trades, capital, int((answer["exposure"] > 0).sum()))
    data |= figures | _account(answer, found, data["symbols"])
    spans = _spans(answer, found.trades, trades, data["symbols"])
    data["faults"] = panel_faults(panel.close, spans)
    data["sharpe_range"] = sharpe_range(state, curve)
    data["notes"] = [*asked.notes, *notes, *facts(found, data)]
    made = {"data": data, "trades": trades, "curve": curve, "state": state}
    data["recorded"] = _record_result(panel, script, made, found)
    return PortfolioReading(render(data), data, trades, curve, hold)
