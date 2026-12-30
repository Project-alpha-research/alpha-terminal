"""The strongest names of a ranking, held in one paper account beside plain and random accounts.

Why it is built this way: `panel_test` says what a third of the markets did next, and nobody can
hold that. This call holds a few names with costs (`rank_book` books every order) and puts other
accounts beside them: the same rule without its hold band, the same rule without its sector limit,
all ranked names in equal parts, and 200 accounts by chance. Without those, a rising market or a
lucky pick reads like skill. An account by chance is the rule itself with the names swapped at
random, one swap for all sleeves and days: it trades about as often, and its sleeves share names
as often. Sleeves that draw apart hold more names together, so their range is too narrow. The
run of the factor, its look-ahead check and the hashes are those of `panel_test`, so both calls
treat a factor alike. The rule, its version without a band and its version without the limit are a
try each, because a person can keep the best one.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable, Sequence
from numbers import Real

import numpy as np
import pandas as pd

from alpha_terminal.engine import costs, state, trials
from alpha_terminal.engine.marks import ranking_answers
from alpha_terminal.engine.run_store import result_payload, store_result
from alpha_terminal.engine.split import split_reading
from alpha_terminal.engine.stats import curve_figures
from alpha_terminal.markets.universe import DAILY, SMALL
from alpha_terminal.research import bars_store, panel_stats
from alpha_terminal.research.market_lists import first_list_day
from alpha_terminal.research.panel_rows import error_row, ledger_rows, record_result
from alpha_terminal.research.panel_test import (
    PanelTestError,
    check_lookahead,
    first_run,
    panel_facts,
    part_of,
    script_hash,
    values_key,
)
from alpha_terminal.research.rank_asked import Markets, Settings, markets_of, settings_of
from alpha_terminal.research.rank_book import (
    Book,
    Choose,
    rank_order,
    run_book,
    schedule,
    seats,
    swap_names,
)
from alpha_terminal.research.rank_report import text_of
from alpha_terminal.research.sectors import sectors
from alpha_terminal.text import Reading, day

KIND = "rank_account"
CHANCE = 200
NOT_KNOWN = "not known"


class _Accounts:
    """Books every account on the same days, prices and costs, from the first ranked day on."""

    def __init__(
        self,
        panel: object,
        values: pd.DataFrame,
        settings: Settings,
        least: int,
        money: tuple[float, float],
        words: dict[str, str],
    ) -> None:
        self.settings = settings
        # The sector word of a market by its column, as `seats` wants it.
        self.sector = {
            at: words[name] for at, name in enumerate(panel.close.columns) if name in words
        }
        self.limited = settings.max_per_sector is not None and bool(self.sector)
        self.capital, self.rate = money
        first = self._first_day(panel, values, least)
        self.panel = part_of(panel, slice(first, None))
        self.close = self.panel.close.to_numpy(dtype=float)
        opened = self.panel.open.to_numpy(dtype=float)
        self.opened = np.where(opened > 0, opened, np.nan)  # nothing can be bought at 0
        self.ts = self.panel.close.index.to_numpy().astype("datetime64[s]").astype("int64")
        self.dates = schedule(0, len(self.ts), settings.every, settings.sleeves)
        numbers, usable = values.loc[first:].to_numpy(), np.isfinite(self.close)
        self.orders = {
            at: rank_order(numbers[at], usable[at])
            for at in sorted({d for s in self.dates for d in s})
        }

    def _first_day(self, panel: object, values: pd.DataFrame, least: int) -> pd.Timestamp:
        ranked = (np.isfinite(values) & np.isfinite(panel.close)).to_numpy().sum(axis=1)
        for at, count in enumerate(ranked[:-1]):  # the last day has no next open
            if count >= least and count > self.settings.seats(int(count)):
                return values.index[at]
        raise PanelTestError(
            "No day before the last one has enough markets with a factor value and a close: "
            f"a ranking needs at least {least} names, and more names than seats."
        )

    def ranked(self, at: int) -> np.ndarray:
        return self.orders[at]

    def seats_on(self, at: int) -> int:
        return self.settings.seats(len(self.orders[at]))

    def counts(self) -> set[int]:
        """The numbers of names ranked on the ranking days."""
        return {len(order) for order in self.orders.values()}

    def same_without_band(self) -> bool:
        return all(self.settings.band(n) == self.settings.seats(n) for n in self.counts())

    def book(
        self,
        choose: Sequence[Choose],
        count: Callable[[int], int] | None = None,
        orders: dict[int, np.ndarray] | None = None,
    ) -> Book:
        return run_book(
            self.opened,
            self.close,
            choose,
            (orders or self.orders).__getitem__,
            self.dates,
            count=count or self.seats_on,
            capital=self.capital,
            rate=self.rate,
            no_trade=self.settings.no_trade / 100,
        )

    def rule(
        self,
        band: Callable[[int], int],
        *,
        limited: bool = True,
        orders: dict[int, np.ndarray] | None = None,
    ) -> tuple[Book, dict]:
        """The rule's account, and how often the sector limit changed a choice.

        `orders` are other orders of the names than the factor's own, one for each ranking day.
        """
        met = {"passed_over": 0, "stayed": 0, "empty_seats": 0, "rankings": 0}

        def choose(ranked: np.ndarray, held: list[int]) -> list[int]:
            size = (self.settings.seats(len(ranked)), band(len(ranked)))
            free = seats(ranked, held, *size)
            if not (limited and self.limited):
                return free
            chosen = seats(ranked, held, *size, self.sector, self.settings.max_per_sector)
            passed = [n for n in free if n not in chosen]
            place = {int(n): i for i, n in enumerate(ranked)}
            met["rankings"] += 1
            met["passed_over"] += len(passed)
            met["empty_seats"] += len(chosen) < len(free)
            met["stayed"] += sum(
                any(self.sector[p] == self.sector.get(n) and place[p] < place[n] for p in passed)
                for n in chosen
                if n in held
            )
            return chosen

        return self.book([choose] * len(self.dates), orders=orders), met

    def everything(self) -> Book:
        return self.book(
            [lambda ranked, held: ranked.tolist()] * len(self.dates),
            count=lambda at: len(self.ranked(at)),
        )

    def by_chance(self, rng: np.random.Generator) -> Book:
        """The rule with its names swapped: one swap for all sleeves and days, no sector limit."""
        partners = rng.permutation(self.close.shape[1])
        orders = {at: swap_names(order, partners) for at, order in self.orders.items()}
        return self.rule(self.settings.band, limited=False, orders=orders)[0]

    def curve(self, book: Book) -> list[list[float]]:
        return np.c_[self.ts, book.equity].tolist()

    def figures(self, book: Book) -> dict:
        year, sharpe, fall = curve_figures(self.curve(book), self.capital, float(book.equity[-1]))
        years = float(self.ts[-1] - self.ts[0]) / (365.25 * 86400)
        return {
            "year_pct": year,
            "sharpe": sharpe,
            "fall_pct": fall,
            "bought_a_year": book.bought / years,
            "cost_pct_a_year": book.fees / years / float(book.equity.mean()) * 100,
        }


def _chance(accounts: _Accounts, rule: Book, look_key: str) -> tuple[dict, int]:
    """The middle and the range of the accounts by chance, and how many the rule made more than."""
    seed = int.from_bytes(hashlib.sha256(f"rank-account:{look_key}".encode()).digest()[:8], "big")
    found, below = [], 0
    for i in range(CHANCE):
        book = accounts.by_chance(np.random.default_rng([seed, i]))
        found.append(accounts.figures(book))
        below += bool(rule.equity[-1] > book.equity[-1])
    middle = {key: float(np.median([f[key] for f in found])) for key in found[0]}
    low, high = np.percentile([f["year_pct"] for f in found], [5, 95])
    return {**middle, "low_pct": float(low), "high_pct": float(high)}, below


def _holding(accounts: _Accounts, book: Book) -> tuple[list[str], str]:
    """The names held at the end, the best first, and the day of the last ranking."""
    last = max(accounts.orders)
    place = {int(name): i for i, name in enumerate(accounts.ranked(last))}
    held = sorted(np.flatnonzero(book.shares > 0).tolist(), key=lambda n: place.get(n, len(place)))
    return [str(accounts.panel.close.columns[n]) for n in held], day(accounts.ts[last])


def _by_sector(accounts: _Accounts, book: Book) -> dict[str, float]:
    """The part of the account in each sector at the last close, largest first, unknown last."""
    if not accounts.sector:
        return {}
    last, parts = pd.DataFrame(accounts.close).ffill().iloc[-1].to_numpy(), {}
    for at in np.flatnonzero(book.shares > 0).tolist():
        word = accounts.sector.get(at, NOT_KNOWN)
        parts[word] = parts.get(word, 0.0) + float(book.shares[at] * last[at] / book.equity[-1])
    return dict(sorted(parts.items(), key=lambda item: (item[0] == NOT_KNOWN, -item[1], item[0])))


def _measured(accounts: _Accounts, look_key: str) -> tuple[Book, dict]:
    settings = accounts.settings
    rule, met = accounts.rule(settings.band)
    rows = {"rule": accounts.figures(rule)}
    if not accounts.same_without_band():
        rows["no_band"] = accounts.figures(accounts.rule(settings.seats)[0])
    if accounts.limited:
        rows["no_limit"] = accounts.figures(accounts.rule(settings.band, limited=False)[0])
    rows["all"] = accounts.figures(accounts.everything())
    rows["chance"], more_than = _chance(accounts, rule, look_key)
    held, last_ranked = _holding(accounts, rule)
    return rule, {
        "rows": rows,
        "accounts_by_chance": CHANCE,
        "more_than": more_than,
        "split": split_reading(accounts.curve(rule), [])[0],
        "holds": held,
        "last_ranked": last_ranked,
        "seats": accounts.seats_on(max(accounts.orders)),
        "band": settings.band(len(accounts.ranked(max(accounts.orders)))),
        "first": day(accounts.ts[0]),
        "last": day(accounts.ts[-1]),
        "days": len(accounts.ts),
        "no_price": rule.no_price,
        "gone": rule.gone,
        "cash_pct": float(np.mean(rule.cash / rule.equity)) * 100,
        "invested": float(rule.value[-1] / rule.equity[-1]),
        "limited": accounts.limited,
        **met,
        "sectors_now": _by_sector(accounts, rule),
        "unsectored": len(accounts.panel.close.columns) - len(accounts.sector),
    }


def _record(row: dict, accounts: _Accounts, rule: Book, data: dict, notes: list[str]) -> None:
    """Count the tries, keep the daily account, write the row; a failed write is a note."""
    facts = panel_facts(accounts.panel)
    earlier = trials.earlier_looks(ledger_rows(), row["market"], row["look_key"])[0]
    data["variants"] = sum(key in data["rows"] for key in ("rule", "no_band", "no_limit"))
    data["tries"] = data["variants"] + earlier
    flags = data["lookahead"]["flags"]
    result = result_payload(accounts.ts, rule.equity, [], accounts.capital, facts["bars_per_year"])
    try:
        stored = store_result(result)
    except OSError as error:
        stored = None
        notes.append(f"The daily account could not be stored ({error}).")
    labels = [] if row["costs"]["on"] else ["costs-off"]
    data["run_id"], data["repeat"] = record_result(
        {
            **row,
            "bars_from": facts["bars_from"],
            "bar_count": facts["days"],
            "bars_per_year": facts["bars_per_year"],
            "costs": {**row["costs"], "total": rule.fees},
            "result_sha256": stored,
            "variants": data["variants"],
            "readings": {
                "sharpeRatio": data["rows"]["rule"]["sharpe"],
                "alphaTrialCount": data["tries"],
                "alphaLookaheadFlags": flags,
            },
            "labels": [*labels, trials.SUSPECT] if flags else labels,
        },
        notes,
    )


def _held(
    factor: Callable | pd.DataFrame,
    name: str,
    source: str | None,
    markets: Markets,
    settings: Settings,
    money: tuple[float, float, str],
    notes: list[str],
) -> Reading:
    capital, pct, pct_from = money
    facts = panel_facts(markets.panel)
    script = script_hash(factor, name, source)
    shown = settings.shown()
    asked = {"params": shown, "commission_pct": pct, "capital": capital}
    call = {
        **facts,
        "market": markets.market,
        "script_hash": script,
        "look_key": trials.look_key(script, [facts["data"]], asked),
    }
    options = {
        **shown,
        "commission_pct": pct,
        "capital": capital,
        "symbols": markets.own,
        "name": name,
    }
    paid = {"on": pct > 0, "pct": pct, "from": pct_from, "total": None}
    row = error_row(KIND, call, options, paid)
    values, seconds = first_run(factor, markets.panel, row)
    row["look_key"] = values_key(row["look_key"], values)
    row["answers"] = ranking_answers(values)
    least = 2 if markets.own else panel_stats.MIN_MARKETS
    words, words_day = sectors(markets.panel.close.columns)
    accounts = _Accounts(markets.panel, values, settings, least, (capital, pct / 100), words)
    rule, data = _measured(accounts, row["look_key"])
    data["sector_day"] = words_day
    data["lookahead"], said = check_lookahead(factor, markets.panel, values, seconds)
    notes += said
    if any(map(settings.narrow, accounts.counts())):  # a number beside a part of the names
        notes.append(
            f"On some days hold ({settings.hold}) was below buy ({settings.buy}); "
            "on those days it is read as buy."
        )
    _record(row, accounts, rule, data, notes)
    data["settings"] = options
    data["market"], data["classes"] = markets.market, markets.classes
    data["markets"] = len(markets.panel.close.columns)
    data["missing"], data["short"] = markets.missing, markets.short
    data["faults"] = markets.faults
    data["first_list_day"] = first_list_day(SMALL if SMALL in markets.classes else DAILY)
    data["commission_from"] = pct_from
    return Reading(text_of(data, notes), data)


def rank_account(
    factor: Callable | pd.DataFrame,
    *,
    name: str,
    buy: int | str = "10%",
    hold: int | str = "30%",
    every: int = 20,
    sleeves: int = 1,
    no_trade: float = 0,
    max_per_sector: int | None = None,
    asset_class: str = "stock",
    symbols: Sequence[str] | None = None,
    commission_pct: float | None = None,
    capital: float = 100_000,
    source: str | None = None,
    panel: object = None,
) -> Reading:
    """Hold the names with the highest `factor` in one paper account, with costs.

    For the request "Hold the 20 strongest stocks; sell only when they leave the top 60.":
    `print(rank_account(lambda p: p.close.pct_change(120, fill_method=None), name="120 days up",
    buy=20, hold=60))`. `every` is the number of bars between two rankings, `sleeves` splits the
    money over ranking days, and `no_trade` is how far, in percent of a seat, a kept name may be
    from its size. `max_per_sector` is the most new names of one sector that a sleeve takes, by
    today's sector words. `symbols` is a list of your own in place of `asset_class`.
    """
    try:
        if not isinstance(name, str) or not name.strip():
            raise PanelTestError('Give the test a name: rank_account(factor, name="...").')
        if not isinstance(capital, Real) or not (math.isfinite(capital) and capital > 0):
            raise PanelTestError("Give capital as an amount of money above 0.")
        settings, notes = settings_of(buy, hold, every, sleeves, no_trade, max_per_sector)
        markets = markets_of(asset_class, symbols, panel, settings)
        with state.call(KIND) as made:
            pct, pct_from = costs.cost_pct({"commission_pct": commission_pct})
            made.notes += [*notes, *filter(None, [markets.files])]
            money = (float(capital), pct, pct_from)
            return _held(factor, name, source, markets, settings, money, made.notes)
    except (PanelTestError, bars_store.BarsStoreError) as error:
        return Reading(str(error), {})
