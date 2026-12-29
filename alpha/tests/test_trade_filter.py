"""Would a model have kept the better trades? The table it gets, the figures, the words, the ledger.

The lab is a stand-in here: it keeps the trades a test tells it to, so every figure is known. The
runs are real ones through our engine, on made-up bars.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from datetime import timedelta

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.engine.ledger import ledger_path, read_rows
from alpha_terminal.engine.runner import AlphaEngine
from alpha_terminal.engine.runs_table import runs_frame
from alpha_terminal.home.bars import CleanBars, Pacer
from alpha_terminal.home.universe import Market
from alpha_terminal.lab import LabError
from alpha_terminal.reports.words import FORBIDDEN_WORDS
from alpha_terminal.research.bars_store import refresh, stored_bars
from alpha_terminal.setup_lab import trade_setup
from alpha_terminal.terminal_api import TerminalApi
from alpha_terminal.trade_filter import study
from alpha_terminal.trade_filter.report import weigh_line
from alpha_terminal.trade_filter.study import trade_filter
from alpha_terminal.trade_filter.table import FEATURES, features, uniqueness

DAY = 86400
START = 1420070400  # 2015-01-01
ENTRIES = tuple(range(260, 260 + 13 * 90, 13))
EARLY = tuple(range(10, 210, 20))
SETUP_VOLUME = 7.0

pytestmark = pytest.mark.usefixtures("state")


def walk(seed: int = 1, count: int = 1500) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, count)))
    opened = np.r_[100.0, close[:-1]]
    return pd.DataFrame(
        {
            "ts": START + np.arange(count) * DAY,
            "open": opened,
            "high": np.maximum(opened, close) * 1.004,
            "low": np.minimum(opened, close) * 0.996,
            "close": close,
            "volume": rng.lognormal(10, 0.3, count),
        }
    )


def run_of(
    entries: tuple[int, ...],
    *,
    bars: pd.DataFrame | None = None,
    gains: tuple[float, ...] = (4.0, -2.0),
    **options: object,
) -> int:
    """A recorded run with one trade of 5 bars for each entry; the gains take turns, in percent."""
    script = (
        f"gains = {gains}\n"
        f"trades = [{{'entry_i': i, 'exit_i': i + 5, 'entry': 100.0, "
        f"'exit': 100.0 + gains[k % len(gains)]}} for k, i in enumerate({entries})]"
    )
    frame = walk() if bars is None else bars
    AlphaEngine().run(script, frame, "TEST", "1d", {"commission_pct": 0, **options})
    return len(read_rows())


class Lab:
    """A stand-in for the lab. `keep(pct_gained)` says which of the read trades are kept."""

    def __init__(self) -> None:
        self.asked: list[tuple] = []
        self.keep: Callable[[np.ndarray], np.ndarray] = lambda gained: gained
        self.last: int | None = None  # read only so many of the newest trades
        self.use = np.arange(13, 0, -1) / 100

    def __call__(self, program: str, payload: dict, timeout: float) -> dict:
        self.asked.append((program, payload, timeout))
        gained = payload["gained"].astype(float)
        read = np.concatenate([part for _, part in payload["folds"]])
        read = read if self.last is None else read[-self.last :]
        kept = np.full(len(gained), np.nan)
        kept[read] = self.keep(gained[read])
        dealt = np.full((payload["deals"], len(gained)), np.nan)
        for k, one in enumerate(dealt):
            one[read] = (np.arange(len(read)) + k) % 3 > 0
        return {"chance": kept, "kept": kept, "kept_dealt": dealt, "use": self.use}

    @property
    def payload(self) -> dict:
        return self.asked[-1][1]


@pytest.fixture
def lab(monkeypatch: pytest.MonkeyPatch) -> Lab:
    stand_in = Lab()
    monkeypatch.setattr(study, "run_lab", stand_in)
    return stand_in


# The table


def test_what_the_lab_is_asked(lab: Lab) -> None:
    text = str(trade_filter(run_of((*EARLY, *ENTRIES))))
    program, payload, seconds = lab.asked[0]
    assert (program, seconds) == ("trade_filter", 540)
    assert [payload[k] for k in ("deals", "seed", "threads")] == [20, 7, 4]
    rows = features(walk())
    assert payload["x"].shape == (90, len(FEATURES))
    for k, entry in enumerate(ENTRIES):
        np.testing.assert_array_equal(payload["x"][k], rows.iloc[entry - 1])
    # 2015-01-01 is day 16436 since 1970. No two trades share a day, so each weighs 1.
    assert payload["weight"].tolist() == [1.0] * 90
    assert payload["gained"].tolist() == [1, 0] * 45
    assert [(len(a), len(b)) for a, b in payload["folds"]][0] == (36, 11)
    assert all(isinstance(part, list) for fold in payload["folds"] for part in fold)
    assert "10 more trades were left out" in text


def test_first_and_last_are_the_days_of_entry_and_exit(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = []

    def weigh(first: np.ndarray, last: np.ndarray) -> np.ndarray:
        seen.append((first.tolist(), last.tolist()))
        return uniqueness(first, last)

    monkeypatch.setattr(study, "uniqueness", weigh)
    trade_filter(run_of(ENTRIES))
    assert seen == [([16436 + i for i in ENTRIES], [16441 + i for i in ENTRIES])]


def test_the_entry_bar_and_later_ones_change_no_row_of_that_trade(lab: Lab) -> None:
    trade_filter(run_of(ENTRIES))
    before = lab.payload["x"]
    entry = ENTRIES[50]
    changed = walk()
    prices = ["open", "high", "low", "close", "volume"]
    changed.loc[entry:, prices] = 3 * walk(2).loc[entry:, prices]
    trade_filter(run_of(ENTRIES, bars=changed))
    after = lab.payload["x"]
    np.testing.assert_array_equal(after[:51], before[:51])
    assert not np.array_equal(after[51], before[51])


def test_a_trade_on_the_first_bar_is_left_out_and_reads_no_other_bar(lab: Lab) -> None:
    assert "1 more trade was left out" in str(trade_filter(run_of((0, *ENTRIES))))
    assert len(lab.payload["x"]) == 90


def test_a_trade_that_held_no_money_is_not_learned_from(lab: Lab) -> None:
    beside = tuple(sorted((*ENTRIES, ENTRIES[3] + 1)))
    said = "1 more trade started while all the money was in use"
    assert said in str(trade_filter(run_of(beside))) and len(lab.payload["x"]) == 90


# The figures


def test_the_kept_trades_beside_all_by_hand(lab: Lab) -> None:
    lab.last = 10
    result = trade_filter(run_of(ENTRIES))
    every, kept = result.data["all"], result.data["kept"]
    assert (every["n"], every["share_gain"], kept["n"], kept["share_gain"]) == (10, 0.5, 5, 1.0)
    assert (every["mean"], every["sum"]) == (pytest.approx(1.0), pytest.approx(10.0))
    assert (kept["mean"], kept["sum"]) == (pytest.approx(4.0), pytest.approx(20.0))
    assert result.data["diff"] == pytest.approx(3.0)
    text = str(result)
    assert "All read: 10 trades, mean +1.00%, gains 50%, sum +10.0% (not after costs)." in text
    assert "Kept: 5 trades, mean +4.00%, gains 100%, sum +20.0% (not after costs)." in text
    assert "Kept less all: +3.00 points a trade (95% range " in text
    assert "earlier: kept +4.00% (n=3), all +1.60% (n=5)" in text
    assert "recent: kept +4.00% (n=2), all +0.40% (n=5)" in text
    assert "few trades: the range is wide" in text


def test_the_lowest_and_highest_of_the_filters_that_learned_from_chance(lab: Lab) -> None:
    lab.last = 10
    result = trade_filter(run_of(ENTRIES))
    # Gains stand on the even places. Without places 0 3 6 9 the mean is 1, without 1 4 7 it is
    # (4 * 4 - 3 * 2) / 7 and without 2 5 8 it is (3 * 4 - 4 * 2) / 7.
    assert len(result.data["dealt"]) == 20
    assert min(result.data["dealt"]) == pytest.approx(4 / 7 - 1)
    assert max(result.data["dealt"]) == pytest.approx(10 / 7 - 1)
    assert (
        "20 filters that learned from outcomes dealt out at random: -0.43 to +0.43" in result.text
    )


def test_the_range_draws_blocks_as_long_as_the_usual_trade(lab: Lab) -> None:
    # 5 days need 5 * 7 / 5 + 1 = 8 calendar days, so two whole weeks.
    data = trade_filter(run_of(ENTRIES)).data
    assert data["block_days"] == 14
    assert data["range"][0] < data["diff"] < data["range"][1]


def test_every_trade_kept(lab: Lab) -> None:
    lab.keep = np.ones_like
    result = trade_filter(run_of(ENTRIES))
    assert result.data["diff"] == 0
    assert "Every trade was kept, so the difference is 0." in str(result)


def test_no_trade_kept(lab: Lab) -> None:
    lab.keep = np.zeros_like
    result = trade_filter(run_of(ENTRIES))
    assert (result.data["diff"], result.data["kept"]["mean"]) == (None, None)
    assert "kept no trade" in result.text
    assert "Kept less all" not in result.text and "Kept:" not in result.text


# The words


def test_the_sentences(lab: Lab) -> None:
    text = str(trade_filter(run_of(ENTRIES)))
    for said in (
        "Run 1: TEST 1d, 2015-01-01 to ",
        "About half are kept: above the middle chance of the trades it learned from. "
        "No level was tuned.",
        "Fewer trades also mean less money at work: compare the sum too.",
        "these 90 trades weigh as much as 90 separate ones.",
        "return 1 +0.130, return 5 +0.120, return 20 +0.110, random number +0.010.",
        "A column below the random number says nothing.",
        "a filter seldom adds much",
        "To trade it, the model would have to run each day. That is not built.",
        "survivors only",
    ):
        assert said in text
    assert len(text) < 3000
    assert not set(re.findall(r"[a-z]+", text.lower())) & set(FORBIDDEN_WORDS)


def test_a_use_that_was_not_measured_is_said(lab: Lab) -> None:
    lab.use = np.full(13, np.nan)
    assert "What it used: not measured" in str(trade_filter(run_of(ENTRIES)))


def test_the_same_trade_in_fifty_markets_is_one_event() -> None:
    said = weigh_line(50, float(uniqueness([5] * 50, [9] * 50).sum()))
    assert said.endswith("these 50 trades weigh as much as 1 separate one.")


# Small numbers, and no answer


@pytest.mark.parametrize(("count", "first"), [(12, 4), (40, 16)])
def test_too_few_trades_are_one_sentence_with_the_counts(lab: Lab, count: int, first: int) -> None:
    text = str(trade_filter(run_of(ENTRIES[:count])))
    assert text.startswith(f"Too few trades for a filter: of {count} the first 40% ")
    assert f"({first})" in text and "at least 20 are needed" in text and "\n" not in text
    assert lab.asked == [] and len(read_rows()) == 1


def test_a_run_without_trades_is_one_sentence(lab: Lab) -> None:
    assert str(trade_filter(run_of(()))).startswith("Too few trades for a filter: of 0 ")


@pytest.mark.parametrize(
    "said",
    [
        "All the earlier trades ended the same way: nothing to learn.",
        "The lab is not installed on this computer, so trade_filter cannot run.",
    ],
)
def test_what_the_lab_says_instead_is_shown(monkeypatch: pytest.MonkeyPatch, said: str) -> None:
    def refuse(*_args: object) -> dict:
        raise LabError(said)

    monkeypatch.setattr(study, "run_lab", refuse)
    assert str(trade_filter(run_of(ENTRIES, gains=(4.0,)))) == said
    assert len(read_rows()) == 1


def test_a_run_or_a_rule_and_not_both(lab: Lab) -> None:
    for asked in ({}, {"run": 1, "rule": rule}):
        assert str(trade_filter(**asked)) == study.ASK
    assert "No run is recorded yet" in str(trade_filter(3))


# A rule on the library


def rule(df: pd.DataFrame) -> pd.Series:
    return df.volume == SETUP_VOLUME


def library(count: int = 3, seed: int = 10) -> None:
    frames = {}
    for n in range(count):
        frame = walk(seed + n)
        frame.loc[20 + n :: 25, "volume"] = SETUP_VOLUME
        frame.index = pd.to_datetime(frame.pop("ts"), unit="s").rename(None)
        frames[Market(f"S{n}", "stock")] = frame
    known = {market: CleanBars(frame, 0, {}) for market, frame in frames.items()}
    today = max(frame.index[-1] for frame in frames.values()).date() + timedelta(days=1)
    refresh(TerminalApi(), list(known), Pacer(), today=today, known=known)


EXITS = {"stop_atr": 2.0, "target_r": 2.0, "max_bars": 10}


def test_a_rule_gives_the_trades_of_the_setup_trade(lab: Lab) -> None:
    library()
    lab.keep = np.ones_like
    result = trade_filter(rule=rule, group="stock", warmup=60, **EXITS)
    rows, first, last, gained = [], [], [], []
    for n in range(3):
        bars = stored_bars(f"S{n}")
        single = trade_setup(bars, rule, symbol=f"S{n}", warmup=60, **EXITS)
        table = features(bars)
        for trade in single.data["trade_list"]:
            if trade["bar"] < 252:
                continue
            rows.append(table.iloc[trade["bar"]].to_numpy())
            first.append(16436 + trade["bar"] + 1)
            last.append(16436 + trade["bar"] + trade["held"])
            gained.append(int(trade["r"] > 0))
    order = np.argsort(first, kind="stable")
    np.testing.assert_array_equal(lab.payload["x"], np.array(rows)[order])
    assert lab.payload["gained"].tolist() == np.array(gained)[order].tolist()
    weight = uniqueness(np.array(first)[order], np.array(last)[order])
    np.testing.assert_allclose(lab.payload["weight"], weight)
    assert result.data["left_out"] > 0 and result.data["block_days"] == 21
    text = str(result)
    assert "A rule on 3 markets of the library (group stock)" in text
    assert "Stop: 2 times the 14-bar average true range" in text
    assert "Costs: 0.10% a side (default)." in text and "after costs)" in text
    assert "survivors only" in text and len(text) < 3000


def test_the_result_of_a_rule_is_in_percent_after_costs(lab: Lab) -> None:
    library(2)
    lab.last = 1  # the newest trade is one of S1, whose setups come a day after those of S0
    result = trade_filter(rule=rule, group="stock", **EXITS)
    bars = stored_bars("S1")
    last = trade_setup(bars, rule, symbol="S1", **EXITS).data["trade_list"][-1]
    risk = (last["entry"] - last["stop"]) / last["entry"]
    assert result.data["all"]["mean"] == pytest.approx(last["r"] * risk * 100)


def test_a_rule_that_reads_the_next_bar_is_flagged(lab: Lab) -> None:
    library()
    text = str(trade_filter(rule=lambda df: df.close.shift(-1) > df.close * 1.01, group="stock"))
    assert "Look-ahead suspected at bar " in text
    assert len(text) < 3000
    (row,) = read_rows()
    assert row["labels"] == ["lookahead-suspected"]
    assert row["readings"]["alphaLookaheadFlags"] > 0


def test_what_cannot_be_asked_of_a_rule_is_one_sentence(lab: Lab) -> None:
    assert "The bars library is empty" in str(trade_filter(rule=rule))
    library(1)
    for options, said in (
        ({"group": "moon"}, "holds no markets of the group 'moon'"),
        ({"warmup": -1}, "warmup must be 0 or more"),
        ({"direction": "up"}, "direction must be"),
        ({"seconds": 0}, "Too few trades"),
        ({"rule": lambda df: df.nothing}, "First error, on S0: "),
    ):
        assert said in str(trade_filter(**{"rule": rule, **options}))
    assert read_rows() == []


# The ledger


def test_one_row_for_a_look_at_a_run(lab: Lab) -> None:
    text = str(trade_filter(run_of(ENTRIES)))
    (_, row) = read_rows()
    assert (row["kind"], row["look"], row["variants"]) == ("look", "trade_filter", 1)
    assert text.endswith("Recorded as run 2; it adds 1 try on this market.")


def test_one_row_for_a_rule_and_another_stop_is_another_try(lab: Lab) -> None:
    library()
    texts = [str(trade_filter(rule=rule, group="stock", stop_atr=stop)) for stop in (2.0, 2.0, 3.0)]
    first, same, other = read_rows()
    assert (first["kind"], first["market"], first["variants"]) == ("trade_filter", "LIBRARY|1d", 1)
    assert first["look_key"] == same["look_key"] != other["look_key"]
    assert (first["options"]["group"], other["options"]["stop_atr"]) == ("stock", 3.0)
    assert texts[0].endswith("Recorded as run 1; it adds 1 try on the library.")
    assert texts[1].endswith("Recorded as run 2; the same look was made before, so it adds no try.")
    assert texts[2].endswith("Recorded as run 3; it adds 1 try on the library.")
    assert runs_frame([first])["k_trade_filter"].tolist() == [1.0]


def test_a_ledger_that_cannot_be_written_still_gives_the_answer(lab: Lab) -> None:
    library()
    ledger_path().parent.mkdir(parents=True, exist_ok=True)
    ledger_path().write_text("not json\n")
    text = str(trade_filter(rule=rule, group="stock"))
    assert "Kept less all" in text and "Not recorded; not in the try count." in text
