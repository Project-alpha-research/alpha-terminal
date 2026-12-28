"""The lookalike reading: which stretches count, returns after costs, words and the ledger row.

A fake is not needed: the search is the carried rescaling and numpy, and runs here for real.
"""

from __future__ import annotations

import sys
from datetime import date

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.engine import looks
from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.engine.runs_table import runs_frame
from alpha_terminal.home.bars import CleanBars, Pacer
from alpha_terminal.home.universe import Market
from alpha_terminal.research.bars_store import refresh
from alpha_terminal.research.one_market import market_bars
from alpha_terminal.research.reading import ResearchError, price, whole
from alpha_terminal.shapes import lookalike
from alpha_terminal.shapes.alike import closest, first_days, likeness
from alpha_terminal.terminal_api import TerminalApi

search = sys.modules["alpha_terminal.shapes.lookalike"]  # the function hides the module's name
VERDICTS = ("passed", "failed", "supported", "rejected", "significant", "proven", "validated")
PRICES = ["open", "high", "low", "close"]


@pytest.fixture(autouse=True)
def state(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(tmp_path / "state"))


def walk(count: int, seed: int) -> pd.DataFrame:
    close = 100 * np.exp(np.cumsum(np.random.default_rng(seed).normal(0, 0.012, count)))
    opened = np.r_[100, close[:-1]]
    ts = 1262304000 + np.arange(count) * 86400
    return pd.DataFrame({"ts": ts, "open": opened, "high": close, "low": close, "close": close})


def test_likeness_is_the_correlation_with_the_last_stretch(walk400: pd.DataFrame) -> None:
    close = walk400["close"].to_numpy(float, copy=True)
    close[50:75] = 7.0  # a flat stretch has no shape
    alike = likeness(close, 20)
    assert len(alike) == 361  # the last one ends on bar 379, before the last 20 bars
    for at in (0, 40, 200, 360):
        want = np.corrcoef(close[at : at + 20], close[-20:])[0, 1]
        assert alike[at] == pytest.approx(want)
    assert np.flatnonzero(np.isnan(alike)).tolist() == list(range(50, 56))


def test_a_stretch_counts_without_a_look_at_the_bars_after_it() -> None:
    """At one level, the choice up to any bar is the same with and without the bars that follow."""
    alike = likeness(walk(900, 4)["close"].to_numpy(), 20)
    for level in (0.3, 0.6, 0.8):
        whole_history = first_days(alike, level, 20)
        for cut in range(0, len(alike), 7):
            assert first_days(alike[:cut], level, 20) == [at for at in whole_history if at < cut]


def test_a_better_stretch_just_after_does_not_replace_the_one_that_counts() -> None:
    alike = np.full(100, 0.1)
    alike[40:46] = [0.80, 0.85, 0.90, 0.95, 0.99, 0.90]
    assert first_days(alike, 0.8, 20) == [40]


def test_the_level_is_the_lowest_that_gives_the_count_asked_for() -> None:
    """Three groups rise to 0.9, 0.8 and 0.5. For two of them the level is 0.6, not 0.8."""
    alike = np.full(100, 0.1)
    alike[10:13], alike[40:42], alike[70] = [0.6, 0.7, 0.9], [0.65, 0.8], 0.5
    assert closest(alike, 2, 20) == ([10, 40], 0.6)
    assert closest(alike, 1, 20) == ([12], 0.9)
    assert closest(-alike, 2, 20) == ([], None)


def test_on_random_prices_what_follows_is_not_tilted_against_the_shape() -> None:
    """600 random walks of 700 bars. Taking the best of each group gives -0.6% to -0.8% here."""
    tilt = []
    for seed in range(600):
        bars = walk(700, 5000 + seed)
        close, opened = bars["close"].to_numpy(), bars["open"].to_numpy()
        chosen, _ = closest(likeness(close, 20), 20, 20)
        ends = np.array(chosen) + 19
        way = np.sign(np.polyfit(np.arange(20), close[-20:], 1)[0])
        tilt.append([way * (close[ends + h] / opened[ends + 1] - 1).mean() for h in (5, 10, 20)])
    tilt = np.array(tilt)
    assert (tilt.std(axis=0) / np.sqrt(len(tilt)) < 0.0006).all()  # enough walks to see 0.2%
    assert (np.abs(tilt.mean(axis=0)) < 0.002).all()


def test_the_closest_are_separate_and_the_same_way_up(walk400: pd.DataFrame) -> None:
    data = lookalike("X", df=walk400, window=5, top=500).data
    starts = [m["start"] for m in data["matches"]]
    assert len(starts) > 10
    assert min(np.diff(starts)) >= 11  # spaced as the random stretches are, also a short window
    assert min(m["likeness"] for m in data["matches"]) > 0
    text = str(lookalike("X", df=walk400, top=500))
    assert "500 were asked; no other separate stretch fits that rule." in text


def test_a_short_history_gives_few_and_the_text_says_how_alike_they_are(
    walk400: pd.DataFrame,
) -> None:
    reading = lookalike("X", df=walk400)
    data = reading.data
    assert (data["fit"], data["asked"]) == (19, 4)
    assert len(data["matches"]) <= 4
    assert min(m["likeness"] for m in data["matches"]) >= data["level"] > 0.5
    assert f"{len(data['matches'])} of about 19 separate stretches" in str(reading)
    assert f"its likeness reached {data['level']:.2f}" in str(reading)
    assert lookalike("X", df=walk(2500, 1)).data["asked"] == 20


def test_no_stretch_the_same_way_up_is_said_and_every_row_is_there() -> None:
    bars = walk(80, 1)
    for name in PRICES:
        bars[name] = np.r_[np.linspace(200, 100, 60), np.linspace(100, 120, 20)]
    text = str(lookalike("X", df=bars))
    assert "No earlier stretch moved the same way at all" in text
    assert text.count("no complete matches") == 3


def test_a_planted_repeat_is_named_with_its_days(walk400: pd.DataFrame) -> None:
    planted = walk400.copy()
    planted.loc[100:119, "close"] = 50 + walk400["close"].to_numpy()[-20:] / 2
    reading = lookalike("X", df=planted)
    best = reading.data["closest"]
    assert (best["start"], best["end"]) == (100, 119)
    assert best["likeness"] == pytest.approx(1.0)
    assert "Closest: 2010-04-11 to 2010-04-30, likeness 1.00" in str(reading)
    assert any(abs(m["start"] - 100) < 20 for m in reading.data["matches"])


def test_the_return_after_a_match_is_next_open_to_close_after_costs(walk400: pd.DataFrame) -> None:
    data = lookalike("X", df=walk400, top=3).data
    opened, closed = walk400["open"], walk400["close"]
    for match in data["matches"]:
        end = match["end"]
        assert (match["from"], match["to"]) == (walk400["ts"][end - 19], walk400["ts"][end])
        for h in (5, 10, 20):
            want = closed[end + h] / opened[end + 1] - 1 - 0.002
            assert match["after"][h] == pytest.approx(want)
    want = np.mean([m["after"][5] for m in data["matches"]])
    assert data["horizons"][5]["mean"] == pytest.approx(want)


def test_a_commission_of_zero_says_not_after_costs(walk400: pd.DataFrame) -> None:
    paid, free = lookalike("X", df=walk400), lookalike("X", df=walk400, commission_pct=0)
    gap = free.data["horizons"][10]["mean"] - paid.data["horizons"][10]["mean"]
    assert gap == pytest.approx(0.002)
    assert "costs of 0.10% a side (default)" in str(paid)
    assert "not after costs" in str(free)


def test_later_bars_do_not_change_the_answer_for_an_earlier_day(walk400: pd.DataFrame) -> None:
    changed = walk400.copy()
    changed.loc[301:, PRICES] *= 3.0
    as_of = pd.to_datetime(walk400["ts"][300], unit="s").strftime("%Y-%m-%d")
    before = lookalike("X", df=walk400, as_of=as_of).data
    after = lookalike("X", df=changed, as_of=as_of).data
    before.pop("recorded"), after.pop("recorded")
    assert before == after
    assert before["bars_to"] == walk400["ts"][300]


def test_every_match_and_its_random_stretches_end_before_the_last_bars(
    walk400: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = []
    real = search.horizon_figures

    def spy(ts, matches, usable, *more):
        seen.append(usable[0].max())
        return real(ts, matches, usable, *more)

    monkeypatch.setattr(search, "horizon_figures", spy)
    data = lookalike("X", window=30, df=walk400).data
    assert max(m["end"] for m in data["matches"]) < 370
    assert max(seen) < 370


def test_the_text_is_short_complete_and_without_verdicts() -> None:
    text = str(lookalike("X", df=walk(2500, 3)))
    assert len(text) < 3000
    for words in ("h=5 ", "h=10 ", "h=20 ", "random", "earlier", "recent", "survivors only"):
        assert words in text
    assert text.count("survivors only") == 1
    assert not any(word in text.lower() for word in VERDICTS)


def test_one_bad_price_leaves_out_its_bar_and_never_the_result(walk400: pd.DataFrame) -> None:
    holed = walk400.copy()
    holed.loc[5, "open"], holed.loc[9, "close"] = np.nan, 0.0
    reading = lookalike("X", df=holed)
    assert "Left out: 2 bars with a missing or zero price (2010-01-06, 2010-01-10)." in str(reading)
    assert reading.data["bar_count"] == 398
    assert "h=20 " in str(reading)
    unread = walk400.assign(high=np.nan)  # the search does not read the high
    assert lookalike("X", df=unread).data["bar_count"] == 400


def test_one_ledger_row_a_call_and_the_runs_table_knows_the_kind(walk400: pd.DataFrame) -> None:
    lookalike("X", df=walk400)
    lookalike("X", df=walk400)
    first, second = read_rows()
    assert (first["kind"], first["variants"], first["market"]) == ("lookalike", 3, "X|1d")
    assert first["look_key"] == second["look_key"]
    frame = runs_frame([first, second])
    assert frame["k_lookalike"].tolist() == [1.0, 1.0] and frame["kind"].isna().all()


def test_a_recorded_look_asks_home_for_the_new_runs_table(
    walk400: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked = []
    monkeypatch.setattr(looks, "refresh_in_background", lambda: asked.append(len(read_rows())))
    text = str(lookalike("X", df=walk400))
    assert asked == [1]  # once, when the row is in the ledger
    assert "Recorded as run 1, counted as 3 tries." in text


def test_a_ledger_that_cannot_be_written_never_withholds_the_result(
    walk400: pd.DataFrame, tmp_path
) -> None:
    (tmp_path / "state" / "ledger").mkdir(parents=True)
    (tmp_path / "state" / "ledger" / "runs.jsonl").write_text("damaged\n")
    text = str(lookalike("X", df=walk400))
    assert "Not recorded" in text and "h=20 " in text


@pytest.mark.parametrize(
    "options", [{"window": 3}, {"window": 20.5}, {"window": "20"}, {"top": 0}, {"as_of": "soon"}]
)
def test_an_impossible_request_is_a_plain_sentence(walk400: pd.DataFrame, options: dict) -> None:
    with pytest.raises(ResearchError):
        lookalike("X", df=walk400, **options)
    assert read_rows() == []


def test_too_few_bars_and_a_flat_market_are_plain_sentences(walk400: pd.DataFrame) -> None:
    with pytest.raises(ResearchError, match="needs at least 60 daily bars; X has 50"):
        lookalike("X", df=walk400.iloc[:50])
    with pytest.raises(ResearchError, match="last 20 closes of X are all the same"):
        lookalike("X", df=walk400.assign(open=5.0, close=5.0))
    with pytest.raises(ResearchError, match="No daily bar of X has a usable price"):
        lookalike("X", df=walk400.assign(close=0.0))


def test_whole_numbers_of_every_kind_are_the_same_setting(walk400: pd.DataFrame) -> None:
    lookalike("X", df=walk400, window=20.0, top=np.int64(4))
    lookalike("X", df=walk400, window=np.int32(20), top=4)
    first, second = read_rows()
    assert first["look_key"] == second["look_key"]
    for wrong in (True, None, float("nan"), float("inf")):
        with pytest.raises(ResearchError, match="^days must be a whole number from 1 to 60, not "):
            whole(wrong, "days", 1, 60)


def test_a_price_is_never_a_power_of_ten() -> None:
    shown = {1.70505e-05: "0.0000170505", 2762204.4: "2,762,204", 100.0: "100", 431.256: "431.256"}
    assert [price(value) for value in shown] == list(shown.values())
    assert price(61234.567) == "61,234.6"


def test_bars_come_from_the_library(walk400: pd.DataFrame) -> None:
    known = {}
    for symbol, frame in {"X": walk400, "Y": walk400.iloc[100:]}.items():
        wide = frame.drop(columns="ts")
        wide.index = pd.to_datetime(frame["ts"], unit="s")
        known[Market(symbol, "stock")] = CleanBars(wide, 0, {})
    refresh(TerminalApi(), list(known), Pacer(), today=date(2026, 12, 9), known=known)
    bars = market_bars("Y")
    assert bars["ts"].tolist() == walk400["ts"][100:].tolist()
    assert bars["close"].to_numpy() == pytest.approx(walk400["close"][100:].to_numpy())
