"""A family of ideas on long files: the figures of `long_test`, one row for each market.

Every file here is made up: a store of bars in a temporary data folder and a library of its own.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.engine.run_store import load_result
from alpha_terminal.ideas import library
from alpha_terminal.ideas import table as table_module
from alpha_terminal.ideas.table import idea_table
from alpha_terminal.long_test import LongRun, long_run, long_test
from alpha_terminal.reports.words import FORBIDDEN_WORDS

pytestmark = pytest.mark.usefixtures("state")

ALWAYS = "from alpha_terminal.ideas.steps import in_out\ntrades = in_out([True] * len(df))\n"
AVERAGE = (
    "from alpha_terminal.ideas.steps import in_out\n"
    'trades = in_out((df["close"] > df["close"].rolling(20).mean()).to_numpy())\n'
)
RAISES = 'trades = [{"entry_i": 1, "exit_i": len(df) - 1}]\nif df["close"].iloc[0] > 150:\n'
RAISES += '    raise ValueError("no such bar")\n'
RECORD = """id = "{id}"
name = "Made up {id}"
year_published = 2020
market = "multi"
idea = "Made up."
mechanism_claimed = "None."
data_needed = ["daily prices"]
direction = "long"
holding_clock = "weeks"
decay_evidence = "None."
can_test_today = "yes"

[source]
authors = "Nobody"
title = "Nothing"
venue = "Here"
url = "https://example.org"

[run]
family = "{family}"
rule = "Made up."
differs = "Made up."
run_with = "sweep"
data_held = "yes"
data_note = "Made up."
markets = {markets}
code = '''
{code}'''
"""
Write = Callable[..., None]


@pytest.fixture
def idea(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Write:
    """Writes one record into a library of its own."""
    folder = tmp_path / "published"
    folder.mkdir()
    monkeypatch.setattr(library, "PUBLISHED_DIR", folder)

    def write(
        name: str, code: str = AVERAGE, markets: tuple = ("AAA", "BBB"), family: str = "trend"
    ) -> None:
        text = RECORD.format(id=name, code=code, markets=json.dumps(markets), family=family)
        (folder / f"{name}.toml").write_text(text, encoding="utf-8")

    return write


def fed_rate(root: Path, percent: float) -> None:
    told = pd.date_range("2009-12-01", "2020-12-31")
    known = told + pd.Timedelta(days=1)
    rate = {"obs_date": told.astype(str), "value": percent, "known_from": known.astype(str)}
    path = root / "context/fred/DFF.parquet"
    pd.DataFrame(rate).to_parquet(path, index=False)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    path.with_suffix(".json").write_text(json.dumps({"sha256": digest}))


@pytest.fixture
def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Write:
    """Writes the long file of one name, and the Fed funds rate at 3% a year."""
    monkeypatch.setenv("ALPHA_DATA_DIR", str(tmp_path / "data"))
    root = tmp_path / "data" / "main"
    for folder in ("store/bars", "store/actions", "context/fred"):
        (root / folder).mkdir(parents=True)
    fed_rate(root, 3.0)

    def write(
        symbol: str,
        close: np.ndarray,
        first: str = "2010-01-04",
        paid: dict | None = None,
        high: float = 1.0,  # times the close
    ) -> None:
        days = pd.bdate_range(first, periods=len(close))
        frame = {"ts": days.tz_localize("UTC"), **dict.fromkeys(("open", "high"), close)}
        frame |= {**dict.fromkeys(("low", "close"), close), "volume": 1.0}
        frame["high"] = close * high
        pd.DataFrame(frame).to_parquet(root / f"store/bars/{symbol}.parquet", index=False)
        actions = [
            {"action_type": "dividend", "ex_date": f"{days[bar]:%Y-%m-%d}", "amount": cash}
            for bar, cash in (paid or {}).items()
        ]
        (root / f"store/actions/{symbol}.json").write_text(json.dumps(actions))

    return write


def walk(seed: int, bars: int = 700, drift: float = 0.0004, size: float = 0.01) -> np.ndarray:
    return 100 * np.exp(np.cumsum(np.random.default_rng(seed).normal(drift, size, bars)))


def market_lines(text: str) -> list[str]:
    return [line for line in text.splitlines() if re.match(r"^[A-Z]+ [+-]\d", line)]


def test_two_ideas_on_two_markets(idea: Write, store: Write, tmp_path: Path) -> None:
    idea("b-always", ALWAYS)
    idea("a-average", AVERAGE)
    idea("other", AVERAGE, family="calendar")
    store("AAA", walk(1), paid={300: 0.5})
    store("BBB", walk(2))
    found = idea_table("trend")
    assert str(found) == found.text
    lines = found.text.splitlines()
    assert lines[0] == (
        "Family trend, commission 0.1% a side, with dividends and interest on idle cash, "
        "2010-01-04 to 2012-09-07."
    )
    assert lines[1] == table_module.HEADER
    assert [line.split(":")[0] for line in lines[2:8:3]] == ["a-average", "b-always"]
    assert len(market_lines(found.text)) == 4
    rows = read_rows()
    assert [(row["kind"], row["market"], row["variants"]) for row in rows] == [
        ("run", "AAA|1d", 1),
        ("run", "BBB|1d", 1),
    ] * 2
    noted = json.loads((tmp_path / "state" / "idea-runs.json").read_text(encoding="utf-8"))
    assert {name: [run["run"] for run in runs] for name, runs in noted.items()} == {
        "a-average": [1, 2],
        "b-always": [3, 4],
    }
    assert "4 tests: the best is partly luck, and the markets move together" in found.text
    for sentence in table_module.WORDS:
        assert found.text.count(sentence) == 1
    assert not set(found.text.lower().split()) & set(FORBIDDEN_WORDS)


def test_each_figure_is_that_of_long_test_alone(idea: Write, store: Write) -> None:
    idea("average", AVERAGE, markets=("AAA", "BBB", "CCC"))
    for seed, symbol in enumerate(("AAA", "BBB", "CCC")):
        store(symbol, walk(seed), paid={100: 1.0, 400: 1.0})
    found = idea_table("trend", start="2010-03-01")
    for row in found.data["rows"]:
        alone = long_test(AVERAGE, row["market"], start="2010-03-01").data
        own, held = alone["rows"]["strategy with"], alone["rows"]["holding with"]
        assert row["return"] == own["return_per_year_pct"]
        assert row["fall"] == own["worst_fall_pct"]
        assert row["hold_return"] == held["return_per_year_pct"]
        assert row["hold_fall"] == held["worst_fall_pct"]
        assert row["earlier"] == alone["stats"]["alphaEarlierReturnPerYearPct"]
        assert row["recent"] == alone["stats"]["alphaRecentReturnPerYearPct"]
        assert row["trades"] == alone["stats"]["totalTrades"]
        assert (
            f"{row['market']} {row['return']:+.1f} -{row['fall']:.0f}|{row['hold_return']:+.1f} "
            f"-{row['hold_fall']:.0f}|{row['earlier']:+.1f} {row['recent']:+.1f}|{row['trades']}"
            f"|beat {alone['stats']['alphaRandomBeatPct']:.0f}% of random dates"
        ) in found.text.splitlines()
    rows = found.data["rows"]
    middle = [sorted(r[p] - r[f"hold_{p}"] for r in rows)[1] for p in ("earlier", "recent")]
    smaller = sum(r["fall"] < r["hold_fall"] for r in rows)
    said = (
        f"average: less holding, middle of the markets: earlier {middle[0]:+.1f}, "
        f"recent {middle[1]:+.1f}; smaller fall {smaller}/3"
    )
    assert said in found.text


def test_each_row_says_how_many_random_dates_it_beat(
    idea: Write, store: Write, monkeypatch: pytest.MonkeyPatch
) -> None:
    idea("average", AVERAGE, markets=("AAA", "BBB", "CCC"))
    shares = {"AAA": 37.2, "BBB": 100.0, "CCC": None}
    for seed, symbol in enumerate(shares):
        store(symbol, walk(seed))

    def with_share(script: str, symbol: str, **asked: object) -> LongRun:
        made = long_run(script, symbol, **asked)
        made.result.stats["alphaRandomBeatPct"] = shares[symbol]
        return made

    monkeypatch.setattr(table_module, "long_run", with_share)
    lines = market_lines(idea_table("trend").text)
    assert [line.rpartition("|")[2] for line in lines] == [
        "beat 37% of random dates",
        "beat 100% of random dates",
        "random dates: none",
    ]


def test_always_in_beside_holding_by_hand(idea: Write, store: Write, tmp_path: Path) -> None:
    """Flat at 100 and no interest: one dividend of 1.00 a share and the commission are left."""
    idea("always", ALWAYS, markets=("AAA",))
    store("AAA", np.full(261, 100.0), paid={130: 1.0})
    fed_rate(tmp_path / "data" / "main", 0.0)
    (row,) = idea_table("trend").data["rows"]
    # 1,000 shares: 1,000 dollars of dividends less 100 dollars of commission on each side.
    end = 100_000 + 1_000 - 2 * 100
    run = long_run(ALWAYS, "AAA")
    (trade,) = run.result.trades
    assert (trade._entry_i, trade._exit_i) == (1, 260)
    assert run.result.final_equity == pytest.approx(end, rel=1e-9)
    # Holding buys 10 more shares with its dividend and pays the commission when it sells them.
    assert run.held.final_equity == pytest.approx(end - 1, rel=1e-9)
    # 4 January 2010 to 3 January 2011 are 364 days, and one bar more than the steps between them.
    yearly = ((end / 100_000) ** (365.25 / 364) - 1) * 100
    assert row["return"] == pytest.approx(yearly, abs=0.01)
    assert row["hold_return"] == pytest.approx(yearly, abs=0.01)
    assert row["trades"] == 1


def test_holding_is_measured_from_the_start_and_in_the_same_two_parts(
    idea: Write, store: Write, tmp_path: Path
) -> None:
    """The price doubles before `start`; after it nothing moves but one dividend, paid early."""
    idea("always", ALWAYS, markets=("AAA",))
    store("AAA", np.r_[np.full(100, 50.0), np.full(300, 100.0)], paid={150: 1.0})
    fed_rate(tmp_path / "data" / "main", 0.0)
    begins = pd.bdate_range("2010-01-04", periods=400)[100]
    found = idea_table("trend", start=f"{begins:%Y-%m-%d}")
    (row,) = found.data["rows"]
    assert row["first"] == begins.timestamp()
    assert row["return"] == pytest.approx(row["hold_return"], abs=0.01)
    assert row["hold_earlier"] == pytest.approx(row["earlier"], abs=0.01)
    assert row["hold_recent"] == pytest.approx(row["recent"], abs=0.01)
    # The dividend of 1% and the purchase lie in the first part, the sale in the second.
    assert row["hold_earlier"] > 1.0 and row["hold_recent"] < 0


def test_a_start_and_a_market_that_begins_later(idea: Write, store: Write) -> None:
    idea("average")
    store("AAA", walk(1, 1000))
    store("BBB", walk(2, 480), first="2012-03-01")
    found = idea_table("trend", start="2010-02-10")
    assert "Later start: BBB from 2012-03." in found.text
    first = pd.Timestamp("2010-02-10").timestamp()
    for row in read_rows():
        trades = load_result(row["result_sha256"])["trades"]
        assert trades and min(trade["entry_ts"] for trade in trades) >= first
    assert "Later start" not in idea_table("trend").text
    assert "Later start" not in idea_table("trend", start="2011-04-10").text  # 11 months


def test_one_script_that_raises_is_one_sentence(idea: Write, store: Write, tmp_path: Path) -> None:
    idea("a-fine", AVERAGE)
    idea("b-raises", RAISES)
    store("AAA", walk(1))
    store("BBB", 2 * walk(2))
    found = idea_table("trend")
    (line,) = [line for line in found.text.splitlines() if "no such bar" in line]
    assert line.startswith("BBB: ")
    assert len(market_lines(found.text)) == 3
    assert "3 tests: the best is partly luck" in found.text
    noted = json.loads((tmp_path / "state" / "idea-runs.json").read_text(encoding="utf-8"))
    assert [run["run"] for run in noted["b-raises"]] == [3]


def test_a_trade_that_cannot_be_read_stops_no_other_idea(idea: Write, store: Write) -> None:
    idea("a-odd", 'trades = [{"entry_i": "soon", "exit_i": 3}]\n', markets=("AAA",))
    idea("b-stops", "import sys\ntrades = sys.exit()\n", markets=("AAA",))
    idea("c-fine", AVERAGE, markets=("AAA",))
    store("AAA", walk(1))
    found = idea_table("trend")
    assert [row["ok"] for row in found.data["rows"]] == [False, False, True]
    said = "AAA: The test could not run, and is not recorded: "
    assert f"{said}ValueError: invalid literal for int()" in found.text
    assert f"{said}the script stopped itself with sys.exit()." in found.text
    assert len(read_rows()) == 1


def test_markets_without_a_long_file(idea: Write, store: Write) -> None:
    idea("average", markets=("AAA", "BTC/USD"))
    idea("coins", markets=("BTC/USD",))
    store("AAA", walk(1))
    found = idea_table("trend")
    assert found.text.count("Not in the long files: BTC/USD.") == 1
    assert "coins: not in the long files: use run_idea." in found.text
    assert [row["market"] for row in read_rows()] == ["AAA|1d"]
    # With one market there is no middle to give.
    assert "average:" in found.text.splitlines()
    none = idea_table("trend", symbols="ZZZ")
    assert none.text == "Not in the long files: ZZZ."
    assert none.data["rows"] == []
    assert len(read_rows()) == 1


def test_an_unknown_market_that_was_named_is_all_that_is_said(idea: Write, store: Write) -> None:
    idea("average")
    idea("later")
    store("AAA", walk(1))
    assert idea_table("trend", "NOPE").text == "Not in the long files: NOPE."
    both = idea_table("trend", ["AAA", "NOPE"]).text
    assert both.count("Not in the long files: NOPE.") == 1
    assert "use run_idea" not in both


def test_a_test_that_was_made_before_is_named(idea: Write, store: Write) -> None:
    store("AAA", walk(1))
    store("BBB", walk(2))
    idea("one", markets=("AAA",))
    assert "Made before" not in str(idea_table("trend"))
    text = str(idea_table("trend", ["AAA", "BBB"]))
    assert "Made before with the same settings: one AAA (run 1)." in text


def test_one_test_is_not_the_best_of_several(idea: Write, store: Write) -> None:
    idea("average", markets=("AAA",))
    store("AAA", walk(1))
    text = idea_table("trend").text
    assert "1 test." in text.splitlines()
    assert "partly luck" not in text and "separate proofs" not in text


def test_the_two_parts_less_holding_are_named(
    idea: Write, store: Write, monkeypatch: pytest.MonkeyPatch
) -> None:
    parts = {
        "SPY": {"earlier": 12.0, "hold_earlier": 10.0, "recent": 4.0, "hold_recent": 5.0},
        "QQQ": {"earlier": 14.0, "hold_earlier": 10.0, "recent": 3.0, "hold_recent": 5.0},
    }
    rows = {row["market"]: row for row in made_rows(1)}
    idea("average", markets=tuple(parts))
    for market in parts:
        store(market, np.full(5, 100.0))
    made = {market: rows[market] | part for market, part in parts.items()}
    monkeypatch.setattr(
        table_module, "_measure", lambda r, market, start: made[market] | {"idea": r.id}
    )
    text = idea_table("trend").text
    said = "less holding, middle of the markets: earlier +3.0, recent -1.5; smaller"
    assert f"average: {said}" in text
    idea("later", markets=tuple(parts))
    assert idea_table("trend").text.count(said) == 2


def test_an_unknown_family_and_an_unknown_idea_are_sentences(idea: Write, store: Write) -> None:
    idea("average")
    idea("monday", family="calendar")
    store("AAA", walk(1))
    store("BBB", walk(2))
    assert idea_table("momentum").text == (
        'No family "momentum" has scripts. Families: calendar, trend.'
    )
    assert idea_table("trend", start="soon").text == (
        "start= takes a day such as \"1998-01-01\", not 'soon'."
    )
    assert read_rows() == []
    found = idea_table("trend", ideas=["average", "nope"], symbols=["bbb"])
    assert "No script of the family trend: nope." in found.text
    assert [row["market"] for row in read_rows()] == ["BBB|1d"]


def test_the_time_is_kept(idea: Write, store: Write, monkeypatch: pytest.MonkeyPatch) -> None:
    idea("average")
    idea("later")
    store("AAA", walk(1))
    store("BBB", walk(2))
    none = idea_table("trend", seconds=0)
    assert none.text == "No time was left for a test. Give idea_table more than 0 seconds."
    assert read_rows() == []
    ticks = iter([0.0, 0.0, 6.0, 12.0])
    monkeypatch.setattr(table_module, "monotonic", lambda: next(ticks))
    found = idea_table("trend", seconds=10)
    assert len(market_lines(found.text)) == len(read_rows()) == 2
    assert "The time was used up. Not tested: later on AAA, BBB." in found.text
    assert found.data["left"] == [("later", "AAA"), ("later", "BBB")]


def made_rows(count: int) -> list[dict]:
    """Rows as `_measure` gives them, with two digits before each point."""
    figures = {"return": 14.04, "fall": 23.0, "hold_return": 16.0, "hold_fall": 47.0}
    figures |= {"earlier": 13.0, "recent": 15.0, "hold_earlier": 24.2, "hold_recent": 28.3}
    figures |= {"ok": True, "commission_pct": 0.1, "trades": 1234, "lookahead_flags": 0}
    figures |= {"first": 883699200, "last": 1766620800}
    figures |= {"fills_outside": 0, "no_rate": 0, "jumps": 0, "gaps": 0, "random_beat": 37.2}
    return [
        {"idea": f"made-up-trend-idea-{i:02d}", "market": m, "run_id": 4 * i + n + 1, **figures}
        for i in range(count)
        for n, m in enumerate(("SPY", "QQQ", "GLD", "TLT"))
    ]


def test_a_script_that_reads_later_bars_is_marked(idea: Write, store: Write) -> None:
    ahead = AVERAGE.replace('df["close"] >', 'df["close"].shift(-5) >')
    idea("a-fine", AVERAGE, markets=("AAA",))
    idea("b-ahead", ahead, markets=("AAA",))
    store("AAA", walk(1))
    fine, looks = market_lines(idea_table("trend").text)
    assert " look-ahead suspected|beat " in looks
    assert "look-ahead" not in fine


def test_a_script_that_sells_at_the_high_is_marked(idea: Write, store: Write) -> None:
    script = """trades = [{"entry_i": i, "exit_i": i + 2, "exit": df.high[i + 2]}
          for i in range(1, 200, 10)]"""
    idea("at-the-high", script, markets=("AAA",))
    # On a bar without a range the high is the close, and a sale at the close is honest.
    store("AAA", walk(1), high=1.01)
    (line,) = market_lines(idea_table("trend").text)
    assert " look-ahead suspected|beat " in line


def test_what_is_wrong_with_a_row_is_said(
    idea: Write, store: Write, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows = {row["market"]: row for row in made_rows(1)}
    odd = {"commission_pct": 0.0, "no_rate": 5, "hold_fall": 23.0, "run_id": 0}
    odd |= {"fills_outside": 1, "return": None}
    idea("average", markets=tuple(rows))
    for market in rows:
        store(market, np.full(5, 100.0))
    monkeypatch.setattr(table_module, "_measure", lambda r, market, start: rows[market] | odd)
    text = idea_table("trend").text
    assert "commission 0, not after costs" in text.splitlines()[0]
    known = "Bars without a known Fed funds rate, where idle cash earns nothing: "
    assert f"{known}SPY (5), QQQ (5), GLD (5), TLT (5)." in text
    assert "4 of the tests NOT RECORDED in the run ledger." in text
    assert "SPY not defined -23|+16.0 -23|+13.0 +15.0|1234 fills outside their bar" in text
    assert "smaller fall 0/4" in text  # the same fall is no smaller one


@pytest.mark.parametrize(("count", "at_least"), [(11, 8), (20, 7)])
def test_a_long_table_loses_whole_ideas_from_the_end(
    idea: Write, store: Write, monkeypatch: pytest.MonkeyPatch, count: int, at_least: int
) -> None:
    rows = {(row["idea"], row["market"]): row for row in made_rows(count)}
    markets = ("SPY", "QQQ", "GLD", "TLT")
    for name in dict.fromkeys(name for name, _ in rows):
        idea(name, markets=markets)
    for market in markets:
        store(market, np.full(5, 100.0))
    monkeypatch.setattr(table_module, "_measure", lambda r, market, start: rows[r.id, market])
    found = idea_table("trend", start="1998-01-01")
    assert len(found.text) < 3000
    ids = sorted({name for name, _ in rows})
    shown = [name for name in ids if f"{name}: less holding" in found.text]
    assert len(shown) >= at_least
    assert shown == ids[: len(shown)]
    # No room for the words on every idea: the first says what the two numbers are.
    assert f"{ids[0]}: less holding, middle of the markets: earlier -11.2, " in found.text
    assert found.text.count("middle of the markets") == 1
    assert found.text.count("|1234|beat 37% of random dates\n") == 4
    assert found.text.count("|1234|37%\n") == 4 * (len(shown) - 1)
    assert len(market_lines(found.text)) == 4 * len(shown)
    left = ids[len(shown) :]
    if left:
        names = ", ".join(f'"{name}"' for name in left)
        assert f'idea_table("trend", ideas=[{names}], start="1998-01-01")' in found.text
    assert len(found.data["rows"]) == 4 * count


def test_a_long_table_names_the_two_parts_at_the_first_idea_that_has_them(
    idea: Write, store: Write, monkeypatch: pytest.MonkeyPatch
) -> None:
    made = {(row["idea"], row["market"]): row for row in made_rows(20)}
    names = list(dict.fromkeys(name for name, _ in made))
    markets = ("SPY", "QQQ", "GLD", "TLT")
    for name in names:
        idea(name, markets=markets)
    for market in markets:
        store(market, np.full(5, 100.0))
        if market != "SPY":
            made[names[0], market] |= {"ok": False, "reason": "No result."}
    monkeypatch.setattr(table_module, "_measure", lambda r, market, start: made[r.id, market])
    text = idea_table("trend").text
    assert text.count("middle of the markets") == 1
    assert f"{names[1]}: less holding, middle of the markets: earlier " in text


def test_the_call_for_the_ideas_not_shown_keeps_the_markets(
    idea: Write, store: Write, monkeypatch: pytest.MonkeyPatch
) -> None:
    made = {(row["idea"], row["market"]): row for row in made_rows(20)}
    for name in dict.fromkeys(name for name, _ in made):
        idea(name)
    markets = ["SPY", "QQQ", "GLD", "TLT"]
    for market in markets:
        store(market, np.full(5, 100.0))
    monkeypatch.setattr(table_module, "_measure", lambda r, market, start: made[r.id, market])
    text = idea_table("trend", symbols=markets, start=1998).text
    assert '"], symbols=["SPY", "QQQ", "GLD", "TLT"], start="1998-01-01")' in text


def test_a_year_as_a_number_is_the_start_of_that_year(idea: Write, store: Write) -> None:
    idea("average", markets=("AAA",))
    store("AAA", walk(1, 700))
    (row,) = idea_table("trend", start=2011).data["rows"]
    assert row["first"] == pd.Timestamp("2011-01-03").timestamp()


def test_a_script_that_drops_its_first_bars_is_no_later_start(idea: Write, store: Write) -> None:
    drops = 'df["a"] = df["close"].rolling(300).mean()\ndf.dropna(inplace=True)\n' + ALWAYS
    idea("drops", drops, markets=("AAA",))
    store("AAA", walk(1))
    found = idea_table("trend", start="2010-01-04")
    assert "Later start" not in found.text
    (row,) = found.data["rows"]
    alone = long_test(drops, "AAA", start="2010-01-04").data["rows"]["holding with"]
    assert row["hold_return"] == alone["return_per_year_pct"]


def test_later_bars_move_no_closed_trade(idea: Write, store: Write) -> None:
    idea("average", markets=("AAA",))
    whole = walk(1, 900)
    changed = np.r_[whole[:600], whole[600:] * 2]
    seen = []
    for close in (whole, changed):
        store("AAA", close)
        idea_table("trend", start="2010-02-10")
        trades = load_result(read_rows()[-1]["result_sha256"])["trades"]
        cut = pd.bdate_range("2010-01-04", periods=900)[600].timestamp()
        seen.append([t for t in trades if t["exit_ts"] < cut])
    assert seen[0] and [t["entry_ts"] for t in seen[0]] == [t["entry_ts"] for t in seen[1]]
    assert [t["pnl"] for t in seen[0]] == [t["pnl"] for t in seen[1]]
