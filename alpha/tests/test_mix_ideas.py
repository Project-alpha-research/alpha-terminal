"""One account over several ideas, through the one call, on recorded runs of made-up returns."""

from __future__ import annotations

import re
from datetime import date

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.engine import looks, runs_table
from alpha_terminal.engine.kinds import KIND_WORDS
from alpha_terminal.engine.ledger import LedgerError, append_row, read_rows
from alpha_terminal.engine.run_store import store_result
from alpha_terminal.engine.runs_table import runs_frame
from alpha_terminal.follow.book import journal
from alpha_terminal.ideas.mix import add_to_mix, mix_ideas
from alpha_terminal.ideas.saved import _store
from alpha_terminal.ideas.together import ideas_together
from alpha_terminal.markets.bars import CleanBars, Pacer
from alpha_terminal.markets.universe import Market
from alpha_terminal.reports.words import FORBIDDEN_WORDS
from alpha_terminal.research.bars_store import refresh
from alpha_terminal.setup_lab import SetupLabError
from alpha_terminal.setup_lab.study import record
from alpha_terminal.terminal_api import TerminalApi

pytestmark = pytest.mark.usefixtures("state")

DAYS = pd.bdate_range("2021-01-04", periods=700)
NEED = "This needs at least two ideas with daily returns, and here the number is"
WAYS = ["equal", "calm", "even risk", "family"]


@pytest.fixture(autouse=True)
def no_terminal(monkeypatch: pytest.MonkeyPatch) -> None:
    def missing(symbol: str, **_: object) -> pd.DataFrame:
        raise SetupLabError(f"LSE sent no daily bars for {symbol}.")

    monkeypatch.setattr("alpha_terminal.research.correlations.load_bars", missing)


def noise(seed: int, spread: float = 0.01, days: pd.DatetimeIndex = DAYS) -> pd.Series:
    rng = np.random.default_rng(seed)
    return pd.Series(rng.normal(0.0005, spread, len(days)), index=days)


def recorded(returns: pd.Series, symbol: str = "SPY", pct: float = 0.1, **fields) -> int:
    stamps = [int(t) for t in returns.index.as_unit("s").asi8]
    row = {
        "kind": "run",
        "market": f"{symbol}|1d",
        "symbol": symbol,
        "result_sha256": store_result({"ts": stamps, "returns": returns.tolist()}),
        "costs": {"on": pct > 0, "pct": pct},
        "error": None,
        **fields,
    }
    return append_row(row)["run_index"]


def named(name: str, run: int) -> None:
    facts = {"name": name, "why": "", "run": run, "kind": "run", "symbol": "SPY", "code": "x"}
    _store({**facts, "timeframe": "1d", "saved_at": "2026-12-27T00:00:00+00:00"})


def three() -> list[int]:
    return [recorded(noise(1, 0.005)), recorded(noise(2, 0.01)), recorded(noise(3, 0.02), pct=0)]


def keep_spy(close: pd.Series) -> None:
    frame = pd.DataFrame({name: close for name in ("open", "high", "low", "close")})
    known = {Market("SPY", "etf"): CleanBars(frame.assign(volume=1000.0), 0, {})}
    refresh(TerminalApi(), list(known), Pacer(), today=date(2026, 12, 8), known=known)


def equal_by_hand(table: np.ndarray, days: pd.DatetimeIndex, rate: float):
    """The equal account one day at a time: back to equal parts on each first day of a month.
    Gives its returns and all that was paid for moving money."""
    months = [day.month for day in days]
    parts, found, total = None, [], 0.0
    for i in range(60, len(days)):
        paid = 0.0
        if months[i] != months[i - 1]:
            count = table.shape[1]
            if parts is None:
                parts = np.full(count, 1 / count)
            else:
                paid = rate * np.abs(parts / parts.sum() - 1 / count).sum()
                parts = np.full(count, parts.sum() / count)
                total += paid
        if parts is None:
            continue
        before = parts.sum()
        parts = parts * (1 + table[i]) * (1 - paid)
        found.append(parts.sum() / before - 1)
    return found, total


def test_the_row_equal_is_the_account_worked_out_by_hand() -> None:
    found = mix_ideas(runs=three())
    table = np.column_stack([noise(1, 0.005), noise(2, 0.01), noise(3, 0.02)])
    expected, paid = equal_by_hand(table, DAYS, 0.001)
    assert found.data["accounts"]["equal"].tolist() == pytest.approx(expected, abs=1e-12)
    assert list(found.data["rows"]) == WAYS
    grown = np.prod(1 + np.array(expected))
    # The account begins at the close of the day before its first return.
    begun = DAYS[DAYS.get_loc(found.data["accounts"]["equal"].index[0]) - 1]
    years = (DAYS[-1] - begun).days / 365.25
    row = found.data["rows"]["equal"]
    assert found.data["per_year"] == pytest.approx(len(expected) / years)
    assert row["return"] == pytest.approx((grown ** (1 / years) - 1) * 100, rel=5e-3)
    assert row["moved"] == pytest.approx(paid / years * 100, rel=1e-3)
    alone = np.prod(1 + noise(2, 0.01)[begun + pd.Timedelta(days=1) :])
    assert found.data["singles"][1]["return"] == pytest.approx(
        (alone ** (1 / years) - 1) * 100, rel=0.02
    )
    for way in WAYS[1:]:
        gap = found.data["rows"][way]["sharpe"] - row["sharpe"]
        assert found.data["beside_equal"][way]["difference"] == pytest.approx(gap, abs=0.01)


def test_the_text_shows_the_weights_and_the_costs_of_the_data() -> None:
    found = mix_ideas(runs=three())
    lines = found.text.split("\n")
    for way, row in found.data["rows"].items():
        line = next(line for line in lines if line.startswith(f"{way}  "))
        assert line.endswith(f"  {row['moved']:.2f}%")
    for i in range(3):
        line = next(line for line in lines if line.startswith(f"{i + 1}  "))
        for way in WAYS[1:]:
            part = found.data["weights"][way].iloc[:, i] * 100
            assert part.min() < part.max()
            assert f"{part.iloc[-1]:.0f}% ({part.min():.0f}-{part.max():.0f})" in line


def test_a_range_wholly_below_zero_is_not_called_the_same_as_equal_parts() -> None:
    lame, good = noise(1, 0.003) - 0.0015, noise(2, 0.02) + 0.004
    found = mix_ideas(runs=[recorded(lame), recorded(good)])
    assert found.data["beside_equal"]["calm"]["high"] < 0
    assert "cannot be told apart" not in found.text


def test_other_returns_under_the_same_numbers_are_another_look(tmp_path, monkeypatch) -> None:
    first = mix_ideas(runs=three()).data["look_key"]
    monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(tmp_path / "other"))
    runs = [recorded(noise(seed)) for seed in (4, 5, 6)]
    assert mix_ideas(runs=runs).data["look_key"] != first


def test_two_ideas_on_the_same_run_are_that_idea_in_all_four_ways() -> None:
    run = recorded(noise(1))
    named("One", run)
    named("Two", run)
    found = mix_ideas()
    rows = found.data["rows"]
    for way in WAYS[1:]:
        assert rows[way] == pytest.approx(rows["equal"], abs=1e-9)
    assert found.data["days"].corr().iloc[0, 1] == pytest.approx(1)
    assert found.text.count("cannot be told apart from equal parts") == 3


def test_a_coin_beside_a_stock_keeps_its_weekend_returns() -> None:
    every_day = pd.date_range(DAYS[0], DAYS[-1])
    coin = noise(4, 0.01, every_day)
    found = mix_ideas(runs=[recorded(coin, "BTC/USD"), recorded(noise(1))])
    kept = found.data["days"].iloc[:, 0]
    assert len(kept) == len(DAYS)
    assert np.prod(1 + kept) == pytest.approx(np.prod(1 + coin))


def test_the_days_after_a_close_far_under_the_high_are_falling() -> None:
    close = pd.Series(100.0, index=DAYS)
    close.iloc[300:400] = 80.0
    keep_spy(close)
    found = mix_ideas(runs=three())
    fell = found.data["fell"]
    assert list(fell.index[fell.astype(bool)]) == list(DAYS[301:401])
    equal = found.data["accounts"]["equal"]
    expected = equal.loc[DAYS[301:401]].mean() * found.data["per_year"] * 100
    assert found.data["weather"]["equal"]["falling"] == pytest.approx(expected)
    assert "and 100 falling days" in found.text
    for way in WAYS:
        by_day = found.data["weather"][way]
        line = next(line for line in found.text.split("\n") if line.startswith(f"{way}  "))
        assert line.split()[-2:] == [f"{by_day['calm']:+.1f}%", f"{by_day['falling']:+.1f}%"]


def test_without_spy_the_calm_and_falling_days_are_left_out_by_name() -> None:
    text = mix_ideas(runs=three()).text
    assert "Calm and falling days are left out: SPY's bars cannot be read." in text


def test_later_returns_change_no_earlier_day() -> None:
    first = mix_ideas(runs=three()).data["accounts"]
    changed = [noise(seed, spread) for seed, spread in ((1, 0.005), (2, 0.01), (3, 0.02))]
    for one in changed:
        one.iloc[500:] *= -2
    second = mix_ideas(runs=[recorded(one) for one in changed]).data["accounts"]
    for way in WAYS:
        early = first[way][: DAYS[499]]
        assert len(early) > 400
        pd.testing.assert_series_equal(early, second[way][: DAYS[499]])


@pytest.mark.parametrize("case", ["one idea", "sixty days", "unknown run", "nothing"])
def test_too_little_is_one_sentence_and_no_row(case: str) -> None:
    if case == "one idea":
        named("Only", recorded(noise(1)))
        said = str(mix_ideas())
        assert said == f"{NEED} 1."
    elif case == "sixty days":
        runs = [recorded(noise(seed)[:60]) for seed in (1, 2)]
        said = str(mix_ideas(runs=runs))
        assert said == (
            "These ideas share 60 days, and no month begins after the first 60 of them, so there "
            "is no account to read."
        )
        assert str(mix_ideas(runs=[*runs, 99])).endswith(
            "Left out: run 99: There is no run 99. The newest run is 2."
        )
    elif case == "unknown run":
        said = str(mix_ideas(runs=[recorded(noise(1)), 99]))
        assert said == f"{NEED} 1. Left out: run 99: There is no run 99. The newest run is 1."
    else:
        said = str(mix_ideas())
        assert said == f"{NEED} 0."
    assert "\n" not in said
    assert "mix" not in {row["kind"] for row in read_rows()}


def test_the_row_and_the_same_look_again(without_repeat) -> None:
    runs = three()
    before = read_rows()
    texts = [str(mix_ideas(runs=order)) for order in (runs, runs, runs[::-1])]
    rows = read_rows()
    assert rows[:3] == before
    first, again, turned = rows[3:]
    fresh = "Recorded as run 4; it counts as 4 tries at MIX|1d (4 tries so far)."
    no_new = "The same look as run 4, so no new try (run 5; 4 tries so far)."
    assert texts[0].replace(fresh, no_new) == without_repeat(texts[1])
    assert first["look_key"] == again["look_key"] == turned["look_key"]
    assert (first["kind"], first["market"], first["variants"]) == ("mix", "MIX|1d", 4)
    assert len(first["variant_sharpes"]) == 4
    assert first["options"]["runs"] == runs
    assert first["options"]["paper"] is False
    found = mix_ideas(runs=runs)
    assert first["readings"] == {"sharpeRatio": found.data["rows"]["equal"]["sharpe"]}
    assert list(runs_frame([first])["k_mix"]) == [1.0]
    assert KIND_WORDS["mix"] == "Mix of ideas"
    mix_ideas(runs=runs, commission_pct=0.5)
    assert read_rows()[-1]["look_key"] != first["look_key"]


def test_the_words() -> None:
    keep_spy(pd.Series(np.linspace(100, 200, len(DAYS)), index=DAYS))
    runs = [*three(), recorded(noise(5), kind="walkforward")]
    text = mix_ideas(runs=runs).text
    for part in (
        "Moving money is charged as if each idea were fully invested, so this cost is on the high "
        "side.",
        "Equal parts need no estimate. The other three are worked out from past days only.",
        "An idea that is often out of the market looks calm, so the last three give it more money.",
        "The ideas were chosen after their tests were seen, so every row looks better than the "
        "future will.",
        "not after costs",
        "chosen on the same bars",
        "UTC days",
        "it counts as 4 tries at MIX|1d (4 tries so far)",
    ):
        assert part in text, part
    assert text.lower().count("survivors only") == 1
    assert not {*FORBIDDEN_WORDS, "best"} & set(
        re.findall(r"[a-z]+", text.lower().replace("its best settings", ""))
    )
    assert len(text) < 3000


def test_many_ideas_show_the_six_largest_and_stay_short() -> None:
    keep_spy(pd.Series(100.0, index=DAYS))
    for seed in range(1, 13):
        kind = "walkforward" if seed % 2 else "run"
        moves = noise(seed, 0.002 * (13 - seed))  # a later idea is calmer and gets more money
        if seed == 1:
            moves.iloc[:200] /= 100  # the calmest at first, and the wildest now
        named(f"{seed}. saved idea with a very long name", recorded(moves, kind=kind))
    for seed in range(5):
        named(f"A Setup Lab idea with a long name {seed}", recorded(noise(1), kind="setup_lab"))
    found = mix_ideas()
    assert "6 more ideas are not shown" in found.text
    assert re.findall(r"^\d+: (\d+)\. saved", found.text, re.MULTILINE) == [
        str(seed) for seed in range(7, 13)
    ]
    assert "Left out: " in found.text
    listed = found.text.count("keeps no daily returns.")
    assert f"Lines like these that are not shown: {5 - listed}." in found.text
    assert "Their commission is 0.10% a side." in found.text
    assert "7, 9, 11 and 3 not shown: These are the returns of its best settings" in found.text
    assert len(found.text) < 3000


def test_an_idea_that_stopped_moving_got_no_money() -> None:
    still = noise(6)
    still.iloc[300:] = 0.0
    found = mix_ideas(runs=[*three()[:2], recorded(still, "TLT")])
    assert (
        "run 4 did not move in the last 252 days, so it got no money in the last three "
        "ways." in found.text
    )


def test_paper_days_of_followed_ideas_can_be_mixed() -> None:
    days = pd.bdate_range("2026-01-05", periods=150)

    def lines(_rows):
        for seed, name in enumerate(("One", "Two"), start=1):
            start = {"type": "start", "follow": name, "idea": name, "name": name, "run": seed}
            market = {"symbol": "SPY", "kind": "run", "start": "2026-01-04"}
            yield {**start, **market, "options": {"commission_pct": 0.1}}
            for day, value in noise(seed, 0.01, days).items():
                line = {"type": "day", "follow": name, "day": f"{day:%Y-%m-%d}", "position": "long"}
                yield {**line, "return": float(value)}

    journal().add(lambda rows: list(lines(rows)))
    found = mix_ideas(paper=True)
    assert "One" in found.text
    (row,) = read_rows()
    assert (row["options"]["paper"], row["options"]["runs"]) == (True, [1, 2])
    assert str(mix_ideas(["One"], paper=True)).endswith("on paper, and here the number is 1.")


def test_a_rank_account_row_can_be_mixed() -> None:
    ranked = recorded(noise(7), kind="rank_account", market="PANEL:stock|1d", symbol="")
    found = mix_ideas(runs=[ranked, recorded(noise(1))])
    assert "PANEL:stock" in found.text
    paired = recorded(noise(2), kind="pair_trade", market="KO+PEP|1d")
    assert "2 ideas on 700 common days" in str(ideas_together(runs=[ranked, paired]))
    assert found.data["run_id"] == 3
    coins = [recorded(noise(8), kind="rank_account", market="PANEL:crypto|1d") for _ in range(2)]
    assert "Prices leave dividends out" not in mix_ideas(runs=coins).text
    funds = recorded(noise(9), kind="rank_account", market="PANEL:BTC/USD+GLD|1d")
    assert "Prices leave dividends out" in mix_ideas(runs=[funds, coins[0]]).text


def test_a_ledger_that_cannot_be_written_is_said(monkeypatch: pytest.MonkeyPatch) -> None:
    runs = three()

    def broken(values: dict) -> dict:
        raise LedgerError("x")

    monkeypatch.setattr(looks, "append_row", broken)
    text = str(mix_ideas(runs=runs))
    assert "Not recorded; not in the try count." in text
    assert "it counts as" not in text


def test_the_saved_ideas_can_be_chosen_by_name() -> None:
    for name, run in zip(("One", "Two", "Three"), three(), strict=True):
        named(name, run)
    found = mix_ideas(["Three", " One "])
    assert list(found.data["days"].columns) == ["One", "Three"]
    said = str(mix_ideas(["One", "Four"]))
    assert said == f"{NEED} 1. Left out: Four: no idea is saved as this."
    assert "not by both" in str(mix_ideas(["One"], runs=[1, 2]))


def test_only_a_look_that_stores_a_result_names_it_in_its_row() -> None:
    facts = {"symbol": "MIX", "bars_from": 0, "bars_to": 1, "bar_count": 2, "commission_pct": 0.1}
    facts |= {"commission_from": "default", "warmup": 0, "seed": 0, "notes": []}
    record("look", facts, 1, {}, "a")
    record("look", facts, 1, {}, "b", variant_sharpes=[0.5], result_sha256="c" * 64)
    without, stored = read_rows()
    assert without["variant_sharpes"] == [] and "result_sha256" not in without
    assert (stored["variant_sharpes"], stored["result_sha256"]) == ([0.5], "c" * 64)


@pytest.mark.parametrize("added", [False, True])
def test_a_mix_with_a_run_that_was_not_checked_keeps_that_in_the_list(added: bool) -> None:
    seen = ({"alphaLookaheadChecked": n, "alphaLookaheadFlags": 0} for n in (0, 8))
    one, two = (recorded(noise(n), readings=counts) for n, counts in enumerate(seen))
    text = str(add_to_mix(one, to=two) if added else mix_ideas(runs=[one, two]))
    assert "not checked for look-ahead" in text
    line = runs_table.tested_ideas().splitlines()[1]
    assert line.endswith(", one of its runs was not checked for look-ahead")
    assert runs_frame(read_rows())["lookahead"].tolist() == [-1, 0, -1]
