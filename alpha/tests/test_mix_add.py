"""One more idea beside the ideas held, through the one call, on recorded made-up returns."""

from __future__ import annotations

import re
from datetime import date

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.engine import looks
from alpha_terminal.engine.ledger import LedgerError, append_row, read_rows
from alpha_terminal.engine.run_store import store_result
from alpha_terminal.engine.runs_table import runs_frame
from alpha_terminal.home.bars import CleanBars, Pacer
from alpha_terminal.home.universe import Market
from alpha_terminal.ideas.mix import add_to_mix, mix_ideas
from alpha_terminal.ideas.saved import _store
from alpha_terminal.ideas.together import ideas_together
from alpha_terminal.reports.words import FORBIDDEN_WORDS
from alpha_terminal.research.bars_store import refresh
from alpha_terminal.setup_lab import SetupLabError
from alpha_terminal.terminal_api import TerminalApi

DAYS = pd.bdate_range("2021-01-04", periods=700)
LONG = pd.bdate_range("2016-01-04", periods=2500)
WAYS = ["equal", "calm", "even risk", "family"]


@pytest.fixture(autouse=True)
def state(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(tmp_path / "state"))


@pytest.fixture(autouse=True)
def no_terminal(monkeypatch: pytest.MonkeyPatch) -> None:
    def missing(symbol: str, **_: object) -> pd.DataFrame:
        raise SetupLabError(f"LSE sent no daily bars for {symbol}.")

    monkeypatch.setattr("alpha_terminal.research.correlations.load_bars", missing)


def noise(seed: int, spread: float = 0.01, days: pd.DatetimeIndex = DAYS) -> pd.Series:
    return pd.Series(np.random.default_rng(seed).normal(0.0005, spread, len(days)), index=days)


def recorded(returns: pd.Series, symbol: str = "SPY", pct: float = 0.1, kind: str = "run") -> int:
    stamps = returns.index.as_unit("s").asi8.tolist()
    result = store_result({"ts": stamps, "returns": returns.tolist()})
    row = {"kind": kind, "market": f"{symbol}|1d", "symbol": symbol, "result_sha256": result}
    return append_row({**row, "costs": {"on": pct > 0, "pct": pct}, "error": None})["run_index"]


def named(name: str, run: int) -> None:
    facts = dict.fromkeys(("why", "code"), "") | {"name": name, "run": run, "kind": "run"}
    _store({**facts, "symbol": "SPY", "timeframe": "1d", "saved_at": "2026-12-27T00:00:00+00:00"})


def keep_spy(close: pd.Series) -> None:
    frame = pd.DataFrame(dict.fromkeys(("open", "high", "low", "close"), close))
    known = {Market("SPY", "etf"): CleanBars(frame.assign(volume=1000.0), 0, {})}
    refresh(TerminalApi(), list(known), Pacer(), today=date(2026, 12, 8), known=known)


@pytest.mark.parametrize("way", WAYS)
def test_the_same_idea_again_adds_nothing(way: str) -> None:
    named("Held", recorded(noise(1)))
    found = add_to_mix(recorded(noise(1)), way=way)
    first = found.text.split("\n")[0]
    assert first == (
        "The ideas you have explain 100% of its daily moves. What is left: +0.0% a year, 95% range "
        "+0.0% to +0.0%. This idea repeats what you have. It adds nothing of its own."
    )
    without, with_it = found.data["accounts"].values()
    assert with_it.to_numpy() == pytest.approx(without.to_numpy(), abs=1e-9)
    gap = found.data["beside"]
    assert (gap["difference"], gap["low"], gap["high"]) == pytest.approx((0, 0, 0), abs=1e-9)
    # Equal parts read no past days.
    assert ("from the 252 days before" in found.text) == (way != "equal")
    assert found.data["bets"] == pytest.approx((1, 1))
    assert (
        "Your 1 idea behaves like about 1.0 separate bets; with this one, like about 1.0."
        in found.text
    )


def test_an_unrelated_idea_is_one_more_bet() -> None:
    for seed in (1, 2):
        named(f"Held {seed}", recorded(noise(seed, days=LONG)))
    new = recorded(noise(3, days=LONG), "BTC/USD")
    found = add_to_mix(new)
    assert found.data["own"]["explained"] < 0.05
    before, after = found.data["bets"]
    assert before == pytest.approx(2, abs=0.1)
    assert after > 2.8
    assert f"Your 2 ideas behave like about {before:.1f} separate bets" in found.text
    assert after == ideas_together(runs=[1, 2, new]).data["bets"]


def test_the_two_accounts_are_those_of_mix_ideas() -> None:
    runs = [recorded(noise(seed, 0.005 * seed)) for seed in (1, 2, 3)]
    for way in WAYS:
        found = add_to_mix(3, to=[1, 2], way=way).data
        without, with_it = mix_ideas(runs=runs[:2]).data, mix_ideas(runs=runs).data
        for name, other in (("without it", without), ("with it", with_it)):
            assert found["rows"][name] == pytest.approx(other["rows"][way])
        assert found["weights"].iloc[-1, -1] == with_it["weights"][way].iloc[-1, 2]
        gap = with_it["rows"][way]["sharpe"] - without["rows"][way]["sharpe"]
        assert found["beside"]["difference"] == pytest.approx(gap, abs=0.01)


def test_an_own_gain_is_not_called_the_same_as_nothing() -> None:
    own = noise(3, days=LONG)
    own += 0.002 - own.mean()
    recorded(noise(1, days=LONG))
    first = str(add_to_mix(recorded(own), to=1)).split("\n")[0]
    assert float(re.search(r"What is left: \+([\d.]+)% a year", first)[1]) == pytest.approx(
        50, abs=3
    )
    assert "cannot be told apart" not in first
    level = str(add_to_mix(recorded(own - own.mean()), to=1)).split("\n")[0]
    assert level.endswith("This cannot be told apart from nothing.")


@pytest.mark.parametrize("way", WAYS)
def test_later_days_change_no_earlier_day_of_either_account(way: str) -> None:
    changed = [noise(seed) for seed in (1, 2, 3)]
    for one in changed:
        one.iloc[500:] *= -2
    for one in [*(noise(seed) for seed in (1, 2, 3)), *changed]:
        recorded(one)
    first = add_to_mix(3, to=[1, 2], way=way).data["accounts"]
    second = add_to_mix(6, to=[4, 5], way=way).data["accounts"]
    for name in ("without it", "with it"):
        early = first[name][: DAYS[499]]
        assert len(early) > 400
        pd.testing.assert_series_equal(early, second[name][: DAYS[499]])
        assert not first[name].equals(second[name])


def test_an_idea_that_is_already_held_is_taken_out_first() -> None:
    old, new = recorded(noise(1)), recorded(noise(2))
    said = f"Run {new} is already one of these ideas, so it was taken out of them first."
    found = add_to_mix(new, to=[old, new])
    assert said in found.text
    assert read_rows()[-1]["options"]["to"] == [old]
    named("Old", old)
    named("New", new)
    by_name = add_to_mix("New")
    assert said in by_name.text
    assert [idea.name for idea in by_name.data["ideas"]] == ["Old", "New"]
    assert add_to_mix(new, to=["Old", old]).data["days"].shape[1] == 2
    assert said not in str(add_to_mix(new, to="Old"))


def test_too_little_is_one_sentence_and_no_row() -> None:
    new, short = recorded(noise(1)), recorded(noise(2)[:41])
    recorded(noise(3)[:62])
    lab = recorded(noise(4), kind="setup_lab")
    apart = recorded(noise(5, days=pd.bdate_range("2010-01-04", periods=100)))
    for found, said in (
        (add_to_mix(new), "There is no other idea to set it beside."),
        (add_to_mix(new, to=[]), "There is no other idea to set it beside."),
        (add_to_mix(new, to=[new]), "There is no other idea to set it beside."),
        (add_to_mix("Gone", to=[new]), "No idea is saved as Gone."),
        (add_to_mix(99, to=[new, short]), "There is no run 99."),
        (add_to_mix(lab, to=[new, short]), "keeps no daily returns."),
        (add_to_mix(new, to=[lab]), "keeps no daily returns."),
        (add_to_mix(new, to=["Gone"]), "Left out: Gone: no idea is saved as this."),
        (add_to_mix(new, to=short), "Too few common days (41), or the idea never traded."),
        (add_to_mix(new, to=apart), "Too few common days (0 or 1), or the idea never traded."),
        (add_to_mix(new, to=3), "These ideas share 62 days, and no month begins after"),
        (add_to_mix(new, to=short, way="best"), "equal, calm, even risk, family"),
    ):
        assert said in found.text
        assert "\n" not in found.text
    assert "mix" not in {row["kind"] for row in read_rows()}


def test_an_idea_that_never_traded_gets_the_sentence_and_the_accounts() -> None:
    recorded(noise(1))
    found = add_to_mix(recorded(noise(2) * 0), to=1, way="calm")
    assert found.text.startswith("Too few common days (700), or the idea never traded.")
    assert "gets no money" in found.text
    assert "each old idea gets less money" not in found.text


@pytest.mark.parametrize("way", WAYS)
def test_less_money_for_each_old_idea_is_said_only_when_it_is_so(way: str) -> None:
    for one in (noise(1), noise(2), noise(2) * 1.5 + noise(3, 0.001)):
        recorded(one)
    alone = mix_ideas(runs=[1, 2]).data["weights"][way].iloc[-1].to_numpy()
    found = add_to_mix(3, to=[1, 2], way=way)
    beside = found.data["weights"].iloc[-1].to_numpy()[:-1]
    # Two ideas that move together share one family's money, so the other old idea gets more.
    assert (beside[0] > alone[0] + 0.05) == (way == "family")
    assert beside.sum() < alone.sum()
    each = "With it, each old idea gets less money: the account stays the same size."
    together = "With it, the old ideas together get less money: the account stays the same size."
    assert (each in found.text) == bool((beside < alone).all())
    assert (together in found.text) == (way == "family")


def test_the_one_row_and_the_same_look_again() -> None:
    for seed in (1, 2, 3):
        recorded(noise(seed), pct=0.1 * (seed - 1))
    before = read_rows()
    found = add_to_mix(3, to=[1, 2], way="calm")
    add_to_mix(3, to=[2, 1], way="calm")
    add_to_mix(3, to=[1, 2])
    add_to_mix(1, to=[2, 3], way="calm")
    add_to_mix(3, to=[1, 2], way="calm", commission_pct=0)
    rows = read_rows()
    assert rows[:3] == before
    first, again, *others = rows[3:]
    assert first["look_key"] == again["look_key"]
    assert len({row["look_key"] for row in (first, *others)}) == 4
    assert (first["kind"], first["market"], first["variants"]) == ("mix", "MIX|1d", 1)
    options = first["options"]
    assert (options["added"], options["to"], options["way"]) == (3, [1, 2], "calm")
    assert options["commission_pct"] == first["costs"]["pct"] == found.data["commission_pct"]
    account = found.data["accounts"]["with it"]
    assert first["variant_sharpes"] == pytest.approx([account.mean() / account.std()])
    assert first["readings"] == {"sharpeRatio": found.data["rows"]["with it"]["sharpe"]}
    assert list(runs_frame([first])["k_mix"]) == [1.0]
    assert "Recorded as run 4; it counts as 1 try at MIX|1d (1 try so far)." in found.text


def test_a_ledger_that_cannot_be_written_is_said(monkeypatch: pytest.MonkeyPatch) -> None:
    recorded(noise(1))
    new = recorded(noise(2))

    def broken(values: dict) -> dict:
        raise LedgerError("x")

    monkeypatch.setattr(looks, "append_row", broken)
    text = str(add_to_mix(new, to=1))
    assert "Not recorded; not in the try count." in text
    assert "it counts as" not in text


def test_the_words_stay_short_with_many_ideas() -> None:
    keep_spy(pd.Series(np.linspace(100, 200, len(DAYS)), index=DAYS))
    for seed in range(1, 13):
        kind = "walkforward" if seed % 2 else "run"
        named(f"{seed}. saved idea with a very long name", recorded(noise(seed), kind=kind))
    for seed in range(5):
        named(f"A Setup Lab idea with a long name {seed}", recorded(noise(1), kind="setup_lab"))
    new = recorded(noise(20), pct=0)
    text = str(add_to_mix(new))
    for part in (
        "With it, each old idea gets less money: the account stays the same size.",
        "This looks back. The new idea was chosen after its test was seen, so its part looks "
        "better than it will be.",
        "Its place now: 8% of the account",
        f"13: run {new}, SPY, commission 0, not after costs",
        "calm days",
        "UTC days",
        "more ideas are not shown. Their commission is 0.10% a side.",
        "Left out: ",
    ):
        assert part in text, part
    assert text.lower().count("survivors only") == 1
    words = set(re.findall(r"[a-z]+", text.lower().replace("its best settings", "")))
    assert not {*FORBIDDEN_WORDS, "best", "should"} & words
    assert len(text) < 2500
