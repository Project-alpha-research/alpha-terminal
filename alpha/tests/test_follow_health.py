"""`health`: the four lines on ideas whose trouble is planted.

An idea is saved after a run through the app and followed; then days come from a source that sends
the bars up to its clock. The maths of the limits is tested in `test_engine_watch.py`,
the days that are missing in `test_follow_health_missing.py`.
"""

from __future__ import annotations

import math
import re
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from alpha_terminal import journal as journal_file
from alpha_terminal.engine import clean
from alpha_terminal.engine.ledger import ledger_path, read_rows
from alpha_terminal.engine.recorded import SURVIVORS
from alpha_terminal.engine.run_series import equity_by_bar
from alpha_terminal.engine.run_store import load_result
from alpha_terminal.follow import follow, update_follows
from alpha_terminal.follow.book import journal
from alpha_terminal.follow.losing import followed_run
from alpha_terminal.follow.show import usual_range
from alpha_terminal.follow_health import _block, _costs_by_bar, health
from alpha_terminal.ideas.saved import save_idea
from alpha_terminal.launcher import build_app
from alpha_terminal.markets.bars import JUMP_WORDS, Pacer
from alpha_terminal.reports.words import FORBIDDEN_WORDS
from alpha_terminal.terminal_api import TerminalApi
from fastapi.testclient import TestClient
from paper_steps import Steps

NAME = "Half the time"
NAMES = ("data", "costs and fills", "exposure and market", "result")
# In the market for 5 of each 10 bars, whatever the last bar is.
HALF = """n = len(df)
trades = [{"entry_i": i, "exit_i": min(i + 5, n - 1)} for i in range(1, n - 1, 10)]"""


class Market:
    """The `lse` provider with a clock: `before` bars are complete when the follow begins."""

    name = "lse"

    def __init__(self, before: int, *, symbol: str = "BTC/USD", days: int = 400) -> None:
        self.symbol, self.before = symbol, before
        make = pd.date_range if "/" in symbol else pd.bdate_range
        self.days = make("2020-01-01", periods=before + days)
        self.moves = np.random.default_rng(11).normal(0.0005, 0.01, before + days)
        self.factor = np.ones(before + days)  # closes that the source changed later
        self.gap = np.ones(before + days)  # each open over the close before
        self.today = before  # the bar that is not complete yet
        self.at: datetime | None = None  # a clock set by the test
        self.gone: list[int] = []  # bars that the source does not send

    @property
    def bars(self) -> pd.DataFrame:
        close = 100 * np.cumprod(1 + self.moves)
        opened = np.r_[100.0, close[:-1]] * self.gap
        close = close * self.factor
        return pd.DataFrame(
            {
                "ts": self.days.as_unit("s").asi8,
                "open": opened,
                "high": np.maximum(opened, close) * 1.001,
                "low": np.minimum(opened, close) * 0.999,
                "close": close,
                "volume": 1000.0,
            }
        )

    def configured(self) -> bool:
        return True

    def candles(self, symbol: str, timeframe: str, **kwargs: object) -> pd.DataFrame:
        sent = self.bars.iloc[: self.today + 1]
        return sent[~sent.index.isin(self.gone)].reset_index(drop=True)

    def now(self) -> datetime:
        found = self.at or self.days[self.today].to_pydatetime().replace(hour=12)
        return found.replace(tzinfo=UTC)

    def day(self, number: int) -> str:
        """The date of paper day `number`; 0 is the day the follow began."""
        return f"{self.days[self.before - 1 + number]:%Y-%m-%d}"


class Desk:
    """One followed idea on one market."""

    def __init__(
        self, market: Market, monkeypatch: pytest.MonkeyPatch, script: str = HALF, **options: float
    ) -> None:
        self.market = market
        kind = "crypto" if "/" in market.symbol else "etf"
        monkeypatch.setattr(clean, "clock", market.now)
        monkeypatch.setattr(clean, "lookup", lambda symbol: kind)
        monkeypatch.setattr(journal_file, "datetime", SimpleNamespace(now=lambda _tz: market.now()))
        app = build_app()
        app.state.registry.register(market)
        client = TestClient(app, base_url="http://127.0.0.1")
        self.api = TerminalApi(client=client)
        body = {
            "provider": "lse",
            "symbol": market.symbol,
            "timeframe": "1d",
            "script": script,
            "options": options,
        }
        client.post("/api/backtest", json=body)
        save_idea(NAME, run=read_rows()[-1]["run_index"], api=self.api)
        assert "is followed on paper after" in follow(NAME, api=self.api)

    def come(self, count: int) -> None:
        self.market.today += count
        pacer = Pacer(clock=lambda: 0.0, sleep=lambda _s: None)
        said = update_follows(self.api, pacer)
        assert said[0].startswith(f'Follow of "{NAME}": {count} new day'), said

    def text(self) -> str:
        return str(health(NAME, api=self.api))


@pytest.fixture(autouse=True)
def _own_state(state: Path) -> None:
    """Each test has its own journal and ledger."""


def rows(kind: str) -> list[dict]:
    return [row for row in journal().read()[0] if row["type"] == kind]


def paper_return() -> float:
    return math.prod(1 + row["return"] for row in rows("day")) - 1


def note_an_error() -> None:
    line = {"type": "error", "follow": rows("start")[0]["follow"], "error": "no"}
    journal().add(lambda _rows: [line])


def four(text: str) -> dict[str, str]:
    """What each of the four lines begins with, by its name, in the order printed."""
    found = re.findall(
        rf"^(Unknown|Unknown since [\d-]+|Unusual since [\d-]+|"
        rf"Unusual in an earlier watch, since [\d-]+|Nothing unusual): "
        rf"({'|'.join(NAMES)})\. ",
        text,
        re.MULTILINE,
    )
    assert tuple(name for _, name in found) == NAMES, text
    return {name: word for word, name in found}


def since(word: str) -> str:
    assert word.startswith("Unusual since "), word
    return word.removeprefix("Unusual since ")


def line_of(text: str, name: str) -> str:
    return next(line for line in text.split("\n") if f": {name}. " in line)


def losing(monkeypatch: pytest.MonkeyPatch, first: int, last: int) -> Desk:
    """A follow whose market falls 0.9% a day, usual in size, from paper day `first` to `last`."""
    market = Market(600, days=520)
    market.moves[599 + first : 600 + last] = -0.009
    return Desk(market, monkeypatch)


def test_unchanged_days_are_four_quiet_lines(monkeypatch: pytest.MonkeyPatch) -> None:
    desk = Desk(Market(600), monkeypatch)
    desk.come(60)
    text = desk.text()
    assert set(four(text).values()) == {"Nothing unusual"}
    assert (
        f"followed since {desk.market.day(0)}, commission 0.10% a side. Day 60 of watch 1." in text
    )
    assert "Days in the market: 50% (test 50%)." in text
    low, high = usual_range(load_result(rows("start")[0]["result_sha256"])["returns"], 60)
    assert (
        f"Paper return so far {paper_return():+.1%}. Stretches of 60 days from the test gave "
        f"{low:+.1%} to {high:+.1%} (5th to 95th percentile)."
    ) in text
    # Each trade pays 0.1% of the account on each side; its entry is the close before.
    assert "Commission a trade, of the account: 0.20% (test 0.20%)." in text
    assert "Entry price from the close before: 0.00% (test 0.00%)." in text
    assert "About 5 in 100 ideas that did not change reach at least one of them" in text
    assert "nearer 10 in 100" in text and "about 1 of 3 watches" in text
    assert "Each watch of" not in text  # there is one
    assert text.endswith(f"{SURVIVORS}\nPaper only. Nothing was stopped or changed.")
    words = set(re.findall(r"[a-z]+", text.casefold()))
    assert not words & {*FORBIDDEN_WORDS, "healthy", "sick", "safe", "broken"}
    assert len(text) < 2500


def test_a_wilder_market_is_named_after_it_began_and_later_days_do_not_move_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    market = Market(600)
    market.moves[599 + 20 :] *= 4
    desk = Desk(market, monkeypatch)
    desk.come(45)
    text = desk.text()
    words = four(text)
    found = since(words["exposure and market"])
    assert found >= market.day(20)
    assert "Larger daily moves of the market than in the test." in text
    assert words["data"] == "Nothing unusual"
    level = health(NAME, api=desk.api).data["limits"].level
    desk.come(10)
    assert since(four(desk.text())["exposure and market"]) == found
    assert health(NAME, api=desk.api).data["limits"].level == pytest.approx(level, rel=1e-9)


def test_an_idea_that_was_always_in_the_market_and_leaves_it_is_named(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # In on every bar of the test, so the share of days never varied and has no limit of its own.
    script = """n = len(df)
trades = [{"entry_i": 0, "exit_i": min(n - 1, 630)}]"""
    desk = Desk(Market(600), monkeypatch, script)
    desk.come(30)
    assert four(desk.text())["exposure and market"] == "Nothing unusual"
    desk.come(5)
    text = desk.text()
    # Bar 629 is paper day 30; the trade leaves at the open of bar 630.
    assert since(four(text)["exposure and market"]) == desk.market.day(31)
    assert "Fewer days in the market than in the test." in text


def test_an_idea_that_loses_each_day_is_named_in_the_result_line(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    market = Market(600)
    market.moves[599 + 5 : 599 + 110] = -0.009  # usual in size, always down
    desk = Desk(market, monkeypatch)
    desk.come(100)
    text = desk.text()
    assert since(four(text)["result"]) > market.day(5)
    assert "The result lies below the test's average." in text
    assert four(text)["costs and fills"] == four(text)["data"] == "Nothing unusual"


def test_a_past_close_that_the_source_changed_is_named_in_the_data_line_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    market = Market(600)
    desk = Desk(market, monkeypatch)
    desk.come(30)
    side = {row["day"]: row["position"] for row in rows("day")}
    held = next(
        k for k in range(12, 25) if side[market.day(k)] == side[market.day(k - 1)] == "long"
    )
    market.factor[599 + held] = 1.004
    desk.come(1)
    assert rows("changed")
    words = four(desk.text())
    # Named from the day the change was seen, not from the day that was changed.
    assert since(words.pop("data")) == f"{market.days[market.today]:%Y-%m-%d}"
    assert set(words.values()) == {"Nothing unusual"}
    assert f"newest {max(row['day'] for row in rows('changed'))}." in desk.text()


def test_a_jump_and_an_error_are_named_in_the_data_line(monkeypatch: pytest.MonkeyPatch) -> None:
    market = Market(40)
    market.moves[39 + 8] = 0.62
    desk = Desk(market, monkeypatch)
    desk.come(22)
    text = desk.text()
    assert since(four(text)["data"]) == market.day(8)
    assert f"1 one-day move {JUMP_WORDS} (largest +62% on {market.day(8)})" in text
    note_an_error()
    noted = f"{market.days[market.today]:%Y-%m-%d}"
    assert f"Scans that ended with an error: 1, newest {noted}." in desk.text()


def test_the_text_stays_short_when_everything_is_said(monkeypatch: pytest.MonkeyPatch) -> None:
    market = Market(600)
    market.moves[599 + 5 :] *= 5
    market.moves[599 + 5 : 599 + 40] = -0.05
    market.moves[599 + 41] = 0.9
    desk = Desk(market, monkeypatch, HALF.replace("i + 5", "i + (9 if i > 600 else 5)"))
    desk.come(60)
    market.factor[599 + 56] = 1.05
    desk.come(1)
    note_an_error()
    market.at = datetime.fromisoformat(market.day(66)) + timedelta(hours=12)
    text = desk.text()
    assert set(four(text).values()) == {f"Unknown since {market.day(62)}"}
    assert text.count(": unusual since ") == 3  # all but the costs
    for said in (
        "another value now",
        "ended with an error",
        "one-day move over 50%",
        "More days in the market",
        "larger daily moves",
        "The result lies below",
    ):
        assert said in text, said
    assert len(text) < 2500, len(text)


def test_a_commission_of_0_is_stated_and_its_costs_have_no_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    desk = Desk(Market(300), monkeypatch, commission_pct=0)
    desk.come(25)
    text = desk.text()
    assert "commission 0, not after costs. Day 25 of watch 1." in text
    words = four(text)
    assert words.pop("costs and fills") == "Unknown"
    assert "No limit: this did not vary in the test." in text
    assert set(words.values()) == {"Nothing unusual"}


def test_a_short_test_has_figures_and_no_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    desk = Desk(Market(200), monkeypatch)
    desk.come(12)
    text = desk.text()
    words = four(text)
    assert words.pop("data") == "Nothing unusual"
    assert set(words.values()) == {"Unknown"}
    assert text.count(" No limit: the test has too few bars.\n") == 3
    assert "These limits are" not in text
    assert "\nOnly 12 days are followed. That says little.\n" in text


def test_day_251_is_day_1_of_watch_2(monkeypatch: pytest.MonkeyPatch) -> None:
    desk = Desk(Market(30), monkeypatch)
    desk.come(250)
    assert "Day 250 of watch 1." in desk.text()
    desk.come(1)
    assert "Day 1 of watch 2." in desk.text()


# --- a watch after the first one -----------------------------------------------------------------


def test_a_finding_of_an_earlier_watch_stays_in_sight(monkeypatch: pytest.MonkeyPatch) -> None:
    desk = losing(monkeypatch, 60, 250)
    desk.come(250)
    found = since(four(desk.text())["result"])
    assert desk.market.day(60) < found < desk.market.day(250)
    for more in (1, 49):  # day 251 and day 300
        desk.come(more)
        text = desk.text()
        assert four(text)["result"] == f"Unusual in an earlier watch, since {found}"
        assert line_of(text, "result").startswith(
            f"Unusual in an earlier watch, since {found}: result. The result lies below the "
            f"test's average. The present watch began at 0 on {desk.market.day(251)} and has "
            "reached no limit so far. Paper return so far "
        )
        assert "Nothing unusual: result" not in text
        assert len(text) < 2500
    desk.come(201)  # day 501, after a whole watch without a finding
    text = desk.text()
    assert "Day 1 of watch 3." in text
    assert four(text)["result"] == f"Unusual in an earlier watch, since {found}"
    assert f"The present watch began at 0 on {desk.market.day(501)} and has" in text
    assert "so over 3 watches about 14 in 100 unchanged ideas had an alarm at least once." in text


def test_a_finding_of_the_present_watch_stands_before_an_earlier_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    desk = losing(monkeypatch, 60, 400)
    desk.come(400)
    text = desk.text()
    assert since(four(text)["result"]) > desk.market.day(250)
    assert "in an earlier watch, since" not in line_of(text, "result")


def test_a_second_watch_without_any_finding_is_quiet(monkeypatch: pytest.MonkeyPatch) -> None:
    desk = Desk(Market(600), monkeypatch)
    desk.come(251)
    text = desk.text()
    assert set(four(text).values()) == {"Nothing unusual"}
    assert "Day 1 of watch 2." in text
    assert (
        "Each watch of 250 days has its own 5 in 100, so over 2 watches about 10 in 100 unchanged "
        "ideas had an alarm at least once."
    ) in text


def test_a_measure_without_a_limit_keeps_its_earlier_finding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # In on every bar of the test, out from paper day 200 to 250, in again from day 251 on.
    script = """n = len(df)
trades = [{"entry_i": 0, "exit_i": min(n - 1, 799)}]
if n > 851:
    trades.append({"entry_i": 850, "exit_i": n - 1})"""
    market = Market(600)
    market.moves[600:] *= 0.8  # so that the size of the moves is no finding of its own
    desk = Desk(market, monkeypatch, script)
    desk.come(250)
    found = since(four(desk.text())["exposure and market"])
    assert found == desk.market.day(200)
    desk.come(1)
    line = line_of(desk.text(), "exposure and market")
    assert line.startswith(
        f"Unusual in an earlier watch, since {found}: exposure and market. Fewer days in the "
        "market than in the test. The present watch began at 0 on "
    )
    assert "No limit" not in line


def test_an_earlier_finding_is_named_behind_the_missing_days(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    desk = losing(monkeypatch, 60, 250)
    desk.come(251)
    found = four(desk.text())["result"].removeprefix("Unusual in an earlier watch, since ")
    market = desk.market
    market.at = datetime.fromisoformat(market.day(253)) + timedelta(hours=12)
    assert line_of(desk.text(), "result").startswith(
        f"Unknown since {market.day(252)}: result. Up to {market.day(251)}: unusual in an earlier "
        f"watch, since {found}. The result lies below the test's average. The present watch began "
    )


def test_the_text_stays_short_when_an_earlier_watch_found_everything(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    market = Market(600)
    market.moves[599 + 5 : 599 + 250] *= 5
    market.moves[599 + 5 : 599 + 40] = -0.05
    market.moves[599 + 41] = 0.9
    script = """n = len(df)
def held(i):
    return 9 if 600 < i < 700 else 1 if 700 < i < 840 else 5
trades = [{"entry_i": i, "exit_i": min(i + held(i), n - 1)} for i in range(1, n - 1, 10)]
trades += [{"entry_i": i, "exit_i": i + 1} for i in range(708, 840, 2) if i % 10 > 2 and i < n - 1]
"""
    desk = Desk(market, monkeypatch, script)
    market.gone = list(range(720, 729))
    market.today += len(market.gone)
    desk.come(251)
    market.factor[599 + 244] = 1.05  # inside the trade of bar 841
    desk.come(1)
    note_an_error()
    market.at = datetime.fromisoformat(market.day(270)) + timedelta(hours=12)
    text = desk.text()
    assert text.count("unusual in an earlier watch, since ") == 3
    for said in (
        "another value now",
        "ended with an error",
        "one-day move",
        "larger daily moves",
        "and 4 more",
    ):
        assert said in text, said
    assert "Each watch of 250 days" in text
    assert "About 5 in 100 ideas that did not change" in text
    assert len(text) < 2500, len(text)


def test_no_followed_idea_an_unknown_name_and_no_day_are_one_sentence_each(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert str(health("x", api=TerminalApi())).startswith("No idea is followed yet.")
    desk = Desk(Market(40), monkeypatch)
    assert str(health("x", api=desk.api)) == (
        f'There is no followed idea "x"; the ideas followed now: "{NAME}".'
    )
    assert desk.text() == (
        f'"{NAME}" has no paper day yet. The first paper day is the next completed day.'
    )


def test_the_cost_of_a_bar_is_the_commission_of_its_orders(monkeypatch: pytest.MonkeyPatch) -> None:
    desk = Desk(Market(40), monkeypatch)
    rec = followed_run(NAME, desk.api).rec
    paid, account = _costs_by_bar(rec), equity_by_bar(rec)
    entry = rec.result["trades"][1]
    # The whole account goes in, so a side pays 0.1% of the account of the bar before.
    before = int(entry["entry_ts"]) - 86_400
    worked = 0.001 * entry["entry_price"] * entry["qty"] / account[before]
    assert paid[entry["entry_ts"]] == pytest.approx(worked)
    assert worked == pytest.approx(0.001, rel=0.01)
    assert int((paid > 0).sum()) == 2 * len(rec.result["trades"])


def test_the_paper_return_is_the_journals_when_the_source_changed_a_day_since(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    desk = Desk(Market(40), monkeypatch)
    desk.come(23)
    assert rows("day")[-1]["position"] == "long"
    desk.market.factor[desk.market.today - 1] = 1.3  # the newest close, before the next scan
    assert f"Paper return so far {paper_return():+.1%}." in desk.text()


def test_the_days_are_those_of_the_paper_account(monkeypatch: pytest.MonkeyPatch) -> None:
    # An odd count begins at 100 too, so that the short of C is worth 100 when the follow begins.
    steps = Steps(monkeypatch, before=601, wobble=1.0)
    steps.follow("A", "B", "C")
    steps.each_day()
    found = {name: health(name, api=steps.api) for name in "ABC"}
    made = {name: one.data["days"]["ret"] for name, one in found.items()}
    assert made["A"].tolist() == made["B"].tolist() == [0.0] * 12
    assert (1 + made["C"]).prod() == pytest.approx(1.1)
    assert "Paper return so far +0.0%." in str(found["B"])
    assert "below the test's average" not in str(found["B"])
    # The rerun still gives the days in the market.
    assert "Days in the market: 25% (test 0%)." in str(found["B"])


def test_the_block_of_the_limits_ends_at_the_start(monkeypatch: pytest.MonkeyPatch) -> None:
    # Eight trades of 60 bars, and one that is open for 38 bars when the follow begins.
    script = HALF.replace("i + 5", "i + 60").replace("1, 10)", "1, 70)")
    desk = Desk(Market(600), monkeypatch, script)
    worked = 2 * (8 * 60 + 38) / 9
    assert _block(followed_run(NAME, desk.api), 599) == pytest.approx(worked)
    desk.come(15)
    paper = followed_run(NAME, desk.api)
    assert _block(paper, 599) == pytest.approx(worked)
    assert _block(paper, 200) == 50  # at most a quarter of the bars of the test


def test_the_block_is_never_under_20_bars(monkeypatch: pytest.MonkeyPatch) -> None:
    desk = Desk(Market(600), monkeypatch)
    assert _block(followed_run(NAME, desk.api), 599) == 20  # trades of 5 bars


def test_the_distance_of_an_entry_from_the_close_before_it(monkeypatch: pytest.MonkeyPatch) -> None:
    market = Market(40)
    market.gap[: market.before] = 1.01  # in the test each day opens 1% above the close before
    market.gap[market.before :] = 0.98
    desk = Desk(market, monkeypatch)
    desk.come(20)
    assert "Entry price from the close before: 2.00% (test 1.00%)." in desk.text()


def test_nothing_is_written(monkeypatch: pytest.MonkeyPatch) -> None:
    desk = Desk(Market(300), monkeypatch)
    desk.come(25)
    before = journal().path.read_bytes(), ledger_path().read_bytes()
    assert desk.text() == desk.text()
    assert (journal().path.read_bytes(), ledger_path().read_bytes()) == before


def test_a_damaged_journal_line_is_named_and_the_text_stays_short(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    desk = Desk(Market(40), monkeypatch)
    desk.come(25)
    path = journal().path
    lines = path.read_bytes().split(b"\n")
    path.write_bytes(b"\n".join([*lines[:3], lines[3].replace(b"return", b"retorn"), *lines[4:]]))
    assert "Line 4 of the follow journal" in desk.text()
    cut_short = [line.replace(b"return", b"retorn") for line in lines[2:24]]
    path.write_bytes(b"\n".join([*lines[:2], *cut_short, *lines[24:]]))
    text = desk.text()
    assert "Lines of the journal with a problem, not shown: " in text
    assert len(text) < 2500
    assert text.endswith("Paper only. Nothing was stopped or changed.")


def test_it_loads_no_module_that_talks_to_a_broker() -> None:
    code = (
        "import sys, alpha_terminal.follow_health\n"
        "print([m for m in sys.modules if 'broker' in m or 'brueconnect' in m])"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert done.stdout.strip() == "[]"
