"""The followed ideas as the table Home draws: `write_follows_table`, read back from the library.

The journal lines are written by hand, so every expected figure is worked out from them.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from alpha_terminal.engine.run_store import store_result
from alpha_terminal.follow import unfollow
from alpha_terminal.follow.book import journal
from alpha_terminal.follow.table import write_follows_table
from alpha_terminal.launcher import build_app
from alpha_terminal.terminal_api import TerminalApi
from fastapi.testclient import TestClient


@pytest.fixture
def api(state: Path) -> TerminalApi:
    return TerminalApi(client=TestClient(build_app(), base_url="http://127.0.0.1"))


def start(
    number: str, name: str, symbol: str, *, pct: float = 0.1, result: str = "", **more: object
) -> None:
    plan = {"follow": number, "name": name, "symbol": symbol, "result_sha256": result}
    line = {"type": "start", **plan, "options": {"commission_pct": pct}, "start": "2026-12-01"}
    line |= more
    journal().add(lambda _rows: [line])


def seen(number: str, day: str, position: str, value: float) -> None:
    line = {"type": "day", "follow": number, "day": day, "position": position, "return": value}
    journal().add(lambda _rows: [line])


def rows_of(api: TerminalApi) -> list[dict]:
    write_follows_table(api)
    return api.get("/api/data/alpha_follows/rows")["rows"]


def test_ideas_with_a_position_come_first_with_their_figures(api: TerminalApi) -> None:
    # Each bar of the backtest made 1%, so two days made 1.01 * 1.01 - 1 = 2.01% on every path.
    steady = store_result({"returns": [0.01] * 50})
    start("a", "Gap fade", "AAPL", result=steady)
    start("b", "New one", "SPY")
    start("c", "Turn of the month", "BTC/USD", pct=0, result=steady)
    start("d", "Fades a rise", "AAPL")
    seen("a", "2026-12-02", "none", 0.0)
    seen("c", "2026-12-02", "none", 0.1)
    seen("c", "2026-12-03", "long", -0.2)
    seen("d", "2026-12-02", "short", 0.0)
    month, fades, gap, new = rows_of(api)

    assert month["n_1_turn_of_the_month"] == 1 and month["m_btc_usd"] == 1
    assert (month["position"], month["days"], month["last"]) == (1, 2, 20261203)
    assert month["paper_pct"] == pytest.approx(-12.0)  # 1.1 * 0.8 = 0.88
    assert (month["low_pct"], month["high_pct"]) == pytest.approx((2.01, 2.01))
    assert month["costs_on"] == 0

    assert fades["n_2_fades_a_rise"] == 1 and fades["position"] == -1
    assert fades["low_pct"] is None  # it has no stored result
    assert fades["costs_on"] == 1
    assert gap["n_3_gap_fade"] == 1 and gap["position"] == 0
    assert gap["m_aapl"] == fades["m_aapl"] == 1
    assert new["n_4_new_one"] == 1 and new["position"] is None and new["days"] == 0


def test_a_day_that_reads_differently_later_gives_the_newest_position(api: TerminalApi) -> None:
    start("a", "Gap fade", "AAPL")
    start("b", "Turn of the month", "SPY")
    seen("a", "2026-12-02", "long", 0.01)
    seen("b", "2026-12-02", "long", 0.01)
    was, now = {"position": "long", "return": 0.01}, {"position": "no bar", "return": 0.0}
    line = {"type": "changed", "follow": "a", "day": "2026-12-02", "was": was, "now": now}
    journal().add(lambda _rows: [line])
    first, second = rows_of(api)
    assert first["n_1_turn_of_the_month"] == 1
    assert second["position"] is None
    assert first["paper_pct"] == pytest.approx(1.0)
    assert second["paper_pct"] == 0  # its bar went away: the day after it will hold the move


def test_a_script_that_hides_its_open_trade_has_no_position_on_home(api: TerminalApi) -> None:
    start("a", "Gap fade", "AAPL", hides_open=True)
    start("b", "Turn of the month", "SPY")
    seen("a", "2026-12-02", "none", 0.0)
    seen("b", "2026-12-02", "none", 0.0)
    late, plain = rows_of(api)
    assert (late["position"], late["days"]) == (None, 1)
    assert plain["position"] == 0


def test_a_name_goes_through_their_import_letter_for_letter(api: TerminalApi) -> None:
    start("a", "Größe & 50-day, v2", "SPY")
    (row,) = rows_of(api)
    assert row["n_1_gr_e_50_day_v2"] == 1
    # The widget test `test_follows.mjs` reads this same column.
    assert row["x_1_4772c3b6c39f6520262035302d6461792c207632"] == 1
    assert bytes.fromhex("4772c3b6c39f6520262035302d6461792c207632").decode() == (
        "Größe & 50-day, v2"
    )


def test_the_last_unfollow_leaves_one_row_that_follows_nothing(api: TerminalApi) -> None:
    assert write_follows_table(api) is None  # nothing was ever followed
    start("a", "Gap fade", "AAPL")
    assert len(rows_of(api)) == 1
    unfollow("Gap fade")
    (row,) = rows_of(api)
    assert {key: value for key, value in row.items() if key != "time"} == {"following": 0}
