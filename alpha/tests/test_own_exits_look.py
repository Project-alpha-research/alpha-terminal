"""The owner's exits read from made-up trades and bars; each figure is worked out by hand."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import pytest
from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.home.bars import Pacer
from alpha_terminal.home.universe import Market
from alpha_terminal.own_trades.exits import exit_habits
from alpha_terminal.research.bars_store import refresh
from alpha_terminal.terminal_api import TerminalApiError

HEAD = "time,symbol,side,qty,price"
FALLING = [100, 95, 90, 85, 85, 80]


@pytest.fixture(autouse=True)
def place(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.chdir(tmp_path)
    return tmp_path


def candles(closes: list[float], first: str = "2024-03-04") -> list[list[float]]:
    days = pd.date_range(first, periods=len(closes), tz="UTC")
    return [
        [int(d.timestamp()), c, c + 1, c - 1, c, 1.0] for d, c in zip(days, closes, strict=True)
    ]


class Api:
    """The terminal's candle and catalogue routes over made-up bars; `asked` keeps the questions."""

    def __init__(self, closes: dict[str, list[float]]) -> None:
        self.bars = {name: candles(values) for name, values in closes.items()}
        self.asked: list[tuple[str, dict]] = []

    def get(self, path: str, params: dict | None = None, **_more) -> dict | list:
        self.asked.append((path, dict(params or {})))
        if path == "/api/candles":
            return {"candles": self.bars.get(params["symbol"], [])}
        return []


def store(api: Api) -> None:
    """Put the bars into the library, as the daily scan does."""
    markets = [Market(name, "crypto") for name in api.bars]
    refresh(api, markets, Pacer(10_000), today=datetime.now(UTC).date())
    api.asked.clear()


def write(place: Path, *trades: tuple) -> str:
    """Rows of (symbol, side, price, out, day out), all opened on 4 March; None: never sold."""
    rows = [HEAD]
    for symbol, side, price, out, day in trades:
        first, second = ("buy", "sell") if side == "long" else ("sell", "buy")
        rows.append(f"2024-03-04T15:00:00Z,{symbol},{first},1,{price}")
        if out is not None:
            rows.append(f"2024-03-{day:02d}T15:00:00Z,{symbol},{second},1,{out}")
    (place / "mine.csv").write_text("\n".join(rows))
    return "mine.csv"


FOUR = (
    ("WIN", "long", 100, 110, 6),
    ("WIN2", "long", 100, 120, 8),
    ("LOSS", "long", 100, 80, 9),
    ("LATE", "long", 100, 90, 9),
)
FOUR_BARS = {
    "WIN": [100, 105, 110, 110, 110, 110],
    "WIN2": [100, 105, 110, 115, 120, 120],
    "LOSS": FALLING,
    "LATE": [100, 100, 100.5, 95, 92, 90],
}


def test_the_two_shares_by_hand(place: Path) -> None:
    api = Api(FOUR_BARS)
    store(api)
    source = write(place, *FOUR)
    found = exit_habits(source, api=api)
    assert "you took 67% of your gains and 40% of your losses" in found.text
    assert "Gains taken 2, held 1. Losses taken 2, held 3." in found.text
    assert "The first share above the second means that gains are sold sooner than losses." in (
        found.text
    )
    assert "15% of gains and 10% of losses" in found.text
    assert "10,000 US accounts from 1987 to 1993" in found.text
    assert api.asked == []  # the bars came from the library
    assert read_rows() == []
    assert exit_habits(source, api=api).text == found.text
    assert len(found.text) < 3000


def test_a_loss_that_was_never_sold_counts_as_held(place: Path) -> None:
    api = Api({**FOUR_BARS, "KEPT": FALLING})
    store(api)
    found = exit_habits(write(place, *FOUR, ("KEPT", "long", 100, None, None)), api=api)
    assert "you took 67% of your gains and 25% of your losses" in found.text
    assert "Losses taken 2, held 6." in found.text
    assert "1 position that is still open is counted as held" in found.text


def test_holding_times_dealt_out_again(place: Path) -> None:
    api = Api({"UP": [100, 101, 102, 103, 104], "DOWN": [100, 99, 98, 97, 96]})
    store(api)
    trades = (("UP", "long", 100, 101, 5), ("DOWN", "long", 100, 97, 7))
    found = exit_habits(write(place, *trades), api=api)
    assert (
        "Your exits gave -1.0% a trade. The same entries with your holding times mixed gave "
        "+0.0% (95% of the deals from -1.0% to +1.0%)." in found.text
    )
    assert "2 of 2 trades count here" in found.text
    assert "at the close of a day and before costs" in found.text
    # Bars after the last dealt exit change nothing in the first two parts.
    longer = Api({k: [r[4] for r in rows] + [1.0] for k, rows in api.bars.items()})
    again = exit_habits(write(place, *trades), api=longer)
    assert again.data["shares"] == found.data["shares"]
    assert again.data["dealt"] == found.data["dealt"]


def test_the_newest_trades_fall_out_when_the_bars_end(place: Path) -> None:
    api = Api({"UP": [100, 101, 102], "DOWN": [100, 99, 98, 97, 96]})
    trades = (("UP", "long", 100, 101, 5), ("DOWN", "long", 100, 97, 7))
    text = exit_habits(write(place, *trades), api=api).text
    assert "Fewer than 2 trades have bars for every holding time" in text


@pytest.mark.parametrize(("side", "said"), [("long", "+10.0%"), ("short", "-10.0%")])
def test_what_came_after_the_exit(place: Path, side: str, said: str) -> None:
    closes = [100, 110, 111, 112, 113, 114, 121]
    found = exit_habits(write(place, ("AAA", side, 100, 110, 5)), api=Api({"AAA": closes}))
    word = "Winners" if side == "long" else "Losers"
    assert f"{word}: {said} in 5 bars (1 trade), no trade has 20 bars yet." in found.text
    assert "This uses later prices on purpose" in found.text


def test_one_trade_after_the_other_has_nothing_to_compare(place: Path) -> None:
    # The second one is bought on the day on which the first is sold.
    api = Api({"AAA": [100, 105, 104, 103, 102, 101, 100]})
    rows = [
        HEAD,
        "2024-03-04T15:00:00Z,AAA,buy,1,100",
        "2024-03-05T15:00:00Z,AAA,sell,1,105",
        "2024-03-05T16:00:00Z,AAA,buy,1,105",
        "2024-03-07T15:00:00Z,AAA,sell,1,103",
    ]
    (place / "mine.csv").write_text("\n".join(rows))
    text = exit_habits("mine.csv", api=api).text
    assert "On no day you sold did you keep a second position" in text
    assert "you took" not in text and "1987" not in text


@pytest.mark.parametrize(
    ("second", "bars"),
    [
        (("GONE", "long", 100, 80, 9), {}),  # a loser closed later, in a market without bars
        (("GONE", "long", 100, None, None), {}),  # the same, never sold
        (("OLD", "long", 400, None, None), {"OLD": FALLING}),  # bought before a split
        (("ENDS", "long", 100, 80, 9), {"ENDS": [100]}),  # its bars end before the selling day
    ],
)
def test_a_second_position_without_fitting_bars_is_not_denied(
    place: Path, second: tuple, bars: dict
) -> None:
    source = write(place, ("WIN", "long", 100, 110, 6), second)
    text = exit_habits(source, api=Api({"WIN": FOUR_BARS["WIN"], **bars})).text
    assert "On no day you sold did you keep a second position" not in text
    assert "You did keep a second position on a day you sold" in text
    assert "the shares of gains and losses taken cannot be compared" in text
    assert "you took" not in text and "1987" not in text
    assert "Winners:" in text  # the other parts are still shown


def test_a_price_from_before_a_split_is_left_out_and_counted(place: Path) -> None:
    api = Api({"OLD": [25, 26, 27, 28, 29, 30], "WIN": FOUR_BARS["WIN"]})
    source = write(place, ("OLD", "long", 100, 110, 6), ("WIN", "long", 100, 110, 6))
    text = exit_habits(source, api=api).text
    assert "1 trade does not fit the range of the day in the bars" in text
    alone = exit_habits(write(place, ("OLD", "long", 100, 110, 6)), api=api).text
    assert "No trade can be set beside bars" in alone


def test_a_name_without_its_slash_finds_the_market(place: Path) -> None:
    for name in ("EURUSD", "EUR_USD", "EUR-USD"):
        api = Api({"EUR/USD": [100, 105, 110, 110]})
        found = exit_habits(write(place, (name, "long", 100, 110, 6)), api=api)
        assert "Winners:" in found.text
        # The market's name is all that a request says of the trades.
        for path, params in api.asked:
            assert path != "/api/candles" or set(params) == {
                "provider", "symbol", "timeframe", "limit"
            }  # fmt: skip
            assert not {"100", "110", "2024-03-04"} & {str(v) for v in params.values()}
    store(api)
    exit_habits(write(place, ("EURUSD", "long", 100, 110, 6)), api=api)
    assert api.asked == []


def test_a_market_without_bars_is_named_and_a_silent_terminal_is_asked_once(place: Path) -> None:
    source = write(place, ("GONE", "long", 100, 110, 6), ("WIN", "long", 100, 110, 6))
    found = exit_habits(source, api=Api({"WIN": FOUR_BARS["WIN"]}))
    assert "No bars for GONE, so its trades are left out." in found.text
    assert found.data["trades"] == 1

    class Down:
        calls = 0

        def get(self, path: str, params: dict | None = None, **_more) -> dict:
            self.calls += 1
            raise TerminalApiError("ALPHA Terminal does not answer.")

    down = Down()
    text = exit_habits(source, api=down).text
    assert down.calls == 1
    assert "No bars for GONE, WIN" in text and "ALPHA Terminal does not answer." in text


def test_nothing_to_read_is_one_sentence(place: Path) -> None:
    api = Api({})
    assert "There is no file gone.csv" in exit_habits("gone.csv", api=api).text
    (place / "empty.csv").write_text(f"{HEAD}\n2024-03-04T15:00:00Z,AAA,buy,1,100")
    text = exit_habits("empty.csv", api=api).text
    assert text.splitlines()[-1] == "There is no closed trade, so there is no exit to look at."
    assert api.asked == []


def test_a_newest_trade_that_cannot_be_dealt_is_counted_and_told(place: Path) -> None:
    # SHORT's bars end before the 3 days of DOWN are over; the other two count.
    bars = {"UP": [100, 101, 102, 103, 104], "DOWN": [100, 99, 98, 97, 96], "SHORT": [100, 101]}
    trades = [("UP", "long", 100, 101, 5), ("DOWN", "long", 100, 97, 7)]
    source = write(place, *trades, ("SHORT", "long", 100, 101, 5))
    text = exit_habits(source, api=Api(bars)).text
    assert "2 of 3 trades count here: for the others a dealt time ends after the newest" in text


def test_no_loss_or_no_gain_to_take_reads_as_a_sentence(place: Path) -> None:
    api = Api({"WIN": FOUR_BARS["WIN"], "WIN2": FOUR_BARS["WIN2"]})
    text = exit_habits(write(place, *FOUR[:2]), api=api).text
    # WIN sold while WIN2 was held at a gain, then WIN2 alone.
    assert "you took 67% of your gains and had no losses to take." in text
    api = Api({"LOSS": FALLING, "LATE": FALLING})
    lost = (("LOSS", "long", 100, 90, 6), ("LATE", "long", 100, 80, 9))
    text = exit_habits(write(place, *lost), api=api).text
    assert "you had no gains to take and took 67% of your losses." in text


def test_many_markets_without_bars_are_cut_to_eight_names(place: Path) -> None:
    gone = [(f"GONE{i}", "long", 100, 110, 6) for i in range(1, 11)]
    source = write(place, *gone, ("WIN", "long", 100, 110, 6))
    text = exit_habits(source, api=Api({"WIN": FOUR_BARS["WIN"]})).text
    assert "GONE8 and 2 more, so their trades are left out." in text
    assert "GONE9" not in text


def test_the_demo_account_and_a_very_long_list(place: Path, monkeypatch) -> None:
    class Demo(Api):
        def get(self, path: str, params: dict | None = None, **more) -> dict | list:
            if path == "/api/sim/accounts":
                return [{"id": 1, "name": "Main"}]
            if path != "/api/sim/fills":
                return super().get(path, params, **more)
            at = [int(pd.Timestamp(f"2024-03-0{d} 15:00", tz="UTC").timestamp()) for d in (4, 5, 6)]
            rows = [(0, "buy", 100, None), (1, "sell", 110, 10.0), (1, "buy", 110, None)]
            rows.append((2, "sell", 111, 1.0))
            return [
                {"symbol": "AAA", "side": side, "qty": 1, "price": price, "ts": at[i] * 1000 + k,
                 "realized_pnl": pnl}
                for k, (i, side, price, pnl) in enumerate(rows)
            ]  # fmt: skip

    api = Demo({"AAA": [100, 110, 111, 112]})
    text = exit_habits("paper", api=api).text
    assert text.startswith("2 closed trades.") and "Demo account Main." in text
    assert "Your file stays on this Mac" not in text and "Only the newest" not in text
    listed = exit_habits(write(place, *FOUR), api=Api(FOUR_BARS)).text
    assert listed.endswith("reads what is printed here.")
    monkeypatch.setattr("alpha_terminal.own_trades.exits.MOST_TRADES", 1)
    found = exit_habits("paper", api=api)
    assert "Only the newest 1 are read here." in found.text and found.data["trades"] == 1


def test_what_is_left_out_is_told_in_a_short_text(place: Path) -> None:
    # An open position at a price from before a split, one bought when the bars had ended, a row
    # that is no trade, and a market whose name is far too long.
    long_name = "X" * 5000
    source = write(place, *FOUR, ("OLD", "long", 400, None, None), (long_name, "long", 100, 110, 6))
    with (place / source).open("a") as file:
        file.write("\n2024-03-20T15:00:00Z,WIN,buy,1,120\n2024-03-21T15:00:00Z,WIN,sell,1,120")
        file.write("\nnever,WIN,buy,1,100")
    text = exit_habits(source, api=Api({**FOUR_BARS, "OLD": FALLING})).text
    assert "1 trade does not fit the range of the day in the bars" in text
    assert "or has no bar on its first day: left out." in text
    assert "1 open position is left out" in text
    assert "still open is counted" not in text
    assert "1 row of the list is left out" in text
    assert len(text) < 3000


def test_a_position_without_a_bar_on_a_selling_day_is_told(place: Path) -> None:
    # LOSS has its first bar only, so it is left out on the 6th and on the 8th.
    api = Api({**FOUR_BARS, "LOSS": [100]})
    text = exit_habits(write(place, *FOUR), api=api).text
    assert "2 times a position had no bar on such a day" in text
    api = Api({**FOUR_BARS, "LATE": [100, 100, 100.5]})
    text = exit_habits(write(place, *FOUR), api=api).text
    assert "1 time a position had no bar on such a day" in text
