"""The review of the owner's trades, on made-up trades; each figure is worked out by hand."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest
from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.own_trades.read import OwnTradesError
from alpha_terminal.own_trades.review import own_trades_from, review_trades
from alpha_terminal.terminal_api import TerminalApi

HEAD = "time,symbol,side,qty,price,fee"
PRIVATE = "Your file stays on this Mac. The assistant reads what is printed here."


@pytest.fixture(autouse=True)
def folders(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    """The three places a name is looked for, and an empty state folder."""
    places = {
        "here": tmp_path / "config" / "ai-workspace",
        "workspace": tmp_path / "config" / "workspace",
        "downloads": tmp_path / "home" / "Downloads",
    }
    for place in places.values():
        place.mkdir(parents=True)
    monkeypatch.chdir(places["here"])
    monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(tmp_path / "state"))
    return {**places, "state": tmp_path / "state"}


class Demo:
    """The terminal's two routes to the demo account, over HTTP; `asked` holds every request."""

    def __init__(self, fills: list[dict], accounts: list[dict] | None = None) -> None:
        self.fills = fills
        self.accounts = [{"id": 7, "name": "Main"}] if accounts is None else accounts
        self.asked: list[str] = []
        self.refuse = 0

    def api(self) -> TerminalApi:
        wire = httpx.MockTransport(self.answer)
        return TerminalApi(client=httpx.Client(transport=wire, base_url="http://127.0.0.1"))

    def answer(self, request: httpx.Request) -> httpx.Response:
        self.asked.append(str(request.url).removeprefix("http://127.0.0.1"))
        if self.refuse:
            return httpx.Response(self.refuse, json={"detail": "add your LSE key first"})
        if request.url.path == "/api/sim/accounts":
            return httpx.Response(200, json=self.accounts)
        return httpx.Response(200, json=self.fills)


def fill(day: int, symbol: str, side: str, qty: float, price: float, pnl=None) -> dict:
    ts = 1_709_564_400_000 + (day - 4) * 86_400_000  # 15:00 UTC on 4 March 2024
    return {"symbol": symbol, "side": side, "qty": qty, "price": price, "ts": ts,
            "realized_pnl": pnl}  # fmt: skip


def listed(*rows: str) -> str:
    return "\n".join([HEAD, *rows]) + "\n"


# +10%, held 2 days, and -4%, held 4 days
TWO = listed(
    "2024-03-04T15:00:00Z,AAA,buy,10,100,0",
    "2024-03-06T15:00:00Z,AAA,sell,10,110,0",
    "2024-03-04T15:00:00Z,BBB,buy,5,200,0",
    "2024-03-08T15:00:00Z,BBB,sell,5,192,0",
)


def test_two_trades_by_hand(folders) -> None:
    path = folders["here"] / "mine.csv"
    path.write_text(TWO)
    found = review_trades("mine.csv", start=1000)
    text = found.text
    assert text.startswith("2 closed trades")
    assert "2024-03-04 to 2024-03-08" in text
    assert "Won 1, lost 1. Mean gain +10.00%, mean loss -4.00%." in text
    # +100 and -40 in money.
    assert "Expectancy, the mean result of a trade: +3.00% and +30.00 in money." in text
    # The mean of two draws is -4%, +3% or +10%.
    assert "95% range -4.00% to +10.00%, and -40.00 to +100.00 in money." in text
    assert "Trades held at the same time move together, so the true range is wider." in text
    assert "Holding time in the median: winners 2.0 days, losers 4.0 days." in text
    assert "Largest losses: BBB 2024-03-08 -4.00%." in text
    assert "Largest gains: AAA 2024-03-06 +10.00%." in text
    assert "Total +60.00. The best trade gave +100.00 (167% of it); " in text
    assert "without it the total is -40.00." in text
    # 1,000 gains 100, then 1,100 loses 40: 1,060.
    assert "The account's return without deposits: +6.00%, from a start of 1,000.00." in text
    assert "The file holds no fees, so the results are before costs." in text
    assert text.endswith(PRIVATE)
    assert "Give start=" in review_trades("mine.csv").text
    assert "start= must be a number above 0" in review_trades("mine.csv", start=0).text
    for word in ("good", "bad", "discipline", "should", "too "):
        assert word not in text.lower()


def test_fees_deposits_open_positions_and_rows_that_do_not_read(folders) -> None:
    (folders["here"] / "more.csv").write_text(
        TWO.replace(",10,110,0", ",10,110,6")
        + "2024-03-07T15:00:00Z,,deposit,,1000,\n"
        + "2024-03-09T15:00:00Z,CCC,buy,4,50,0\n"
        + "2024-03-10T15:00:00Z,CCC,sell,1,60,0\n"
        + "never,DDD,buy,1,1,0\n"
    )
    found = review_trades("more.csv", start=1000)
    assert "Fees: 6.00 in all; they are in the results." in found.text
    # 94 on 1,000, then -40 on 1,094: the 1,000 came after that trade was opened.
    expected = 100 * (1.094 * (1 - 40 / 1094) - 1)
    assert found.data["account_return_pct"] == pytest.approx(expected)
    assert "1 position is still open (CCC)" in found.text
    assert "what you already sold of it is not in these results" in found.text
    assert "1 row could not be read" in found.text


def test_one_trade_none_and_only_open_ones(folders) -> None:
    rows = TWO.splitlines()
    (folders["here"] / "one.csv").write_text("\n".join(rows[:3]))
    one = review_trades("one.csv")
    assert one.text.startswith("1 closed trade.")
    assert "95% range" not in one.text
    assert "One trade gives no range." in one.text
    (folders["here"] / "open.csv").write_text("\n".join(rows[:2]))
    assert review_trades("open.csv").text.startswith("0 closed trades")
    assert "1 position is still open (AAA)" in review_trades("open.csv").text
    (folders["here"] / "none.csv").write_text(listed("2024-03-04T15:00:00Z,AAA,hold,1,1,0"))
    none = review_trades("none.csv", start=5)
    assert none.text.startswith("0 closed trades") and none.text.endswith(PRIVATE)
    assert "1 row could not be read" in none.text


def test_the_demo_account() -> None:
    demo = Demo(
        [
            fill(6, "AAA", "sell", 10, 110, 100.0),
            fill(4, "AAA", "buy", 10, 100),
            fill(5, "OLD", "sell", 1, 50, 3.0),
        ],
        [{"id": 7, "name": "Main"}, {"id": 9, "name": "Second"}],
    )
    found = review_trades("paper", api=demo.api())
    assert demo.asked == ["/api/sim/accounts", "/api/sim/fills?account_id=7&limit=500"]
    assert found.text.startswith("1 closed trade.")
    assert "Demo account Main. Your other accounts: Second" in found.text
    assert "1 sale of something bought before the list begins" in found.text
    assert "The demo account gives no fees, so the results are before costs." in found.text
    assert PRIVATE not in found.text
    demo.asked.clear()
    assert "Demo account Second." in review_trades("paper:second", api=demo.api()).text
    assert demo.asked[1] == "/api/sim/fills?account_id=9&limit=500"
    missing = review_trades("paper:Third", api=demo.api())
    assert missing.text == "There is no demo account named Third. Yours: Main, Second."
    assert missing.data == {}


def test_a_full_page_of_fills_says_that_older_ones_are_missing() -> None:
    fills = [fill(4 + i, "AAA", "sell" if i % 2 else "buy", 1, 100 + i % 2) for i in range(500)]
    found = review_trades("paper", api=Demo(fills).api())
    assert found.text.startswith("250 closed trades")
    assert "the newest 500 fills only, so older trades are missing" in found.text
    assert len(found.text) < 3000
    assert "older trades" not in review_trades("paper", api=Demo(fills[:499]).api()).text


def test_money_that_the_demo_account_counts_in_lots_is_told() -> None:
    fills = [fill(4, "EUR/USD", "buy", 1, 1.0), fill(5, "EUR/USD", "sell", 1, 1.1, 10_000.0)]
    found = review_trades("paper", api=Demo(fills).api())
    assert "The demo account itself books +10,000.00 for these trades" in found.text
    fills[1]["realized_pnl"] = 0.1
    assert "itself books" not in review_trades("paper", api=Demo(fills).api()).text


def test_no_key_and_no_account_are_one_sentence() -> None:
    demo = Demo([])
    demo.refuse = 401
    text = review_trades("paper", api=demo.api()).text
    assert text.endswith("add your LSE key first") and "\n" not in text
    none = review_trades("paper", api=Demo([], []).api())
    assert none.text == (
        "The terminal shows no demo account. Open one in the trading panel, then ask again."
    )


def test_a_name_is_looked_for_in_three_folders_in_order(folders) -> None:
    (folders["downloads"] / "mine.csv").write_text(TWO)
    assert "~/Downloads/mine.csv" in review_trades("mine.csv").text
    (folders["workspace"] / "mine.csv").write_text("\n".join(TWO.splitlines()[:3]))
    second = review_trades("mine.csv")
    assert second.text.startswith("1 closed trade.")
    assert str(folders["workspace"] / "mine.csv") in second.text
    full = review_trades(str(folders["downloads"] / "mine.csv"))
    assert full.text.startswith("2 closed trades")


def test_what_is_not_a_file_of_trades_is_one_sentence_and_names_no_other_file(folders) -> None:
    (folders["here"] / "secret-name.csv").write_text(TWO)
    (folders["here"] / "notes.txt").write_text("x")
    (folders["here"] / "folder.csv").mkdir()
    said = {
        "folder.csv": "folder.csv is a folder. Name the .csv file itself.",
        str(folders["here"]): "ai-workspace is a folder. Name the .csv file itself.",
        "notes.txt": "notes.txt is not a .csv file, and only those are read.",
        "gone.csv": "There is no file gone.csv in the assistant's folder, the terminal's workspace "
        "or your Downloads folder.",
        str(folders["here"] / "gone.csv"): "There is no file gone.csv in that folder.",
        "": "Name a .csv file, or say paper for the demo account.",
    }
    for source, sentence in said.items():
        found = review_trades(source)
        assert (found.text, found.data) == (sentence, {})
        assert "secret-name" not in found.text


def test_nothing_is_written_and_the_file_stays_as_it_is(folders) -> None:
    path = folders["here"] / "mine.csv"
    path.write_text(TWO)
    before, rows = path.read_bytes(), read_rows()
    first = review_trades("mine.csv")
    assert path.read_bytes() == before
    assert not folders["state"].exists()
    assert read_rows() == rows
    assert review_trades("mine.csv").text == first.text


def test_the_replay_export_needs_its_market(folders) -> None:
    export = (
        "Trade #,Type,Entry Price,Exit Price,Lot Size,P&L,Entry Time,Exit Time\n"
        "1,BUY,100.0,110.0,1,1000.00,2024-03-04 10:00,2024-03-06 10:00\n"
    )
    (folders["here"] / "backtest-eurusd-2024-03-10.csv").write_text(export)
    named = review_trades("backtest-eurusd-2024-03-10.csv")
    assert "EURUSD 2024-03-06 +10.00%" in named.text
    assert "The money is the replay's own" in named.text
    (folders["here"] / "renamed.csv").write_text(export)
    assert "Give symbol=" in review_trades("renamed.csv").text
    given = own_trades_from("renamed.csv", symbol="eur/usd")
    assert [t.symbol for t in given.trades] == ["EUR/USD"]


def test_one_market_of_a_list(folders) -> None:
    (folders["here"] / "mine.csv").write_text(TWO)
    found = review_trades("mine.csv", symbol="aaa")
    assert found.text.startswith("1 closed trade.")
    assert "Only AAA is counted." in found.text
    assert [t.symbol for t in found.data["found"].trades] == ["AAA"]
    held = listed(*(f"2024-03-04T15:00:00Z,{name},buy,1,100,0" for name in ("AAA", "BBB", "CCC")))
    (folders["here"] / "open.csv").write_text(held)
    assert "still open (CCC)" in review_trades("open.csv", symbol="ccc").text


def test_the_reader_that_other_calls_use(folders) -> None:
    (folders["here"] / "mine.csv").write_text(TWO)
    found = own_trades_from("mine.csv")
    assert [t.symbol for t in found.trades] == ["AAA", "BBB"]
    assert found.notes
    with pytest.raises(OwnTradesError, match="no file"):
        own_trades_from("gone.csv")


def test_five_losses_three_gains_and_five_open_names(folders) -> None:
    out = {"L1": 99, "L2": 98, "L3": 97, "L4": 96, "L5": 95, "L6": 94, "EVEN": 100}
    out |= {"G1": 101, "G2": 102, "G3": 103, "G4": 104}
    rows = [f"2024-03-04T15:00:00Z,{name},buy,1,100,0" for name in out]
    rows += [f"2024-03-05T15:00:00Z,{name},sell,1,{price},0" for name, price in out.items()]
    rows += [f"2024-03-06T15:00:00Z,O{i},buy,1,100,0" for i in range(1, 7)]
    (folders["here"] / "many.csv").write_text(listed(*rows))
    text = review_trades("many.csv").text
    assert "Won 4, lost 6, exactly even 1." in text
    losses = "; ".join(f"L{i} 2024-03-05 -{i}.00%" for i in (6, 5, 4, 3, 2))
    assert f"Largest losses: {losses}." in text
    assert "Largest gains: G4 2024-03-05 +4.00%; G3 2024-03-05 +3.00%; G2 2024-03-05 +2.00%." in (
        text
    )
    # 10 gained and 21 lost: a share of a loss says nothing, so there is none.
    assert "Total -11.00. The best trade gave +4.00; without it the total is -15.00." in text
    assert "6 positions are still open (O1, O2, O3, O4, O5, ...); what you" in text
    assert "already sold of them is not in these results" in text


def test_a_list_without_a_gain(folders) -> None:
    rows = TWO.splitlines()
    (folders["here"] / "lost.csv").write_text("\n".join([rows[0], *rows[3:]]))
    text = review_trades("lost.csv").text
    assert "Total -40.00. No trade gained money." in text
    assert "Largest gains" not in text and "Won 0, lost 1. Mean loss -4.00%." in text


def test_the_range_holds_95_of_100_draws(folders) -> None:
    # Twenty trades of +1% or -1% on 100: the mean of a draw has a deviation of 1 / sqrt(20), 0.224,
    # so the middle 95% reaches 1.96 times that, 0.44, to either side.
    rows = [
        f"2024-03-{day}T{hour:02d}:00:00Z,T,{side},1,{price},0"
        for hour in range(20)
        for day, side, price in (("04", "buy", 100), ("05", "sell", 99 + 2 * (hour % 2)))
    ]
    names = [row.replace(",T,", f",T{i // 2},") for i, row in enumerate(rows)]
    (folders["here"] / "even.csv").write_text(listed(*names))
    low, high = review_trades("even.csv").data["range_pct"]
    assert low == pytest.approx(-0.44, abs=0.07) and high == pytest.approx(0.44, abs=0.07)


@pytest.mark.parametrize(
    "header", [HEAD, "Trade #,Type,Entry Price,Exit Price,Lot Size,P&L,Entry Time,Exit Time"]
)
def test_a_file_that_holds_only_its_header(folders, header: str) -> None:
    (folders["here"] / "empty.csv").write_text(header + "\n")
    text = review_trades("empty.csv").text
    assert text.startswith("0 closed trades") and text.endswith(PRIVATE)


def test_the_file_is_read_once(folders, monkeypatch: pytest.MonkeyPatch) -> None:
    (folders["here"] / "mine.csv").write_text(TWO)
    opened, real = [], Path.open

    def counted(self: Path, *args, **kwargs):
        opened.append(self.name)
        return real(self, *args, **kwargs)

    # `read_text` opens through `io.open` on some versions of Python, so both doors are counted.
    text = Path.read_text

    def counted_text(self: Path, *args, **kwargs):
        before = len(opened)
        said = text(self, *args, **kwargs)
        if len(opened) == before:
            opened.append(self.name)
        return said

    monkeypatch.setattr(Path, "open", counted)
    monkeypatch.setattr(Path, "read_text", counted_text)
    review_trades("mine.csv")
    assert opened == ["mine.csv"]


def test_a_home_folder_of_nobody_is_one_sentence() -> None:
    assert review_trades("~nobody-here/mine.csv").text == (
        "There is no file mine.csv in that folder."
    )


def test_long_names_do_not_make_the_text_long(folders) -> None:
    accounts = [{"id": i, "name": f"{i} " + "n" * 300} for i in range(30)]
    fills = [
        fill(day, f"{i}" + "S" * 400, side, 1, price)
        for i in range(12)
        for day, side, price in ((4, "buy", 100), (5, "sell", 94 + i))
    ]
    fills += [fill(6, f"O{i}" + "S" * 400, "buy", 1, 100) for i in range(9)]
    assert len(review_trades("paper", api=Demo(fills, accounts).api()).text) < 3000
    assert len(review_trades("paper:" + "x" * 5000, api=Demo([], accounts).api()).text) < 3000
