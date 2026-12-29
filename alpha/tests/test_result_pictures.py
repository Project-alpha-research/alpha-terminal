"""The pictures of a recorded run: when it made its money, drawn on a Notebook page of its own.

Each run is a real one through our engine, and each page is written and read back through the app's
own notebook routes. The months are worked out here a second time with pandas, and the lines and the
cells are measured from the SVG on the page.
"""

from __future__ import annotations

import base64
import json
import pkgutil
import re
from xml.etree import ElementTree

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.alpha_panel import load_tools
from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.engine.recorded import load_run
from alpha_terminal.engine.run_series import equity_by_bar
from alpha_terminal.engine.runner import AlphaEngine
from alpha_terminal.launcher import build_app
from alpha_terminal.reports.page import idea_document
from alpha_terminal.reports.pictures import show_result
from alpha_terminal.reports.result_charts import Drawn
from alpha_terminal.reports.svg import Axes, line, round_ticks
from alpha_terminal.reports.words import FORBIDDEN_WORDS
from alpha_terminal.reports.write import write_reports
from alpha_terminal.terminal_api import TerminalApi
from fastapi.testclient import TestClient

SVG = "{http://www.w3.org/2000/svg}"
DATA = "data:image/svg+xml;base64,"
HOLD = 'trades = [{"entry_i": 0, "exit_i": len(df) - 1}]'
MANY = 'trades = [{"entry_i": i, "exit_i": i + 5} for i in range(20, len(df) - 10, 7)]'
LEFT = 'trades = [{"entry_i": 0, "exit_i": 516}]'  # in `two_years`, sold on 2022-06-01
PAGE = "Pictures of run 1 (SPY 1d)"
ACCOUNT = 6  # the account, its falls and its months, each plain and with notes
ASK = 'For pictures, ask: "Show me when run 1 made its money."'


@pytest.fixture(autouse=True)
def own_state(state) -> None:
    """The run ledger and the page index of each test are its own."""


@pytest.fixture
def api() -> TerminalApi:
    return TerminalApi(client=TestClient(build_app(), base_url="http://127.0.0.1"))


def bars(moves: np.ndarray, start: str) -> pd.DataFrame:
    """Daily bars whose close moves by `moves`; each opens at the close before it."""
    close = 100 * np.cumprod(1 + moves)
    opened = np.r_[100.0, close[:-1]]
    first = int(pd.Timestamp(start).timestamp())
    return pd.DataFrame(
        {
            "ts": first + np.arange(len(moves)) * 86400,
            "open": opened,
            "high": np.maximum(opened, close),
            "low": np.minimum(opened, close),
            "close": close,
            "volume": 1000.0,
        }
    )


def walk(count: int = 1200, start: str = "2017-02-10") -> pd.DataFrame:
    return bars(np.random.default_rng(3).normal(0.0004, 0.012, count), start)


def planted() -> pd.DataFrame:
    """2021, flat but for +10% on 10 March and -20% on 15 June."""
    days = pd.date_range("2021-01-01", "2021-12-31")
    moves = np.where(days == "2021-03-10", 0.10, np.where(days == "2021-06-15", -0.20, 0.0))
    return bars(moves, "2021-01-01")


def two_years() -> pd.DataFrame:
    """2021 and 2022, flat but for these days; the close stands behind each."""
    jumps = {
        "2021-02-10": 0.10,  # 110
        "2021-04-10": 0.20,  # 132
        "2021-06-10": 0.30,  # 171.6
        "2021-08-10": 0.40,  # 240.24
        "2021-10-10": -0.50,  # 120.12
        "2022-03-10": -0.20,  # 96.096
        "2022-09-10": 0.25,  # 120.12, after `LEFT` has sold
    }
    days = pd.date_range("2021-01-01", "2022-12-31").strftime("%Y-%m-%d")
    return bars(np.array([jumps.get(when, 0.0) for when in days]), "2021-01-01")


def backtest(frame: pd.DataFrame, script: str = HOLD, symbol: str = "SPY", **options) -> int:
    AlphaEngine().run(script, frame, symbol, "1d", {"commission_pct": 0, **options})
    return len(read_rows())


def pages(api: TerminalApi) -> dict[str, dict]:
    return {p["name"]: api.get(f"/api/notebooks/{p['id']}") for p in api.get("/api/notebooks")}


def pictures(page: dict) -> list[ElementTree.Element]:
    images = [block for block in page["blocks"] if block["type"] == "image"]
    return [
        ElementTree.fromstring(base64.b64decode(block["src"].removeprefix(DATA)))
        for block in images
    ]


def texts(page: dict) -> str:
    return "\n".join(block["text"] for block in page["blocks"] if block["type"] == "text")


def of_class(picture: ElementTree.Element, kind: str) -> list[ElementTree.Element]:
    return [node for node in picture.iter() if node.get("class") == kind]


def notes(picture: ElementTree.Element) -> list[str]:
    """Each note as one sentence; a long one stands on more than one line in the picture."""
    return [
        " ".join(text.text for text in note.iter(f"{SVG}text"))
        for note in of_class(picture, "note")
    ]


def points(node: ElementTree.Element) -> list[tuple[float, float]]:
    return [tuple(map(float, pair.split(","))) for pair in node.get("points").split()]


def by_pandas(equity: pd.Series, freq: str) -> pd.Series:
    """The return of each calendar part: its last value over the last value before it."""
    ends = equity.set_axis(pd.to_datetime(equity.index, unit="s")).resample(freq).last()
    return (ends / ends.shift(fill_value=equity.iloc[0]) - 1).dropna()


def test_the_months_and_the_years_are_the_result(api) -> None:
    found = show_result(backtest(walk(), MANY, commission_pct=0.1), api=api).data
    equity = equity_by_bar(load_run(1))
    whole = equity.iloc[-1] / equity.iloc[0]
    for part, freq in (("months", "ME"), ("years", "YE")):
        own = by_pandas(equity, freq)
        assert np.prod([1 + v for v in found[part].values()]) == pytest.approx(whole, abs=1e-9)
        assert list(found[part].values()) == pytest.approx(own.tolist(), abs=1e-9)
    drawn = pictures(pages(api)[PAGE])[4]
    for kind, freq in (("month", "ME"), ("year", "YE")):
        cells = [float(cell.text) for cell in of_class(drawn, kind)]
        assert cells == pytest.approx((by_pandas(equity, freq) * 100).tolist(), abs=0.0501)
    # The years stand in the last column, on the row of their own months.
    assert len({cell.get("x") for cell in of_class(drawn, "year")}) == 1
    first = of_class(drawn, "month")[0]
    assert first.get("y") == of_class(drawn, "year")[0].get("y")
    header = next(t for t in drawn.iter(f"{SVG}text") if t.text == "Feb")
    assert header.get("x") == first.get("x")


def test_the_first_bar_has_no_return_so_its_month_and_year_have_no_row() -> None:
    first = int(pd.Timestamp("2020-12-31").timestamp())
    equity = pd.Series([100.0] + [110.0] * 40, index=first + np.arange(41) * 86400)
    months, years = Drawn(None, equity, equity).calendar
    assert months == pytest.approx({(2021, 1): 0.10, (2021, 2): 0.0})
    assert years == pytest.approx({2021: 0.10})


def test_a_planted_run_is_told_in_its_notes(api) -> None:
    said = str(show_result(backtest(planted()), api=api))
    page = pages(api)[PAGE]
    account, falls, months = (notes(picture) for picture in pictures(page)[1:ACCOUNT:2])
    assert sorted(account) == sorted(
        [
            "The deepest fall, 20.0%, started on 2021-06-14.",
            "Its lowest day was 2021-06-15.",
            "The fall is not regained yet.",
            "Run 1 ended at 88,000.",
            "Holding ended at 88,000.",
            "The longest time below a peak was 200 days, up to the last bar.",
        ]
    )
    assert "Fall 1: 20.0% in 1 day to 2021-06-15, not regained yet." in falls
    assert "Below a peak on 55% of the bars." in falls  # 200 of 365 bars
    assert "At the last bar: 20.0% below the peak." in falls
    assert "Best month: March 2021, +10.0%." in months
    assert "Worst month: June 2021, -20.0%." in months
    assert "1 of 12 months gained (8%)." in months
    for fact in ("Best month: March 2021, +10.0%.", "Worst month: June 2021, -20.0%."):
        assert fact in said
    assert "Deepest fall: 20.0%, lowest on 2021-06-15" in said
    assert "Open Workspace, Notebook, Pictures of run 1 (SPY 1d)." in said


def test_a_fall_that_was_regained_names_the_day(api) -> None:
    moves = np.zeros(60)
    moves[[10, 20, 30]] = 0.10, -0.20, 0.30
    show_result(backtest(bars(moves, "2021-01-01")), api=api)
    account, falls, _ = (notes(picture) for picture in pictures(pages(api)[PAGE])[1:ACCOUNT:2])
    assert "The fall was regained on 2021-01-31." in account
    # The last day at the peak is 20 January.
    assert "The longest time below a peak was 11 days, up to 2021-01-31." in account
    assert "Fall 1: 20.0% in 1 day to 2021-01-21, regained 10 days later." in falls
    assert "At the last bar the account stood at its peak." in falls


def test_holding_is_its_own_line_and_pays_the_commission(api) -> None:
    show_result(backtest(two_years(), LEFT, commission_pct=1), api=api)
    plain, noted = pictures(pages(api)[PAGE])[:2]
    # Both buy 1,000 at 100 and pay 1% of 100,000 = 1,000.
    # Holding sells at 120.12 and pays 1,201.20: 120,120 - 1,000 - 1,201.20 = 117,918.80.
    assert "Holding ended at 117,919." in notes(noted)
    # The run sells at 96.096 and pays 960.96: 96,096 - 1,000 - 960.96 = 94,135.04.
    assert "Run 1 ended at 94,135." in notes(noted)
    # The axis goes from 50,000 at y 254 to 250,000 at y 32, so 200,000 is 222 high.
    # Holding: 254 - 222 * 67,918.80 / 200,000 = 178.6.
    # Run: 254 - 222 * 44,135.04 / 200,000 = 205.0.
    for picture in (plain, noted):
        ends = {curve.get("stroke"): points(curve)[-1][1] for curve in of_class(picture, "line")}
        assert len(of_class(picture, "line")) == 2
        assert ends == {"#6b7280": 178.6, "#2563eb": 205.0}


def test_the_line_of_holding_puts_its_dividends_back(api) -> None:
    paid = np.zeros(20)
    paid[[5, 10]] = 10.0
    show_result(backtest(bars(np.zeros(20), "2021-01-01").assign(dividend=paid)), api=api)
    # 1,000 shares become 1,100 and 1,210. The run keeps its 20,000 as cash in its one trade.
    account = notes(pictures(pages(api)[PAGE])[1])
    assert "Holding ended at 121,000." in account and "Run 1 ended at 120,000." in account


def test_the_years_and_the_best_three_months_are_told(api) -> None:
    show_result(backtest(two_years(), LEFT), api=api)
    said = notes(pictures(pages(api)[PAGE])[5])
    # 2021: 1.1 * 1.2 * 1.3 * 1.4 * 0.5 = 1.2012. 2022: 0.8, and the run was out for the +25%.
    assert "Best year: 2021, +20.1%." in said
    assert "Worst year: 2022, -20.0%." in said
    # Four months gained 10, 20, 30 and 40%: (40 + 30 + 20) / 100.
    assert "The best three months made 90% of the gains of all months that gained." in said


def test_a_gain_is_blue_and_a_loss_is_red_in_the_grid(api) -> None:
    show_result(backtest(two_years(), LEFT), api=api)
    for picture in pictures(pages(api)[PAGE])[4:ACCOUNT]:
        nodes = list(picture)
        # The tint of a cell is drawn just before its number.
        tints = {
            (node.get("class"), node.text): nodes[i - 1].get("fill")
            for i, node in enumerate(nodes)
            if node.get("class") in ("month", "year")
        }
        assert tints == {
            ("month", "0.0"): "none",
            # February, April, June, August and October 2021, and March 2022.
            ("month", "10.0"): "#2563eb",
            ("month", "20.0"): "#2563eb",
            ("month", "30.0"): "#2563eb",
            ("month", "40.0"): "#2563eb",
            ("month", "-50.0"): "#b91c1c",
            ("month", "-20.0"): "#b91c1c",
            # 2021 and 2022, as in the test above.
            ("year", "20.1"): "#2563eb",
            ("year", "-20.0"): "#b91c1c",
        }


def test_the_annotated_picture_has_four_to_seven_notes_and_the_plain_one_none(api) -> None:
    show_result(backtest(walk(), MANY), api=api)
    drawn = pictures(pages(api)[PAGE])
    # Then every entry, the newest trades, worst against best, and the rolling Sharpe.
    assert len(drawn) == ACCOUNT + 8
    for plain, noted in zip(drawn[::2], drawn[1::2], strict=True):
        assert notes(plain) == []
        assert 4 <= len(notes(noted)) <= 7
    for picture in drawn:
        assert (picture.get("width"), picture.get("height")) == ("720", "280")
        for text in picture.iter(f"{SVG}text"):
            assert float(text.get("font-size") or picture.get("font-size")) >= 12
            assert 0 < float(text.get("x")) < 720 and 0 < float(text.get("y")) <= 278
        for curve in of_class(picture, "line"):
            assert len(points(curve)) <= 400


def test_a_thinned_line_keeps_its_deepest_point() -> None:
    rng = np.random.default_rng()
    values = 100 + rng.normal(0, 1, 5000)
    spike = int(rng.integers(5000))
    values[spike] = 40.0
    axes = Axes(start=0, end=4999, low=0, high=200)
    drawn = points(ElementTree.fromstring(line(axes, np.arange(5000), values, "#000")))
    assert len(drawn) <= 400
    x, y = max(drawn, key=lambda point: point[1])
    assert (x, y) == pytest.approx((axes.x(spike), axes.y(40.0)), abs=0.06), spike
    assert [p[0] for p in drawn] == sorted(p[0] for p in drawn)


@pytest.mark.parametrize(
    ("low", "high"),
    [(0, 1), (99_000, 161_234), (-0.337, 0), (5, 5), (0, 0), (1e-4, 3e-4), (-7, 12_345_678)],
)
def test_the_axis_has_four_to_six_round_labels_around_the_values(low, high) -> None:
    ticks = round_ticks(low, high)
    assert 4 <= len(ticks) <= 6
    assert ticks[0] <= low and ticks[-1] >= high
    step = ticks[1] - ticks[0]
    lead = step / 10 ** np.floor(np.log10(step) + 1e-9)
    assert min(abs(lead - k) for k in (1, 2, 2.5, 5)) < 1e-6


def test_the_market_name_is_escaped(api) -> None:
    show_result(backtest(planted(), symbol="A<B&C"), api=api)
    ((name, page),) = pages(api).items()
    assert name == "Pictures of run 1 (A<B&C 1d)"
    for picture in pictures(page):
        assert any("A<B&C" in (text.text or "") for text in picture.iter(f"{SVG}text"))


def test_later_bars_change_no_month_before_them(api) -> None:
    frame = walk()
    before = show_result(backtest(frame, MANY), api=api).data["months"]
    cut = 700
    changed = frame.copy()
    changed.loc[cut:, ["open", "high", "low", "close"]] *= 1.5
    after = show_result(backtest(changed, MANY), api=api).data["months"]
    month = pd.Timestamp(int(frame["ts"][cut]), unit="s").strftime("%Y-%m")
    early = [key for key in before if key < month]
    assert len(early) > 20
    # The stored end of the account sets its scale, which moves a month by about 1e-15.
    assert [after[key] for key in early] == pytest.approx([before[key] for key in early], abs=1e-12)
    assert after[month] != before[month]


def test_a_script_that_drops_its_first_bars_gets_a_page(api) -> None:
    script = 'df["m"] = df["close"].rolling(50).mean()\ndf.dropna(inplace=True)\n' + HOLD
    show_result(backtest(walk(), script), api=api)
    page = pages(api)[PAGE]
    assert len(pictures(page)) == ACCOUNT + 6
    # Holding began on the first bar of the market, before the first bar the script kept.
    assert "Holding buys at the open of 2017-02-10" in texts(page).replace("\n", " ")


def test_a_long_run_makes_a_small_page_and_a_second_call_changes_nothing(api) -> None:
    run = backtest(walk(2500), MANY)
    rows = len(read_rows())
    show_result(run, api=api)
    page = pages(api)[PAGE]
    assert page["folder"] == "ALPHA reports"
    assert len(pictures(page)) == ACCOUNT + 8
    assert len(json.dumps(page).encode()) < 1_500_000
    assert "Nothing changed" in str(show_result(run, api=api))
    ((name, again),) = pages(api).items()
    assert (name, again["blocks"]) == (PAGE, page["blocks"])
    assert len(read_rows()) == rows


@pytest.mark.parametrize("typed", [1.0, "1", np.int64(1)])
def test_a_run_has_one_page_in_whatever_form_its_number_is_typed(api, typed) -> None:
    show_result(backtest(planted()), api=api)
    assert "Nothing changed" in str(show_result(typed, api=api))
    assert list(pages(api)) == [PAGE]


def test_a_page_the_owner_changed_stays(api) -> None:
    run = backtest(planted())
    show_result(run, api=api)
    page = pages(api)[PAGE]
    page["blocks"].append({"id": "mine", "type": "text", "x": 0, "y": 0, "text": "my own note"})
    api.put(f"/api/notebooks/{page['id']}", page)
    kept = json.dumps(pages(api)[PAGE])
    said = str(show_result(run, api=api))
    assert f"{PAGE} (page 2)." in said and "Nothing changed" not in said
    assert json.dumps(pages(api)[PAGE]) == kept
    assert len(pictures(pages(api)[f"{PAGE} (page 2)"])) == ACCOUNT + 6


def test_the_reports_leave_the_pictures_alone(api) -> None:
    show_result(backtest(planted()), api=api)
    before = json.dumps(pages(api)[PAGE])
    write_reports(api)
    after = pages(api)
    assert json.dumps(after.pop(PAGE)) == before
    (report,) = after.values()
    assert ASK in texts(report).split("Deep view")[0]


def test_the_report_names_pictures_only_for_a_run_that_can_be_drawn() -> None:
    backtest(planted())
    row = read_rows()[0]
    assert ASK in texts({"blocks": idea_document("idea", [row])})
    walked = {**row, "kind": "walkforward"}
    assert "For pictures" not in texts({"blocks": idea_document("idea", [walked])})


def test_the_page_says_what_was_drawn(api) -> None:
    said = str(show_result(backtest(planted()), api=api))
    shown = texts(pages(api)[PAGE]).replace("\n", " ")
    for sentence in (
        "Run 1: SPY 1d, 2021-01-01 to 2021-12-31",
        "not after costs",
        "UTC",
        "survivors only",
        "These pictures look back on one run. Nothing here is a signal.",
        "The first and the last month can be part months.",
    ):
        assert sentence in shown
    show_result(backtest(planted(), commission_pct=0.2), api=api)
    assert "commission 0.20% a side" in texts(pages(api)["Pictures of run 2 (SPY 1d)"])
    for text in (shown, said):
        assert not set(FORBIDDEN_WORDS) & set(re.findall(r"[a-z]+", text.lower()))


def test_an_account_that_was_lost_keeps_the_picture_that_can_be_drawn(api, f10) -> None:
    gone = f10(**{f"bar{i}": {"high": 120.0, "close": 111.0} for i in (6, 7)})
    short = 'trades = [{"entry_i": 0, "exit_i": 8, "dir": "short", "qty": 10_000}]'
    said = str(show_result(backtest(gone, short), api=api))
    page = pages(api)[PAGE]
    names = [block["name"] for block in page["blocks"] if block["type"] == "image"]
    assert names[::2] == [
        "Account beside holding",
        "Trades on the price",
        "Worst point against best point",
    ]
    plain, noted = pictures(page)[:2]
    assert notes(plain) == []
    assert "The account of run 1 was gone on 2020-01-07." in notes(noted)
    lost = "The account was at 0 or below on 2020-01-07, so"
    assert texts(page).count(lost) == 2
    assert lost in said


def test_a_run_of_one_bar_is_a_page_of_sentences(api, f10) -> None:
    said = str(show_result(backtest(f10().head(1), "trades = []"), api=api))
    page = pages(api)[PAGE]
    assert pictures(page) == []
    assert "Run 1 has one bar, so there is nothing to draw." in texts(page)
    assert "Run 1 has one bar, so there is nothing to draw." in said


def test_an_account_that_never_fell_shows_the_notes_that_exist(api, f10) -> None:
    show_result(backtest(f10(), "trades = []"), api=api)
    drawn = pictures(pages(api)[PAGE])
    assert len(drawn) == 6
    assert "The account never closed below an earlier peak." in notes(drawn[1])
    assert "Below a peak on 0% of the bars." in notes(drawn[3])


def test_years_that_do_not_fit_are_written_out(api) -> None:
    show_result(backtest(walk(25 * 365, "1995-01-01")), api=api)
    page = pages(api)[PAGE]
    drawn = pictures(page)[4]
    shown = len(of_class(drawn, "year"))
    assert 15 <= shown < 25
    said = texts(page).replace("\n", " ")
    assert f"The grid holds the newest {shown} of 25 years." in said
    assert re.search(r"1995 [+-]\d+\.\d%", said)


def test_a_run_that_cannot_be_read_and_a_silent_terminal_are_sentences() -> None:
    assert "No run is recorded yet" in str(show_result(1))
    said = str(show_result(backtest(planted()), api=TerminalApi("http://127.0.0.1:9")))
    assert "The page was not written. ALPHA Terminal does not answer" in said
    assert "Best month: March 2021, +10.0%." in said


def test_the_call_has_an_entry() -> None:
    tool = next(t for t in load_tools() if t.id == "result-pictures")
    assert pkgutil.resolve_name(tool.call) is show_result
    assert "when it made its money" in tool.prompt
