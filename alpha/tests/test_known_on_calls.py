"""The list of outside data, and outside data inside a strategy script. Every file is made up."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest
from alpha_terminal.alpha_panel import load_tools
from alpha_terminal.context import known_names
from alpha_terminal.context.in_script import known
from alpha_terminal.context.overview import outside
from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.engine.runner import AlphaEngine

VIX_SENTENCE = (
    "VIXCLS: VIX; on 9 of 10 bars, 2020-01-02 to 2020-01-10. The number on a bar is usually of 1 "
    "day earlier. The newest number is of 2020-01-09."
)
SCRIPT = """from alpha_terminal.context.in_script import known
low = known(df, ["VIXCLS"])["VIXCLS"] < 20
trades = [{"entry_i": i + 1, "exit_i": i + 2} for i in range(len(df) - 2) if low[i]]"""


@pytest.fixture
def folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("ALPHA_DATA_DIR", str(tmp_path / "data"))
    return tmp_path / "data" / "main" / "context"


def write(path: Path, **columns: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(columns).to_parquet(path, index=False)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    path.with_suffix(".json").write_text(json.dumps({"sha256": digest}))


def fred(folder: Path, name: str, rows: list[tuple[str, float, str]]) -> None:
    days, values, known_from = zip(*rows, strict=True)
    path = folder / "fred" / f"{name}.parquet"
    write(path, obs_date=days, value=values, known_from=known_from)


def vix(folder: Path) -> None:
    """One number a day from 1 January 2020, below 20 on every other day."""
    days = pd.date_range("2020-01-01", periods=9)
    rows = [
        (f"{day:%Y-%m-%d}", 15.0 if i % 2 else 25.0, f"{day + pd.Timedelta(days=1):%Y-%m-%d}")
        for i, day in enumerate(days)
    ]
    fred(folder, "VIXCLS", rows)


def test_the_list_names_every_series_in_a_short_text(folder: Path) -> None:
    folder.mkdir(parents=True)
    text = outside()
    named = [line.split(":")[0] for line in text.splitlines()]
    assert len(known_names()) == 44
    assert [name for name in named if name in known_names()] == known_names()
    assert len(text) < 3000
    assert "\nVIXCLS: VIX\n" in text


def test_the_newest_value_has_the_day_it_speaks_of(folder: Path) -> None:
    rows = [("2024-01-02", 14.0, "2024-01-03"), ("2024-01-03", 13.5, "2024-01-04")]
    fred(folder, "VIXCLS", rows)
    assert outside(["VIXCLS"]).splitlines() == [
        "VIXCLS: VIX; 13.5 for 2024-01-03.",
        "These files end on 2024-01-03; nothing updates them yet.",
    ]


def test_one_name_as_plain_text_is_one_name(folder: Path) -> None:
    fred(folder, "VIXCLS", [("2024-01-02", 14.0, "2024-01-03")])
    assert outside("VIXCLS") == outside(["VIXCLS"])
    assert outside("VIX").startswith("VIX: VIX; 14 for 2024-01-02.")


def test_files_that_end_on_different_days_are_not_given_one_end(folder: Path) -> None:
    fred(folder, "VIXCLS", [("2024-01-03", 13.5, "2024-01-04")])
    fred(folder, "PAYEMS", [("2023-12-01", 157232.0, "2024-01-05")])
    settled = pd.to_datetime(["2024-01-01 08:00", "2024-01-01 16:00"], utc=True)
    path = folder / "bybit" / "linear" / "funding" / "BTCUSDT.parquet"
    # Less than a day of funding has no sum.
    write(path, known_from=settled, funding_rate=[0.0001, 0.0002], interval_hours=8)
    text = outside(["VIXCLS", "PAYEMS", "recession", "funding"], symbol="BTC/USD")
    assert "PAYEMS: US jobs, thousands; 157,232 for 2023-12-01." in text
    assert "had not; 0 for 2021-07-19." in text
    assert "funding: Bybit funding over the last 24 hours, %; no value for 2024-01-01." in text
    assert text.endswith("These files end on 2024-01-03 at the latest; nothing updates them yet.")


def test_a_name_that_cannot_be_read_does_not_hide_the_others(folder: Path) -> None:
    write(
        folder / "cftc" / "cot" / "088691.parquet",
        report_date=["2024-01-02"],
        known_from=pd.to_datetime(["2024-01-05 20:30"], utc=True),
        known_basis="stamp",
        open_interest=200,
        noncomm_long=100,
        noncomm_short=50,
    )
    text = outside(["gold_speculators", "DFF", "funding"])
    assert "% of open contracts; 25 for 2024-01-02." in text
    assert "DFF: This computer has no file" in text
    assert 'funding: funding needs the coin: add symbol="BTC/USD".' in text


def test_a_computer_without_the_files_gets_one_sentence(folder: Path) -> None:
    sentence = f"This computer has no outside data: there is no folder {folder}."
    assert outside(["VIXCLS", "T10Y2Y"]) == sentence
    assert outside().splitlines()[-1] == sentence


def test_a_script_that_uses_outside_data_says_so_once(f10, folder: Path) -> None:
    vix(folder)
    result = AlphaEngine().run(SCRIPT, f10(), "BTC/USD", "1d")
    # The number of the 2nd (15) is known on the bar of the 3rd (row 2): a trade at the next open.
    assert [t._entry_i for t in result.trades] == [3, 5, 7]
    assert result.stats["alphaLookaheadReruns"] == 10  # two at each of 3 entries and 2 exits
    assert result.stats["alphaLookaheadErrors"] == result.stats["alphaLookaheadFlags"] == 0
    assert result.stats["alphaNotes"].count("VIXCLS: ") == 1
    assert VIX_SENTENCE in result.stats["alphaNotes"]
    assert len(read_rows()) == 1


def test_outside_an_engine_call_it_only_returns_the_frame(f10, folder: Path) -> None:
    vix(folder)
    got = known(f10(), ["VIXCLS"])
    assert got.attrs["known"] == [VIX_SENTENCE]
    assert got["VIXCLS"].tolist()[1:4] == [25.0, 15.0, 25.0]


def test_each_call_has_an_entry_whose_prompt_names_it() -> None:
    prompts = {t.call: t.prompt for t in load_tools()}
    for module, name in (("", "known_on"), (".overview", "outside"), (".in_script", "known")):
        path = f"alpha_terminal.context{module}"
        assert f"{name} from {path}" in prompts[f"{path}:{name}"]
