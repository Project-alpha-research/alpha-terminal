"""What the code of a record reads beside its own bars, and how far those files reach."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest
from alpha_terminal.context import known_names, known_on
from alpha_terminal.ideas import outside
from alpha_terminal.ideas.library import load_records


@pytest.fixture
def fear(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A VIX file that ends on Friday 3 January 2020; each value is known one day later."""
    monkeypatch.setenv("ALPHA_DATA_DIR", str(tmp_path / "data"))
    folder = tmp_path / "data" / "main" / "context" / "fred"
    folder.mkdir(parents=True)
    days = pd.bdate_range("2019-12-02", "2020-01-03")
    known = days + pd.Timedelta(days=1)
    table = {"obs_date": days.date, "value": 14.0, "known_from": known.date}
    path = folder / "VIXCLS.parquet"
    pd.DataFrame(table).to_parquet(path, index=False)
    path.with_suffix(".json").write_text(
        json.dumps({"sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    )


def bars(first: str, last: str) -> pd.DataFrame:
    days = pd.bdate_range(first, last).as_unit("s").asi8
    return pd.DataFrame({"ts": days, "close": 100.0})


def test_the_names_are_read_from_the_code() -> None:
    code = (
        "from alpha_terminal.context import known_on\n"
        "def rule(df):\n"
        '    a = known_on(df, ["VIXCLS", "DFF"])\n'
        '    return known(a, ("VIXCLS", "T10Y2Y"))["DFF"] > other(df, ["no"])\n'
    )
    assert outside.series_in(code) == [("VIXCLS", None), ("DFF", None), ("T10Y2Y", None)]
    assert outside.series_in("trades = []") == []
    for asked in ('["funding"], "BTC/USD"', 'names=["funding"], symbol="BTC/USD"'):
        assert outside.series_in(f"known(df, {asked})") == [("funding", "BTC/USD")]


def test_every_record_that_reads_outside_data_names_a_known_series() -> None:
    held = [r for r in load_records() if r.run is not None]
    records = [r for r in held if "alpha_terminal.context" in r.run.code]
    assert {r.id for r in records} >= {
        "defensive-sectors-in-recession",
        "fear-before-the-fed",
        "path-after-a-fear-spike",
    }
    for record in records:
        names = [name for name, _ in outside.series_in(record.run.code)]
        assert names, record.id
        assert set(names) <= set(known_names()), record.id


def test_the_sentence_says_where_the_file_ends(fear: None) -> None:
    code = 'def rule(df):\n    return known_on(df, ["VIXCLS"])["VIXCLS"] > 1\n'
    df = bars("2019-12-02", "2020-02-28")
    (said,) = outside.sentences(code, [(df, {"symbol": "AAA"})])
    assert [said] == known_on(df, ["VIXCLS"]).attrs["known"]
    # The value of 3 January is known at the end of the 4th and is used until it is 10 days old.
    assert said.startswith("VIXCLS: VIX; on 30 of 65 bars, 2019-12-03 to 2020-01-13")
    # Two versions on one market say it once; two markets say it once each.
    assert outside.sentences(code, [(df, {"symbol": "AAA"})] * 2) == [said]
    both = [(df, {"symbol": name}) for name in ("AAA", "BBB")]
    assert outside.sentences(code, both) == [f"AAA: {said}", f"BBB: {said}"]
    assert outside.sentences("def rule(df):\n    return df\n", both) == []


def test_a_series_that_cannot_be_read_again_is_a_sentence_and_no_error(fear: None) -> None:
    """The run is on record by then, so its figures must reach the owner."""
    code = 'def rule(df, coin="BTC/USD"):\n    return known_on(df, ["funding", "VIXCLS"], coin)\n'
    first, second = outside.sentences(
        code, [(bars("2019-12-02", "2020-01-31"), {"symbol": "BTC/USD"})]
    )
    assert first.startswith("funding: how far it reaches is not known. ")
    assert second.startswith("VIXCLS: VIX; on ")


def test_the_coin_that_the_code_names_is_asked_for(monkeypatch: pytest.MonkeyPatch) -> None:
    asked = []

    def known(df: pd.DataFrame, names: list[str], symbol: str | None = None) -> pd.DataFrame:
        asked.append((names, symbol))
        out = df.copy()
        out.attrs["known"] = ["said"]
        return out

    monkeypatch.setattr(outside, "known_on", known)
    code = 'def rule(df):\n    return known_on(df, ["funding"], "ETH/USD")["funding"] > 0\n'
    look = (bars("2019-12-02", "2020-01-31"), {"symbol": "BTC/USD"})
    assert outside.sentences(code, [look]) == ["said"]
    assert asked == [(["funding"], "ETH/USD")]
