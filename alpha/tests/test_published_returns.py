"""What a published effect earned before and after its publication. Every file here is made up.

The expected figures are the worked examples of the request, or a second calculation written out
plainly here. Only the test of the plain names reads the records that ship with the product.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import alpha_terminal.ideas.library as library
import numpy as np
import pandas as pd
import pytest
from alpha_terminal.context import known_on
from alpha_terminal.engine.ledger import ledger_path, read_rows
from alpha_terminal.engine.runs_table import KIND_CODES, runs_frame
from alpha_terminal.ideas.library import find_record, library_page, load_records
from alpha_terminal.ideas.published_returns import PLAIN_NAMES, published
from alpha_terminal.local_data import LocalDataError
from alpha_terminal.reports.words import FORBIDDEN_WORDS, headline_lines

WORDS = (
    "Long-short: it buys one end of all US stocks and sells the other short. Before costs. "
    "Rebuilt from today's version of the history, first known here on 2026-11-20. A retail "
    "account cannot hold it. It is background, never a signal inside a test."
)
Months = dict[str, float]


def years(rates: dict[int, float]) -> Months:
    return {f"{year}-{m:02d}": rate for year, rate in rates.items() for m in range(1, 13)}


PLANTED = years({1990: 0.02, 1991: 0.02, 1992: 0.01, 1993: 0.01, 1994: 0.005, 1995: 0.005})
PLANTED |= years({1996: 0.005})


@pytest.fixture
def folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("ALPHA_DATA_DIR", str(tmp_path / "data"))
    return tmp_path / "data" / "main" / "context" / "osap" / "portfolios"


@pytest.fixture
def records(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A library of made-up records only."""
    monkeypatch.setattr(library, "PUBLISHED_DIR", tmp_path / "library" / "published")
    monkeypatch.setattr(library, "IMPORTED_DIR", tmp_path / "library" / "imported")
    made = tmp_path / "library" / "imported" / "made-up"
    made.mkdir(parents=True)
    return made


def add_record(made: Path, signal: str, words: str = "drift") -> None:
    name = f"osap-{signal.lower()}"
    (made / f"{name}.toml").write_text(
        f"""id = "{name}"
name = "{signal}"
year_published = 1993
market = "us-equities"
idea = "Published signal: {signal} ({words})"
mechanism_claimed = "m"
data_needed = ["d"]
direction = "long-short"
holding_clock = "months"
decay_evidence = "none recorded"
can_test_today = "unknown"
tier = "imported"
[source]
authors = "Doe and Roe"
year = 1993
title = "T"
venue = "JF"
url = "https://example.org"
[imported]
project = "P"
release = "2026.10"
source_id = "{signal}"
acronym = "Other{signal}"
category = "c"
data_category = "Price"
predicted_sign = 1
sample_start = 1990
sample_end = 1991
""",
        encoding="utf-8",
    )


def store(folder: Path, signals: dict[str, Months], release: str = "2026.10") -> Path:
    parts = [
        pd.DataFrame(
            {
                "signal": signal,
                "month": pd.PeriodIndex(list(months), freq="M").to_timestamp("M").date,
                "long_short_return": list(months.values()),
            }
        )
        for signal, months in signals.items()
    ]
    table = pd.concat(parts, ignore_index=True).assign(
        published_year=1993,
        release=release,
        known_from=pd.Timestamp("2026-11-20").date(),
        known_basis="download",
    )
    path = folder / f"{release}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(path, index=False)
    told = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    path.with_suffix(".json").write_text(json.dumps(told))
    return path


@pytest.fixture
def planted(folder: Path, records: Path) -> Path:
    add_record(records, "Alpha1")
    return store(folder, {"Alpha1": PLANTED})


def row_of(text: str, start: str) -> str:
    return next(line for line in text.splitlines() if line.startswith(start))


def test_the_four_stretches_of_the_worked_example(planted: Path) -> None:
    result = published("Alpha1")
    parts = result.data["stretches"]
    assert [parts[k]["months"] for k in ("before", "sample", "between", "after")] == [0, 24, 24, 36]
    means = [parts[k]["mean"] for k in ("sample", "between", "after")]
    assert means == pytest.approx([24.0, 12.0, 6.0])
    assert result.text.splitlines()[0] == (
        "Alpha1: 18.0% a year up to and with its publication year 1993 (48 months), "
        "6.0% a year after it (36 months), so 33% is left."
    )
    assert "no month" in row_of(result.text, "Before the paper's years")
    assert "24.0%" in row_of(result.text, "The paper's own years")
    assert "12.0%" in row_of(result.text, "After them, to publication")
    assert "6.0%" in row_of(result.text, "After publication")
    assert "Doe and Roe (1993, JF)" in result.text
    assert "chose its own years after it saw them, so their mean flatters" in result.text


def kept_rows(text: str) -> list[tuple[str, str]]:
    lines = text.splitlines()
    first = next(i for i, line in enumerate(lines) if line.startswith("If this much is left"))
    cells = [line.split() for line in lines[first + 1 :] if line.endswith("%")]
    return [(c[0], c[1]) for c in cells if len(c) == 2]


def test_the_table_of_what_is_left(planted: Path) -> None:
    plain = [("100%", "18.0%"), ("75%", "13.5%"), ("50%", "9.0%"), ("25%", "4.5%"), ("0%", "0.0%")]
    text = published("Alpha1").text
    assert kept_rows(text) == plain
    assert row_of(text, "Really left").split() == ["Really", "left:", "33%", "6.0%"]
    assert "McLean and Pontiff (2016, Journal of Finance 71(1))" in text
    with_own = published("Alpha1", keep=0.6)
    assert kept_rows(with_own.text) == [*plain[:2], ("60%", "10.8%"), *plain[2:]]
    assert with_own.data["before"] == published("Alpha1").data["before"]


@pytest.mark.parametrize("keep", [-0.1, 60, math.nan])
def test_a_share_that_is_no_share_gives_one_sentence(planted: Path, keep: float) -> None:
    assert published("Alpha1", keep=keep).text == "keep is a share from 0 to 1, such as 0.6."
    assert read_rows() == []


def test_months_before_the_papers_years_are_shown_and_counted(folder: Path, records: Path) -> None:
    add_record(records, "Alpha2")
    store(folder, {"Alpha2": years({1989: 0.04}) | PLANTED})
    data = published("alpha2").data
    assert data["stretches"]["before"]["months"] == 12
    assert data["stretches"]["before"]["mean"] == pytest.approx(48.0)
    assert (data["before"]["months"], data["before"]["mean"]) == (60, pytest.approx(24.0))


def plain_error(returns: list[float]) -> float:
    """Newey and West (1987) with 6 lags, written out."""
    n, mean = len(returns), sum(returns) / len(returns)
    long_run = 0.0
    for t in range(n):
        for s in range(n):
            if abs(t - s) <= 6:
                weight = 1 - abs(t - s) / 7
                long_run += weight * (returns[t] - mean) * (returns[s] - mean) / n
    return math.sqrt(long_run / n)


def seeded(seed: int) -> Months:
    months = pd.period_range("1985-01", "2012-12", freq="M").astype(str)
    return dict(zip(months, np.random.default_rng(seed).normal(0.006, 0.04, 336), strict=True))


def test_seeded_signals_equal_a_direct_calculation(folder: Path, records: Path) -> None:
    signals = {f"Seed{n}": seeded(n) for n in (1, 2, 3)}
    for signal in signals:
        add_record(records, signal)
    store(folder, signals)
    for signal, months in signals.items():
        data = published(signal).data
        before = [r for m, r in months.items() if m <= "1993-12"]
        after = [r for m, r in months.items() if m > "1993-12"]
        for part, own in ((data["before"], before), (data["after"], after)):
            mean = math.fsum(own) / len(own) * 1200
            assert part["mean"] == pytest.approx(mean, abs=1e-12)
            assert part["error"] == pytest.approx(plain_error(own) * 1200, rel=1e-9)
            half = 1.96 * plain_error(own) * 1200
            assert part["range"] == pytest.approx((mean - half, mean + half))
            assert part["above"] == pytest.approx(100 * sum(r > 0 for r in own) / len(own))
            assert part["spread"] == pytest.approx(np.std(own, ddof=1) * math.sqrt(12) * 100)
        recent = [r for m, r in months.items() if m >= "2003-01"]
        assert data["last_10_years"]["months"] == len(recent) == 120
        assert data["last_10_years"]["mean"] == pytest.approx(np.mean(recent) * 1200)
        nineties = [r for m, r in months.items() if m.startswith("199")]
        assert data["decades"]["1990s"]["mean"] == pytest.approx(np.mean(nineties) * 1200)
        assert list(data["decades"]) == ["1980s", "1990s", "2000s", "2010s"]


def test_december_of_the_publication_year_is_before_and_january_after(
    folder: Path, records: Path
) -> None:
    add_record(records, "Alpha1")
    store(folder, {"Alpha1": {"1993-12": 0.01, "1994-01": 0.03}})
    result = published("Alpha1")
    assert (result.data["before"]["months"], result.data["after"]["months"]) == (1, 1)
    assert result.data["before"]["mean"] == pytest.approx(12.0)
    assert result.data["after"]["mean"] == pytest.approx(36.0)
    # One month has no spread and no error, and a range of no width would mislead.
    assert result.data["after"]["range"] is None
    assert "not defined" in row_of(result.text, "After publication")


def test_missing_months_are_counted_and_not_filled(folder: Path, records: Path) -> None:
    add_record(records, "Alpha1")
    holes = {m: r for m, r in PLANTED.items() if m not in ("1990-05", "1994-02")}
    store(folder, {"Alpha1": holes | {"1995-03": math.nan}})
    result = published("Alpha1")
    assert result.data["missing"] == 3
    assert "3 months are missing between its first and its last month; none is filled." in (
        result.text
    )
    assert result.data["stretches"]["after"]["months"] == 34


def test_without_a_month_after_publication_nothing_is_compared(folder: Path, records: Path) -> None:
    add_record(records, "Alpha1")
    store(folder, {"Alpha1": {m: r for m, r in PLANTED.items() if m < "1993-06"}})
    result = published("Alpha1", keep=0.5)
    assert "no month after it, so nothing is compared" in result.text.splitlines()[0]
    assert "no month" in row_of(result.text, "After publication")
    assert "If this much is left" not in result.text
    assert result.data["left_pct"] is None
    assert WORDS in result.text


def test_without_a_month_up_to_publication_nothing_is_compared(folder: Path, records: Path) -> None:
    add_record(records, "Alpha1")
    store(folder, {"Alpha1": {m: r for m, r in PLANTED.items() if m > "1994"}})
    first = published("Alpha1").text.splitlines()[0]
    assert first == (
        "Alpha1: no month up to and with its publication year 1993, "
        "6.0% a year after it (36 months), so nothing is compared."
    )


def test_a_loss_before_publication_leaves_no_share(folder: Path, records: Path) -> None:
    add_record(records, "Alpha1")
    store(folder, {"Alpha1": years({1993: -0.01, 1994: 0.01})})
    result = published("Alpha1")
    assert result.data["left_pct"] is None
    assert "the share left is not defined" in result.text.splitlines()[0]
    assert "not defined" in row_of(result.text, "Really left")


def test_later_months_change_no_earlier_stretch(folder: Path, records: Path) -> None:
    add_record(records, "Alpha1")
    store(folder, {"Alpha1": PLANTED})
    first = published("Alpha1").data
    store(folder, {"Alpha1": PLANTED | years({1997: -0.2})})
    second = published("Alpha1").data
    assert second["before"] == first["before"]
    assert second["after"] != first["after"]
    for name in ("before", "sample", "between"):
        assert second["stretches"][name] == first["stretches"][name]


def test_new_months_name_the_first_run(folder: Path, records: Path) -> None:
    add_record(records, "Alpha1")
    said = "The same test was made before on older bars: run 1 on"
    store(folder, {"Alpha1": PLANTED})
    assert said not in published("Alpha1").text
    store(folder, {"Alpha1": PLANTED | years({1997: -0.2})})
    assert said in published("Alpha1").text


def test_the_newest_file_of_the_folder_is_read(folder: Path, records: Path) -> None:
    add_record(records, "Alpha1")
    for release, rate in (("2026.9", 0.01), ("2026.10", 0.02), ("2025.12", 0.03)):
        store(folder, {"Alpha1": years({1993: rate})}, release)
    result = published("Alpha1")
    assert result.data["before"]["mean"] == pytest.approx(24.0)
    assert "release 2026.10" in result.text


def test_a_changed_and_a_missing_file_give_one_sentence_each(planted: Path) -> None:
    planted.write_bytes(planted.read_bytes() + b"x")
    text = published("Alpha1").text
    assert text.endswith("changed since it was stored, so it is not used.") and "\n" not in text
    planted.unlink()
    text = published("Alpha1").text
    assert text.startswith("This computer has no file of published returns") and "\n" not in text
    assert read_rows() == []


def test_a_record_without_a_month_in_the_file_says_so(planted: Path, records: Path) -> None:
    add_record(records, "Gone")
    assert published("gone").text == "The file of release 2026.10 holds no month of Gone."


def test_several_that_fit_are_listed_and_none_is_picked(folder: Path, records: Path) -> None:
    for n in range(12):
        add_record(records, f"Drift{n:02d}", "earnings drift")
    add_record(records, "Other", "quality")
    store(folder, {"Other": PLANTED})
    text = published("earnings DRIFT").text
    assert text.count("Published signal: Drift") == 10
    assert "12 published effects fit" in text and "Name one" in text
    assert published("quality").data["signal"] == "Other"
    assert len(read_rows()) == 1


def test_no_fit_gives_one_sentence_with_near_names(planted: Path) -> None:
    text = published("Alpah1").text
    assert "Alpha1" in text and "\n" not in text
    assert "\n" not in published("zzzzqqqq" * 500).text
    assert len(published("zzzzqqqq" * 500).text) < 300


def test_the_plain_names_are_in_the_library(folder: Path) -> None:
    wanted = {
        "momentum": "Mom12m",
        "value": "BM",
        "size": "Size",
        "reversal": "STreversal",
        "52-week high": "High52",
    }
    assert wanted == PLAIN_NAMES
    ids = [r.imported.source_id for r in load_records("imported")]
    assert len({i.casefold() for i in ids}) == 212
    store(folder, {signal: PLANTED for signal in wanted.values()})
    for name, signal in wanted.items():
        assert signal in ids
        assert published(name.upper()).data["signal"] == signal


def test_every_record_has_the_years_the_stretches_need() -> None:
    for record in load_records("imported"):
        facts = record.imported
        assert facts.sample_start <= facts.sample_end < record.year_published, record.id


def test_the_words_stand_in_every_answer_and_no_word_grades(folder: Path) -> None:
    long = {str(m): r for m, r in zip(pd.period_range("1926-01", "2025-12", freq="M"),
            np.random.default_rng(5).normal(-0.1, 0.9, 1200), strict=True)}  # fmt: skip
    signals = [r.imported.source_id for r in load_records("imported")]
    store(folder, {signal: long for signal in signals})
    for signal in (max(signals, key=len), "Mom12m"):
        text = str(published(signal, keep=0.6))
        assert WORDS in text
        assert len(text) < 3000
        assert not set(FORBIDDEN_WORDS) & set(text.lower().replace(".", " ").split())


def test_one_call_is_one_row_on_its_own_market(planted: Path) -> None:
    assert "Recorded as run 1." in published("Alpha1").text
    (row,) = read_rows()
    assert (row["source"], row["kind"]) == ("published", "published")
    assert (row["market"], row["variants"]) == ("PUBLISHED:Alpha1|1mo", 1)
    first, last = (pd.Timestamp(row[k], unit="s").date() for k in ("bars_from", "bars_to"))
    assert (str(first), str(last), row["bar_count"]) == ("1990-01-31", "1996-12-31", 84)
    assert row["costs"]["on"] is False
    # The list of numbers is frozen, so the kind is named by its own column.
    frame = runs_frame([row])
    assert "published" not in KIND_CODES and frame["kind"].isna().all()
    assert frame["k_published"].tolist() == [1.0]
    assert headline_lines(row)[0] == "Last run: run 1, Published, PUBLISHED:Alpha1 1mo."
    published("Alpha1", keep=0.6)
    assert read_rows()[1]["look_key"] == row["look_key"]


def test_a_second_call_names_the_first_and_adds_no_try(planted: Path) -> None:
    first, second = published("Alpha1"), published("Alpha1")
    assert first.text.splitlines()[-1] == "Recorded as run 1."
    today = read_rows()[0]["recorded_at"][:10]
    assert second.text.splitlines()[-1] == (
        f"The same test was made before: run 1 on {today}, on bars to 1996-12-31. "
        "The same look as run 1, so no new try (run 2)."
    )
    assert second.text.splitlines()[:-1] == first.text.splitlines()[:-1]


def test_a_ledger_that_cannot_be_written_withholds_nothing(planted: Path) -> None:
    ledger_path().parent.mkdir(parents=True)
    ledger_path().write_text("damaged")
    text = published("Alpha1").text
    assert "\nNot recorded; not in the try count. The run ledger could not be written: " in text
    assert "so 33% is left" in text and "made before" not in text


def test_no_way_into_a_test(planted: Path) -> None:
    result = published("Alpha1")
    json.dumps(result.data)  # plain figures only: no table and no column to join
    assert "1993-12" not in json.dumps(result.data)
    bars = pd.DataFrame({"ts": [0, 86_400], "close": 1.0})
    with pytest.raises(LocalDataError):
        known_on(bars, ["Alpha1"])


@pytest.mark.parametrize(
    ("name", "doi"),
    [
        ("turn-of-the-month", "10.1016/j.frl.2024.106461"),
        ("halloween-effect", "10.2469/faj.v69.n4.4"),
        ("crypto-momentum", "10.1007/s11408-025-00474-9"),
    ],
)
def test_the_three_records_hold_the_later_work(name: str, doi: str) -> None:
    record = find_record(name)
    assert f"doi {doi}" in record.decay_evidence
    assert record.decay_evidence in library_page(record)
