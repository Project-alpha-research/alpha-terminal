"""What happens after insiders buy: made-up Form 4s, one stock alone and a library of stocks."""

from __future__ import annotations

from collections.abc import Callable
from datetime import timedelta

import numpy as np
import pandas as pd
import pytest
from alpha_terminal import owner_settings
from alpha_terminal.company import events, filings, insiders, many
from alpha_terminal.company.events import company_event_days
from alpha_terminal.company.insiders import insider_buys
from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.markets.bars import CleanBars, Pacer
from alpha_terminal.markets.universe import Market
from alpha_terminal.research.bars_store import refresh
from alpha_terminal.setup_lab import event_days
from alpha_terminal.terminal_api import TerminalApi
from sec_companies import Companies
from sec_wire import CONTACT, FORM4

WEEKDAYS = pd.bdate_range("2024-01-02", "2024-12-31")
DOLLARS = pd.date_range("2024-01-01", periods=300)


def form(number: int, moment: str) -> tuple:
    return (number, "4", moment[:10], f"{moment[:10]}T{moment[11:]}:00.000Z", "", f"{number}.xml")


def flat(days: pd.DatetimeIndex) -> pd.DataFrame:
    prices = {"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0, "volume": 1000.0}
    return pd.DataFrame({"ts": days.as_unit("s").asi8, **prices})


@pytest.fixture
def sec(monkeypatch: pytest.MonkeyPatch) -> Callable[..., Companies]:
    owner_settings.save_sec_contact(CONTACT)

    def make(lists: dict[str, list[tuple]], codes: dict[int, str] | None = None) -> Companies:
        wire = Companies(lists)
        numbers = {row[0] for rows in lists.values() for row in rows}
        wire.documents = {
            f"{n}.xml": FORM4.format(who=n, code=(codes or {}).get(n, "P")) for n in numbers
        }
        for module in (events, many, insiders):
            monkeypatch.setattr(module, "SecClient", wire.client)
        monkeypatch.setattr(insiders, "monotonic", lambda: wire.now)
        return wire

    return make


@pytest.fixture
def bars(monkeypatch: pytest.MonkeyPatch) -> pd.DataFrame:
    frame = flat(WEEKDAYS)
    monkeypatch.setattr(events, "read_bars", lambda symbol, **_: frame.copy())
    return frame


def documents(wire: Companies) -> int:
    return sum(url.endswith(".xml") for url in wire.calls)


def day(ts: int) -> str:
    return f"{pd.Timestamp(ts, unit='s'):%Y-%m-%d}"


# One stock


def test_a_purchase_counts_from_the_evening_its_form_was_public(sec, bars) -> None:
    # 18:30 in New York on Friday 26 January is 23:30 UTC; the trade was on the 25th.
    sec({"AAA": [form(1, "2024-01-26 23:30")]})
    before = len(read_rows())
    got = company_event_days("AAA", "insiders")
    (event,) = got.data["events"]
    assert (day(event["match_ts"]), day(event["entry_ts"])) == ("2024-01-26", "2024-01-29")
    text = str(got)
    assert "Counted from the day the form was public, not from the day of the purchase." in text
    assert "Forms with a purchase by an insider: 1" in text
    assert len(text) < 3000
    assert len(read_rows()) == before + 1
    assert read_rows()[-1]["options"]["event"] == "insiders"


def test_two_purchases_in_one_form_are_one_moment(sec, bars) -> None:
    wire = sec({"AAA": [form(1, "2024-01-26 23:30")]})
    one = wire.documents["1.xml"]
    start = one.index("<nonDerivativeTransaction>")
    end = one.index("</nonDerivativeTable>")
    wire.documents["1.xml"] = one[:end] + one[start:end] + one[end:]
    got = company_event_days("AAA", "insiders")
    assert got.data["found"] == 1


def test_planned_purchases_and_large_owners_are_counted(sec, bars) -> None:
    wire = sec({"AAA": [form(1, "2024-01-26 21:30"), form(2, "2024-03-26 21:30")]})
    wire.documents["1.xml"] = wire.documents["1.xml"].replace("<aff10b5One>0<", "<aff10b5One>1<")
    wire.documents["2.xml"] = wire.documents["2.xml"].replace(
        "<isDirector>1</isDirector>", "<isTenPercentOwner>1</isTenPercentOwner>"
    )
    text = str(company_event_days("AAA", "insiders"))
    assert "The study uses 2." in text
    assert (
        "Of these forms, 1 under a plan made earlier (marked since April 2023 only) and 1 of a "
        "10% owner, which is often a fund; both stay in." in text
    )


def test_three_insiders_are_one_event_and_a_later_purchase_changes_none(sec, bars) -> None:
    days = ("2024-02-01", "2024-02-06", "2024-02-20", "2024-02-22")
    forms = [form(n, f"{d} 21:30") for n, d in enumerate(days, 1)]
    wire = sec({"AAA": forms})
    first = company_event_days("AAA", "3 insiders").data["events"]
    assert [day(e["match_ts"]) for e in first] == ["2024-02-20"]
    more = [form(n, f"2024-09-{n:02} 21:30") for n in (10, 11, 12)]
    wire.lists["AAA"] += more
    wire.documents |= {row[5]: FORM4.format(who=row[0], code="P") for row in more}
    for kept in filings._folder("0000000001").iterdir():
        kept.unlink()
    later = company_event_days("AAA", "3 insiders").data["events"]
    assert later[: len(first)] == first
    assert [day(e["match_ts"]) for e in later] == ["2024-02-20", "2024-09-12"]


def test_a_cluster_at_the_edge_of_what_was_read_is_told(sec, bars) -> None:
    forms = [form(n, f"2024-06-{n:02} 21:30") for n in (3, 4, 5, 6)]
    sec({"AAA": forms})
    text = str(company_event_days("AAA", "3 insiders", seconds=0.9))
    assert "Ask again for the older ones (1 form)." in text
    assert "An event in the first 30 days of this part can be missing." in text
    assert "can be missing" not in str(company_event_days("AAA", "3 insiders"))


def test_a_purchase_without_its_time_is_used_later_and_that_is_said(sec, bars) -> None:
    wire = sec({"AAA": [form(1, "2024-01-25 21:30"), form(2, "2024-03-26 20:30")]})
    # The list shows the first in New York time: read as UTC it would be 5 hours too early.
    wire.listed = {1: "2024-01-25T16:30:00.000Z"}
    wire.headers = {1: None}
    got = company_event_days("AAA", "insiders")
    assert [day(e["match_ts"]) for e in got.data["events"]] == ["2024-01-26", "2024-03-26"]
    assert "The SEC gave no time for 1 form." in str(got)
    assert "never too early, but up to one trading day late" in str(got)


def test_grants_alone_give_no_figure_and_no_row(sec, bars) -> None:
    sec({"AAA": [form(1, "2024-01-26 23:30"), form(2, "2024-02-26 23:30")]}, {1: "A", 2: "M"})
    before = read_rows()
    got = company_event_days("AAA", "insiders")
    assert str(got) == "No purchase by an insider in 2 forms since 2024-01-26."
    assert got.data["horizons"] == {}
    assert read_rows() == before


def test_two_buyers_are_no_event_of_three(sec, bars) -> None:
    sec({"AAA": [form(1, "2024-01-26 23:30"), form(2, "2024-02-02 23:30")]})
    before = read_rows()
    text = str(company_event_days("AAA", "3 insiders"))
    assert "2 purchases by insiders in 2 forms since 2024-01-26" in text
    assert "never 3 different people within 30 days" in text
    assert read_rows() == before


def test_without_a_form_4_the_answer_is_unknown(sec, bars) -> None:
    sec({"AAA": []})
    before = read_rows()
    text = str(company_event_days("AAA", "insiders"))
    assert "unknown" in text and "No purchase" not in text and "none" not in text
    assert read_rows() == before


def test_what_the_company_bought_itself_is_no_purchase_by_its_insiders(sec, bars) -> None:
    wire = sec({"AAA": [form(1, "2024-01-26 21:30"), form(2, "2024-03-26 20:30")]})
    wire.documents["2.xml"] = wire.documents["2.xml"].replace("ISSUER", "0000000009")
    # The newest form alone says nothing yet, and never "no purchase".
    text = str(company_event_days("AAA", "insiders", seconds=0.1))
    assert "Purchases by insiders of AAA are not known yet after 1 form. Forms read back" in text
    assert "No purchase" not in text
    got = company_event_days("AAA", "insiders")
    assert [day(e["match_ts"]) for e in got.data["events"]] == ["2024-01-26"]
    assert "1 form left out: the SEC lists what a company files itself too, and it tells of" in (
        str(got)
    )
    # With such forms alone there is no answer at all.
    wire.lists["AAA"].pop(0)
    for kept in filings._folder("0000000001").iterdir():
        kept.unlink()
    before = read_rows()
    text = str(company_event_days("AAA", "insiders"))
    assert "are unknown: the SEC's list holds no Form 4 about its stock." in text
    assert read_rows() == before


def test_with_time_for_one_form_the_text_names_the_day(sec, bars) -> None:
    forms = [form(n, f"2024-0{n}-05 21:30") for n in (2, 4, 6)]
    wire = sec({"AAA": forms})
    got = company_event_days("AAA", "insiders", seconds=0.1)
    text = str(got)
    assert documents(wire) == 1
    assert "Forms read back to 2024-06-05. Ask again for the older ones (2 forms)." in text
    assert day(got.data["bars_from"]) == "2024-06-05"
    # A server that refuses the next form is told, with what was read before it.
    wire.status = 403
    assert "server refused the request" in str(company_event_days("AAA", "insiders"))
    wire.status, wire.calls = 200, wire.calls[:-1]
    # The next call reads the other two and not the first again.
    full = company_event_days("AAA", "insiders")
    assert documents(wire) == 3
    assert "Ask again" not in str(full)
    assert day(full.data["bars_from"]) == "2024-02-05"


def test_no_purchase_is_not_said_of_forms_that_were_not_read(sec, bars) -> None:
    wire = sec({"AAA": [form(n, f"2024-0{n}-05 21:30") for n in (2, 4)]}, {4: "A"})
    text = str(company_event_days("AAA", "insiders", seconds=0.1))
    assert text == (
        "No purchase by an insider in 1 form since 2024-04-05. Forms read back to 2024-04-05. "
        "Ask again for the older ones (1 form)."
    )
    for kept in (filings._folder("documents")).iterdir():
        kept.unlink()
    wire.status = 403
    refused = str(company_event_days("AAA", "insiders"))
    assert "refused" in refused and "purchase" not in refused


def test_a_contact_that_was_removed_is_said_and_no_form_counts_as_read(sec, bars) -> None:
    wire = sec({"AAA": [form(1, "2024-01-26 23:30")]})
    filings.load_filings("AAA", wire.client())
    owner_settings.save_sec_contact("")
    asked = len(wire.calls)
    assert str(company_event_days("AAA", "insiders")) == owner_settings.SEC_CONTACT_MISSING
    assert len(wire.calls) == asked


def test_the_bars_can_come_from_my_data(sec, monkeypatch) -> None:
    sec({"AAA": [form(1, "2024-01-26 23:30")]})
    asked = {}

    def read(symbol: str, **more) -> pd.DataFrame:
        asked.update(more)
        return flat(WEEKDAYS)

    monkeypatch.setattr(events, "read_bars", read)
    got = event_days("AAA", "Insiders", my_data=True, seed=11)
    assert asked["my_data"] is True
    assert asked["call"] == 'event_days("AAA", "insiders", my_data=True)'
    assert got.data["seed"] == 11


def test_the_call_the_owner_uses_knows_both_events(sec, bars) -> None:
    sec({"AAA": [form(n, f"2024-01-{25 + n} 21:30") for n in (1, 4, 5)]})
    assert event_days("AAA", "insiders").data["event"] == "insiders"
    assert event_days("AAA", "3 Insiders").data["event"] == "3 insiders"


# The library


def fill(*symbols: str, gains: dict[str, int] | None = None, close: float = 110.0) -> None:
    """Flat daily bars; `gains` names the one bar on which a stock closes at `close`."""
    known = {}
    for symbol in symbols:
        frame = flat(DOLLARS).drop(columns="ts").set_axis(DOLLARS)
        if symbol in (gains or {}):
            frame.iloc[(gains or {})[symbol], frame.columns.get_loc("close")] = close
        known[Market(symbol, "stock")] = CleanBars(frame, 0, {})
    today = DOLLARS[-1].date() + timedelta(days=1)
    refresh(TerminalApi(), list(known), Pacer(), today=today, known=known)


def buys(bar: int, first: int) -> list[tuple]:
    """Three people buy on three days in a row; the third form is public on `bar`."""
    return [form(first + n, f"{DOLLARS[bar - 2 + n]:%Y-%m-%d} 21:30") for n in range(3)]


def test_only_complete_companies_are_in_the_figures(sec) -> None:
    fill("AAA", "BBB", gains={"AAA": 120})
    wire = sec({"AAA": buys(100, 1), "BBB": buys(100, 11)})
    before = len(read_rows())
    # The tickers, the two lists, and the forms of AAA with their headers: 9 requests, 0.2 s apart.
    got = insider_buys(seconds=1.4)
    assert str(got).splitlines()[0] == "1 of 2 companies are complete. Ask again for more."
    row = got.data["horizons"][20]
    assert (row["n"], row["markets"]) == (1, 1)
    assert row["mean"] == pytest.approx(0.10 - 0.002)
    assert "by symbol, so a first answer covers a part of the list and not a random one" in str(got)
    rows = read_rows()
    assert len(rows) == before + 1
    assert (rows[-1]["kind"], rows[-1]["variants"]) == ("setup_many", 1 * 2)
    # Asked again: AAA is not read twice, and BBB is complete.
    done = documents(wire)
    second = insider_buys()
    assert str(second).splitlines()[0] == "2 of 2 companies are complete."
    assert read_rows()[-1]["variants"] == 2 * 2
    assert documents(wire) == 6 and done >= 3
    # All on disk: no time and no request is needed.
    asked = len(wire.calls)
    third = insider_buys(seconds=0)
    assert len(wire.calls) == asked
    assert third.data["horizons"] == second.data["horizons"]


def test_the_same_call_again_names_the_first_run_and_adds_no_try(sec) -> None:
    fill("AAA", "BBB", gains={"AAA": 120})
    sec({"AAA": buys(100, 1), "BBB": buys(100, 11)})
    first, second = insider_buys(), insider_buys()
    run, again = first.data["run_id"], second.data["run_id"]
    assert "was made before" not in str(first)
    assert f"Recorded as run {run}, 4 tries." in str(first)
    assert str(second).count(f"The same test was made before: run {run} on ") == 1
    assert f"The same look as run {run}, so no new try (run {again})." in str(second)
    assert "4 tries" not in str(second)
    assert second.data["horizons"] == first.data["horizons"]


def test_a_company_read_in_part_is_left_out_and_read_on_by_the_next_call(sec) -> None:
    fill("AAA", "BBB", "CCC")
    wire = sec({"AAA": buys(100, 1), "BBB": buys(100, 11), "CCC": buys(100, 21)})
    first = insider_buys(seconds=2.3)
    assert 3 < (done := documents(wire)) < 6
    assert str(first).startswith("1 of 3 companies are complete. Ask again for more.")
    assert [m["symbol"] for m in first.data["per_market"]] == ["AAA"]
    wire.status = 403
    text = str(insider_buys())
    assert documents(wire) == done + 1
    assert text.count("refused the request") == 1
    wire.status = 200
    assert str(insider_buys()).startswith("3 of 3 companies are complete.")
    assert documents(wire) == 9 + 1


def test_weekly_purchases_are_spaced_and_not_joined_into_one(sec) -> None:
    fill("AAA")
    bought = [100, 106, 112, 118, 124]
    sec({"AAA": [form(n, f"{DOLLARS[b]:%Y-%m-%d} 21:30") for n, b in enumerate(bought, 1)]})
    got = insider_buys("any", horizons=(5,), commission_pct=-1)
    assert got.data["per_market"][0]["match_bars"] == [100, 112, 124]
    assert "The figures use 3 of these events;" in str(got)
    assert "The option commission_pct was -1" in str(got)
    assert "3 matches are too few for a range: stocks h=5" in str(got)
    assert "lookahead" not in got.data


def test_any_purchase_and_the_companies_without_one(sec) -> None:
    fill("AAA", "BBB", "CCC", "ZZZ")
    sec(
        {"AAA": [form(1, f"{DOLLARS[100]:%Y-%m-%d} 21:30")], "BBB": buys(90, 11), "CCC": []},
        {11: "A", 12: "A", 13: "A"},
    )
    got = insider_buys("any", horizons=(20,))
    text = str(got)
    assert text.splitlines()[0] == "2 of 4 companies are complete. 2 are unknown."
    assert "1 form with a purchase; 1 company without any" in text
    assert got.data["horizons"][20]["n"] == 1
    assert "survivors only" in text and "0.10% a side" in text
    assert "Lakonishok and Lee 2001" in text
    assert len(text) < 3000


def test_a_fault_in_the_bars_is_said_and_many_horizons_keep_the_text_short(sec) -> None:
    fill("AAA", "BBB", gains={"BBB": 120}, close=300.0)
    sec({"AAA": buys(100, 1), "BBB": buys(100, 11)})
    text = str(insider_buys())
    assert "1 of 2 markets has a one-day move" in text and "BBB (" in text
    many_horizons = insider_buys(horizons=range(5, 45))
    assert len(many_horizons.data["horizons"]) == 40
    assert len(str(many_horizons)) < 3000
    assert "more horizons are left out; they are in .data." in str(many_horizons)


def test_a_company_whose_forms_are_all_about_others_is_unknown(sec) -> None:
    fill("AAA", "BBB")
    wire = sec({"AAA": buys(100, 1), "BBB": buys(100, 11)})
    for n in (11, 12, 13):
        wire.documents[f"{n}.xml"] = wire.documents[f"{n}.xml"].replace("ISSUER", "0000000009")
    wire.documents["1.xml"] = wire.documents["1.xml"].replace("ISSUER", "0000000009")
    got = insider_buys("any", horizons=(20,))
    text = str(got)
    assert text.splitlines()[0] == "1 of 2 companies are complete. 1 is unknown."
    assert [m["symbol"] for m in got.data["per_market"]] == ["AAA"]
    assert "2 forms with a purchase; 0 companies without any" in text
    assert "1 form left out: " in text


def test_without_a_complete_company_there_are_no_figures(sec) -> None:
    fill("AAA")
    sec({"AAA": buys(100, 1)})
    before = read_rows()
    got = insider_buys(seconds=0.3)
    assert str(got).splitlines()[0] == "0 of 1 companies are complete. Ask again for more."
    assert "mean" not in str(got) and got.data["horizons"] == {}
    assert read_rows() == before


def test_a_server_that_refuses_ends_the_reading(sec) -> None:
    fill("AAA", "BBB", "CCC")
    wire = sec({"AAA": buys(100, 1), "BBB": buys(100, 11), "CCC": buys(100, 21)})
    many.filings_of(["AAA", "BBB", "CCC"], 100)
    wire.status = 403
    text = str(insider_buys())
    assert documents(wire) == 1
    assert text.count("refused the request") == 1
    assert text.startswith("0 of 3 companies are complete. Ask again for more.")


def test_no_purchase_at_all_is_said_and_writes_no_row(sec) -> None:
    fill("AAA")
    sec({"AAA": buys(100, 1)}, {1: "A", 2: "A", 3: "A"})
    before = read_rows()
    text = str(insider_buys())
    assert "1 of 1 companies are complete." in text
    assert "No such event in their 3 forms, so there are no figures." in text
    assert read_rows() == before


def test_a_form_without_its_time_is_said_for_the_library_too(sec) -> None:
    fill("AAA")
    wire = sec({"AAA": buys(100, 1)})
    wire.headers = {3: None}
    got = insider_buys()
    assert "The SEC gave no time for 1 form." in str(got)
    # Known only from the end of its filing day in New York, which is 05:00 or 04:00 UTC.
    assert got.data["per_market"][0]["match_bars"] == [101]


def test_a_later_purchase_changes_no_earlier_match(sec) -> None:
    fill("AAA", "BBB")
    wire = sec({"AAA": buys(100, 1), "BBB": buys(100, 11)})
    first = insider_buys().data["per_market"]
    more = buys(200, 31)
    wire.lists["AAA"] += more
    wire.documents |= {row[5]: FORM4.format(who=row[0], code="P") for row in more}
    for kept in filings._folder("0000000001").iterdir():
        kept.unlink()
    later = insider_buys().data["per_market"]
    assert later[0]["match_bars"][:1] == first[0]["match_bars"] == [100]
    assert later[0]["match_bars"] == [100, 200]
    assert np.allclose(
        later[0]["horizons"][20]["returns"][0], first[0]["horizons"][20]["returns"][0]
    )


def test_a_wrong_kind_or_horizon_is_one_sentence(sec) -> None:
    assert '"cluster" or "any"' in str(insider_buys("some"))
    assert "1 or more" in str(insider_buys(horizons=()))
