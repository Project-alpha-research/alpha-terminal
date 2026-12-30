"""The blind eye test: pairs of charts of one setup, and the page where the owner picks.

The library is six made-up random walks, written by its own `refresh` in a temporary state folder.
A volume of 7 marks the bars where the made-up setup is there, so the test knows every match, and
the prices around it hold no sign of it.
"""

from __future__ import annotations

import json
import re
import sys
from collections.abc import Mapping
from datetime import date
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.launcher import build_app
from alpha_terminal.markets.bars import CleanBars, Pacer
from alpha_terminal.markets.universe import Market
from alpha_terminal.research.bars_store import refresh
from alpha_terminal.setup_lab import SetupLabError, eye_score, eye_test
from alpha_terminal.terminal_api import TerminalApi
from fastapi.testclient import TestClient

SETUP_VOLUME = 7.0
MATCHES = [60 + 70 * k for k in range(12)]
BARS = 60 + 70 * 12
DAYS = pd.date_range(end="2026-12-07", periods=BARS)
SYMBOLS = [f"QZ{letter}W/USD" for letter in "ABCDEF"]
OWN_PAGE = {"Origin": "http://127.0.0.1", "Sec-Fetch-Site": "same-origin"}
PRICES = ["open", "high", "low", "close"]


@pytest.fixture(autouse=True)
def own_state(state: Path) -> None:
    """The bars library, the eye tests and the ledger of each test are its own."""


@pytest.fixture
def client() -> TestClient:
    return TestClient(build_app(), base_url="http://127.0.0.1", headers=OWN_PAGE)


def rule(df: pd.DataFrame) -> pd.Series:
    return df.volume == SETUP_VOLUME


def walk(seed: int, matches: list[int] = MATCHES, days: pd.DatetimeIndex = DAYS) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, len(days))))
    opened = np.r_[100.0, close[:-1]] * (1 + rng.normal(0, 0.005, len(days)))
    high = np.maximum(opened, close) * (1 + rng.uniform(0.001, 0.02, len(days)))
    low = np.minimum(opened, close) * (1 - rng.uniform(0.001, 0.02, len(days)))
    volume = np.full(len(days), 1000.0)
    volume[matches] = SETUP_VOLUME
    frame = {"open": opened, "high": high, "low": low, "close": close, "volume": volume}
    return pd.DataFrame(frame, index=days)


def library(matches: list[int] = MATCHES) -> dict[str, pd.DataFrame]:
    return {symbol: walk(seed, matches) for seed, symbol in enumerate(SYMBOLS)}


def fill(frames: Mapping[str, pd.DataFrame], today: date = date(2026, 12, 8)) -> None:
    known = {Market(symbol, "stock"): CleanBars(frame, 0, {}) for symbol, frame in frames.items()}
    refresh(TerminalApi(), list(known), Pacer(), today=today, known=known)


def run(**options):
    return eye_test(rule, **{"name": "pullback", **options})


def files(state: Path, test_id: str) -> tuple[list[dict], dict]:
    folder = state / "eye-tests"
    page, key = (folder / f"{test_id}.{kind}.json" for kind in ("page", "key"))
    return json.loads(page.read_text()), json.loads(key.read_text())


def bar_of(chart: dict) -> int:
    return int(DAYS.as_unit("s").asi8.tolist().index(chart["ts"]))


def path(test_id: str) -> str:
    return f"/api/alpha/eye-test/{test_id}"


def answer(client: TestClient, test_id: str, pair: int, side: str):
    return client.post(f"{path(test_id)}/answer", json={"pair": pair, "side": side})


def test_the_page_the_text_and_the_page_file_give_nothing_away(state: Path, client) -> None:
    fill(library())
    result = run(pairs=30)
    pairs, key = files(state, result.data["id"])
    source = client.get(path(result.data["id"]))
    assert source.status_code == 200
    assert source.headers["content-type"].startswith("text/html")
    assert len(pairs) == len(key["pairs"]) == 30
    assert [set(pair) for pair in pairs] == [{"n", "left", "right"}] * 30
    assert [pair["n"] for pair in pairs] == list(range(1, 31))
    charts = [pair[side] for pair in key["pairs"] for side in ("left", "right")]
    secrets = {symbol for s in SYMBOLS for symbol in (s, s.removesuffix("/USD"))}
    for chart in charts:
        gain = chart["return"]
        secrets |= {str(chart["ts"]), str(abs(gain))[:8], f"{100 * gain:+.2f}%"}
    for shown in (source.text, str(result), json.dumps(pairs)):
        assert not [secret for secret in secrets if secret in shown]
        assert not re.search(r"\d{4}-\d{2}-\d{2}", shown)
    assert "pullback" not in source.text
    assert 'Eye test "pullback" (seed 7): 30 pairs from 6 markets' in str(result)
    assert f"http://127.0.0.1:9{path(result.data['id'])}" in str(result)
    assert re.fullmatch(r"[0-9a-f]{8}", result.data["id"])
    assert read_rows() == []


def test_a_chart_is_sixty_bars_and_holds_no_word_and_no_later_bar(state: Path) -> None:
    fill(library())
    pairs, _ = files(state, run().data["id"])
    for svg in (pair[side] for pair in pairs for side in ("left", "right")):
        assert svg.count('class="body"') == 60
        assert "<text" not in svg
        assert 'class="after"' not in svg
        assert 'class="entry"' not in svg


def test_the_key_holds_the_settings_and_the_returns_after_costs(state: Path) -> None:
    frames = library()
    fill(frames)
    _, key = files(state, run(pairs=30).data["id"])
    settings = {k: key[k] for k in ("name", "group", "horizon", "seed", "commission_pct")}
    assert settings == {
        "name": "pullback",
        "group": "stock",
        "horizon": 5,
        "seed": 7,
        "commission_pct": 0.1,
    }
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", key["made"])
    used = set()
    for pair in key["pairs"]:
        assert pair["answer"] is None
        assert pair["left"]["symbol"] != pair["right"]["symbol"]
        for chart in (pair["left"], pair["right"]):
            bar, frame = bar_of(chart), frames[chart["symbol"]]
            gain = frame.close.iloc[bar + 5] / frame.open.iloc[bar + 1] - 1 - 0.002
            assert chart["return"] == pytest.approx(gain, abs=1e-9)
            used.add((chart["symbol"], bar))
    assert len(used) == 60  # each match is used once


def test_prices_a_thousand_times_higher_give_the_same_picture(state: Path) -> None:
    frames = library()
    fill(frames)
    test_id = run().data["id"]
    before, _ = files(state, test_id)
    frames[SYMBOLS[0]][PRICES] *= 1024
    # The next day, because a market is stored once a day.
    fill(frames, date(2026, 12, 9))
    (state / "eye-tests" / f"{test_id}.key.json").unlink()
    assert run().data["id"] == test_id
    assert files(state, test_id)[0] == before


def test_bars_after_the_matches_change_no_picture_and_no_pick_of_a_rule(state: Path) -> None:
    frames = library()
    fill(frames)
    test_id = run().data["id"]
    pages, key = files(state, test_id)
    # Bars 1 to 9 after a match are in no chart and in no rule: the next match reads from bar 10.
    # Every return grows by the same factor, so no two of them change their order.
    for frame in frames.values():
        for match in MATCHES:
            frame.loc[DAYS[match + 5], "close"] *= 1.5
            frame.loc[DAYS[match + 2 : match + 5], PRICES] *= 0.7
    fill(frames, date(2026, 12, 9))
    (state / "eye-tests" / f"{test_id}.key.json").unlink()
    assert run().data["id"] == test_id
    pages_after, key_after = files(state, test_id)
    assert pages_after == pages
    assert [p["rules"] for p in key_after["pairs"]] == [p["rules"] for p in key["pairs"]]
    assert key_after["pairs"][0]["left"]["return"] > key["pairs"][0]["left"]["return"]


def test_the_four_rules_pick_what_the_bars_up_to_the_match_say(state: Path) -> None:
    frames = library()
    fill(frames)
    _, key = files(state, run(pairs=30).data["id"])
    readings = {}
    for symbol, f in frames.items():
        readings[symbol] = pd.DataFrame(
            {
                "fall_20": -f.close.pct_change(20),
                "rise_60": f.close.pct_change(60),
                "volatility_20": np.log(f.close).diff().rolling(20).std(),
                "range_1": (f.high - f.low) / f.close,
            }
        )
    for pair in key["pairs"]:
        left, right = (readings[c["symbol"]].iloc[bar_of(c)] for c in (pair["left"], pair["right"]))
        assert pair["rules"] == {r: "R" if right[r] > left[r] else "L" for r in left.index}
    picks = {pick for pair in key["pairs"] for pick in pair["rules"].values()}
    assert picks == {"L", "R"}


def test_the_volatility_rule_reads_exactly_the_last_twenty_moves(state: Path) -> None:
    # One market jumps on the 20th move back from each match, the other jumps higher on the 21st.
    inside, outside = SYMBOLS[:2]
    frames = {inside: walk(0), outside: walk(1)}
    for symbol, back, jump in ((inside, 19, 1.5), (outside, 20, 2.0)):
        for match in MATCHES:
            frames[symbol].loc[DAYS[match - back] :, PRICES] *= jump
    fill(frames)
    _, key = files(state, run().data["id"])
    assert len(key["pairs"]) > 5
    for pair in key["pairs"]:
        assert pair[{"L": "left", "R": "right"}[pair["rules"]["volatility_20"]]]["symbol"] == inside


def test_a_tie_of_a_rule_picks_the_left_chart(state: Path) -> None:
    frames = {}
    for k, symbol in enumerate(SYMBOLS):
        frame = walk(0)
        frame[PRICES] = 100.0
        frame.loc[[DAYS[m + 5] for m in MATCHES], "close"] = 101.0 + k
        # Back at 100 outside the next chart, so all charts are the same flat line.
        frames[symbol] = frame
    fill(frames)
    _, key = files(state, run().data["id"])
    assert {pick for pair in key["pairs"] for pick in pair["rules"].values()} == {"L"}


def test_no_chart_shows_what_came_after_another_chart_of_its_market(state: Path) -> None:
    # Every 12 bars: a match 60 bars after a chosen one is there to be left out, horizon and all.
    fill(library([5, 50, *range(60, BARS, 12)]))
    _, key = files(state, run(pairs=1000).data["id"])
    bars: dict[str, list[int]] = {}
    for pair in key["pairs"]:
        for chart in (pair["left"], pair["right"]):
            bars.setdefault(chart["symbol"], []).append(bar_of(chart))
    assert max(map(len, bars.values())) > 5
    for found in bars.values():
        assert min(found) >= 60
        assert max(found) < BARS - 5
        assert min(np.diff(sorted(found))) >= 65


def test_fewer_matches_give_fewer_pairs_and_the_text_says_so() -> None:
    fill(library())
    assert "40 pairs were asked for" in str(run())
    assert "were asked for" not in str(run(pairs=10, name="other"))


def test_a_rule_that_is_true_often_gives_as_many_pairs_as_a_rare_one() -> None:
    # Read as one chain of matches, each of the 6 markets would give one chart: 3 pairs at most.
    fill(library(list(range(60, BARS, 5))))
    assert run(pairs=30).data["pairs"] == 30


def test_no_pair_is_one_sentence_and_no_file(state: Path) -> None:
    assert "bars library is empty" in str(run())
    fill({SYMBOLS[0]: walk(0)})
    text = str(run())
    assert text.startswith("No pair can be made")
    assert text.count(". ") == 0
    assert not (state / "eye-tests").exists()


def test_a_rule_that_fails_is_said_without_the_market() -> None:
    def broken(df: pd.DataFrame) -> pd.Series:
        raise ValueError("no such column")

    fill(library())
    text = str(eye_test(broken, name="pullback"))
    assert "skipped markets: 6 where the rule raised an error" in text
    assert "QZ" not in text


def three_down(df: pd.DataFrame) -> pd.Series:
    down = df.close < df.close.shift()
    return down & down.shift(1, fill_value=False) & down.shift(2, fill_value=False)


def new_high(df: pd.DataFrame) -> pd.Series:
    return df.close > df.close.shift().rolling(50).max()


def nope(df: pd.DataFrame) -> pd.Series:
    return df.nope > 1


def future(df: pd.DataFrame) -> pd.Series:
    return df.close.shift(-5) > df.close * 1.05


NO_NOPE = "The first error: 'DataFrame' object has no attribute 'nope' (AttributeError)."


def test_an_earlier_test_says_how_many_charts_do_not_fit_another_rule(state: Path) -> None:
    fill(library())
    first = eye_test(three_down, name="x", pairs=12)
    before = files(state, first.data["id"])
    again = eye_test(new_high, name="x", pairs=20)
    assert again.data["id"] == first.data["id"]
    assert (
        "24 of 24 charts in this test do not fit the rule you sent. This is the earlier test with "
        "this name: use another name, or new=True."
    ) in str(again)
    assert (
        "20 pairs were asked for; this test was made for 12. new=True makes another one."
    ) in str(again)
    assert "QZ" not in str(again)
    assert str(eye_test(three_down, name="x", pairs=12)) == str(first)
    assert files(state, first.data["id"]) == before


def test_only_the_charts_that_do_not_fit_are_counted(state: Path) -> None:
    fill(library())
    _, key = files(state, eye_test(three_down, name="x", pairs=12).data["id"])
    charts = [pair[side] for pair in key["pairs"] for side in ("left", "right")]
    late = max(chart["ts"] for chart in charts)
    wrong = sum(chart["ts"] == late for chart in charts)
    text = str(eye_test(lambda df: three_down(df) & (df.ts != late), name="x", pairs=12))
    assert f"{wrong} of 24 charts in this test do" in text


def test_a_rule_that_fails_on_an_earlier_test_is_said_and_the_test_comes_back() -> None:
    fill(library())
    first = run(pairs=12)
    again = eye_test(nope, name="pullback", pairs=12)
    assert again.data == first.data
    assert NO_NOPE in str(again)
    assert "do not fit" not in str(again)
    assert "QZ" not in str(again)


def test_an_older_key_file_says_nothing_of_the_pairs_or_the_check(state: Path) -> None:
    fill(library())
    first = run(pairs=12)
    file = state / "eye-tests" / f"{first.data['id']}.key.json"
    key = json.loads(file.read_text())
    del key["pairs_asked"], key["lookahead"]
    file.write_text(json.dumps(key))
    assert str(run(pairs=20)) == str(first)


def test_a_rule_that_looks_ahead_is_said_and_never_on_the_page(state: Path, client) -> None:
    fill(library())
    first = eye_test(future, name="future")
    said = (
        "Look-ahead suspected: when later bars were removed or changed, the rule gave another "
        "answer on 24 of 24 checked matches. The charts may have been picked with days "
        "that you cannot see."
    )
    assert said in str(first)
    assert said in str(eye_test(future, name="future"))
    assert "QZ" not in str(first)
    assert not re.search(r"\d{4}-\d{2}-\d{2}", str(first))
    test_id = first.data["id"]
    assert files(state, test_id)[1]["lookahead"] == {"checked": 24, "flagged": 24, "errors": 0}
    source = client.get(path(test_id)).text
    assert "ahead" not in source.casefold()
    answered = answer(client, test_id, 1, "L").json()
    assert set(answered) == {"answered", "of"}
    assert said in str(eye_score("future", stop=True))
    assert "QZ" not in str(eye_score("future"))


def test_an_honest_rule_gives_no_look_ahead_sentence(state: Path, client) -> None:
    fill(library())
    first = eye_test(three_down, name="x")
    assert files(state, first.data["id"])[1]["lookahead"]["checked"] > 0
    answer(client, first.data["id"], 1, "L")
    for text in (first, eye_score("x", stop=True)):
        assert "ahead" not in str(text)


def test_the_first_error_of_a_rule_is_named_without_its_market() -> None:
    fill(library())
    text = str(eye_test(nope, name="a"))
    assert "6 where the rule raised an error" in text
    assert text.endswith(NO_NOPE)
    assert "QZ" not in text

    def on_some(df: pd.DataFrame) -> pd.Series:
        return nope(df) if df.close.iloc[0] < 100 else rule(df)

    result = eye_test(on_some, name="b", pairs=5)
    assert result.data["pairs"] == 5
    assert NO_NOPE in str(result)
    assert "QZ" not in str(result)


def test_a_name_in_other_capitals_is_the_same_test() -> None:
    fill(library())
    assert run(name="PullBack").data == run().data


def damage(state: Path, unreadable: list[str], zero_open: list[str]) -> None:
    for symbol in unreadable:
        bars_file(state, symbol).write_bytes(b"not gzip")
    for symbol in zero_open:
        file = bars_file(state, symbol)
        pd.read_csv(file).assign(open=0.0).to_csv(file, index=False)


def bars_file(state: Path, symbol: str) -> Path:
    return state / "bars" / f"{quote(symbol, safe='')}.csv.gz"


def test_markets_that_cannot_be_used_are_counted_beside_the_pairs(state: Path) -> None:
    fill(library())
    damage(state, SYMBOLS[:2], SYMBOLS[2:3])
    result = run(pairs=5)
    assert result.data["pairs"] == 5
    assert "1 with a missing or zero open price" in str(result)
    assert "2 with a bars file that cannot be read (run alpha-terminal scan" in str(result)
    assert "scan_setup" not in str(result)  # it names a rule's error, and there is none
    assert "QZ" not in str(result)


def test_no_pair_because_of_damaged_markets_says_so_in_the_one_sentence(state: Path) -> None:
    fill(library())
    damage(state, SYMBOLS[:4], SYMBOLS[4:])
    text = str(run())
    assert text.startswith("No pair can be made")
    assert "2 with a missing or zero open price" in text
    assert "4 with a bars file that cannot be read (run alpha-terminal scan" in text
    assert text.count(". ") == 0
    assert "QZ" not in text
    assert not (state / "eye-tests").exists()


@pytest.mark.parametrize(
    "options",
    [{"name": " "}, {"pairs": 0}, {"horizon": 0}, {"warmup": -1}, {"group": "fish"}],
)
def test_an_impossible_question_is_named(options: dict) -> None:
    fill(library())
    with pytest.raises(SetupLabError):
        run(**options)


def test_a_group_it_cannot_read_is_not_offered() -> None:
    fill(library())
    with pytest.raises(SetupLabError, match=r"Ask for one of: all, stocks\.$"):
        run(group="crypto-wide")


def test_the_first_answer_stays_and_the_page_goes_on_where_he_stopped(state: Path, client) -> None:
    fill(library())
    test_id = run().data["id"]
    pairs, key = files(state, test_id)
    of = len(pairs)
    done = answer(client, test_id, 1, "L")
    assert (done.status_code, done.json()) == (200, {"answered": 1, "of": of})
    assert answer(client, test_id, 1, "R").json() == {"answered": 1, "of": of}
    assert answer(client, test_id, 2, "R").json() == {"answered": 2, "of": of}
    after = files(state, test_id)[1]
    assert [pair["answer"] for pair in after["pairs"][:3]] == ["L", "R", None]
    for pair in after["pairs"]:
        pair["answer"] = None
    assert after == key
    held = re.search(
        r'<script id="test" type="application/json">(.*?)</script>',
        client.get(path(test_id)).text,
        re.DOTALL,
    )
    assert json.loads(held[1]) == {"of": of, "pairs": pairs[2:]}


@pytest.mark.parametrize("test_id", ["00000000", "../x", "..%2Fx", "ABCDEF12", "0000000", "x"])
def test_an_unknown_test_is_not_found(client, state: Path, test_id: str) -> None:
    (state / "eye-tests").mkdir(parents=True)
    for kind in ("page", "key"):
        (state / f"x.{kind}.json").write_text("[]")
        (state / "eye-tests" / f"x.{kind}.json").write_text("[]")
    assert client.get(path(test_id)).status_code == 404
    assert answer(client, test_id, 1, "L").status_code in (404, 405)
    assert answer(client, "00000000", 1, "L").status_code == 404


@pytest.mark.parametrize(
    "body",
    [{"pair": 1, "side": "X"}, {"pair": 0, "side": "L"}, {"pair": 99, "side": "L"}, {"side": "L"}],
)
def test_a_wrong_answer_is_refused_and_nothing_is_stored(state: Path, client, body: dict) -> None:
    fill(library())
    test_id = run().data["id"]
    before = files(state, test_id)
    assert client.post(f"{path(test_id)}/answer", json=body).status_code == 422
    assert files(state, test_id) == before


def test_ten_more_days_give_the_same_test_with_its_answers(state: Path, client) -> None:
    fill(library())
    first = run()
    answer(client, first.data["id"], 1, "R")
    days = pd.date_range(DAYS[0], periods=BARS + 10)
    more = {symbol: walk(seed, [*MATCHES, BARS + 2], days) for seed, symbol in enumerate(SYMBOLS)}
    fill(more, date(2026, 12, 18))
    again = run()
    assert again.data["id"] == first.data["id"]
    assert f"1 of {again.data['pairs']} pairs is answered" in str(again)
    assert files(state, first.data["id"])[1]["pairs"][0]["answer"] == "R"
    assert read_rows() == []


def test_another_test_takes_the_next_free_seed_and_a_finished_one_keeps_its_answers(
    state: Path, client
) -> None:
    fill(library())
    first = run(pairs=2)
    second, third = run(pairs=2, new=True), run(pairs=2, new=True)
    ids = [r.data["id"] for r in (first, second, third)]
    assert [files(state, i)[1]["seed"] for i in ids] == [7, 8, 9]
    assert len(set(ids)) == 3
    assert run(pairs=2, seed=8).data["id"] == ids[1]
    for pair in (1, 2):
        answer(client, ids[0], pair, "L")
    finished = run(pairs=2)
    assert finished.data["id"] == ids[0]
    assert "All 2 pairs are answered" in str(finished)
    assert [p["answer"] for p in files(state, ids[0])[1]["pairs"]] == ["L", "L"]


def test_a_damaged_key_file_is_a_sentence(state: Path, client) -> None:
    fill(library())
    test_id = run().data["id"]
    (state / "eye-tests" / f"{test_id}.key.json").write_text("{")
    with pytest.raises(SetupLabError, match="cannot be read"):
        run()
    page, answered = client.get(path(test_id)), answer(client, test_id, 1, "L")
    assert (page.status_code, answered.status_code) == (500, 500)
    assert "cannot be read" in page.text
    assert "cannot be read" in answered.json()["detail"]


def test_the_terminal_starts_without_the_page_when_its_code_cannot_be_loaded(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setitem(sys.modules, "alpha_terminal.setup_lab.eye_page", None)
    app = TestClient(build_app(), base_url="http://127.0.0.1")
    assert app.get("/api/alpha/health").status_code == 200
    assert "eye test" in caplog.text
