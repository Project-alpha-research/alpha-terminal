"""The words of the eye test's page: how it works, and a page for an address without a test.

The files of a test are written by hand here: the page reads nothing else.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from alpha_terminal.launcher import build_app
from alpha_terminal.setup_lab.study import forward_returns
from fastapi.testclient import TestClient
from numpy.testing import assert_allclose
from pandas import DataFrame

ADDRESS = "/api/alpha/eye-test"
TEST = "0a1b2c3d"
HOW = (
    "Click a chart, or press the left or right arrow key. Your first choice counts. The orange bar "
    "is the last day you can see; you would buy at the next open."
)
NOT_FOUND = "There is no eye test with this address. Ask the assistant for a new one."


@pytest.fixture
def client() -> TestClient:
    own = {"Origin": "http://127.0.0.1", "Sec-Fetch-Site": "same-origin"}
    return TestClient(build_app(), base_url="http://127.0.0.1", headers=own)


def store(state: Path, key: str = "") -> None:
    sides = {
        "left": {"symbol": "QZAW/USD", "ts": 1780000000, "return": 0.0375},
        "right": {"symbol": "QZBW/USD", "ts": 1781000000, "return": -0.0125},
    }
    pairs = [{"n": 1, **sides, "rules": {}, "answer": None}]
    folder = state / "eye-tests"
    folder.mkdir(parents=True)
    held = key or json.dumps({"name": "pullback", "made": "2026-12-07", "pairs": pairs})
    (folder / f"{TEST}.key.json").write_text(held)
    pictures = [{"n": 1, "left": "<svg>one</svg>", "right": "<svg>two</svg>"}]
    (folder / f"{TEST}.page.json").write_text(json.dumps(pictures))


def test_the_page_says_once_how_it_works_and_gives_nothing_away(state: Path, client) -> None:
    store(state)
    source = client.get(f"{ADDRESS}/{TEST}").text
    assert source.count(HOW) == 1
    assert source.index('id="ask"') < source.index(HOW) < source.index('id="charts"')
    without = re.sub(r'<script id="test".*?</script>', "", source, flags=re.DOTALL)
    for secret in ("QZAW", "QZBW", "pullback", "1780000000", "0.0375", "3.75", "0.0125"):
        assert secret not in without
    assert not re.search(r"\d{4}-\d{2}-\d{2}", without)


def test_the_study_buys_at_the_next_open_as_the_page_says() -> None:
    bars = DataFrame({"open": [10.0, 20.0, 30.0], "close": [11.0, 25.0, 33.0]})
    positions, returns = forward_returns(bars, 0, 1, 0.0)
    assert positions.tolist() == [0, 1]
    assert_allclose(returns, [25 / 20 - 1, 33 / 30 - 1])  # up is a gain, so it is a buy


@pytest.mark.parametrize("test_id", ["00000000", "ABCDEF12", "x"])
def test_an_address_without_a_test_is_a_page_with_the_sentence(client, test_id: str) -> None:
    said = client.get(f"{ADDRESS}/{test_id}")
    assert said.status_code == 404
    assert said.headers["content-type"].startswith("text/html")
    assert NOT_FOUND in said.text
    assert '{"detail"' not in said.text
    assert "<script" not in said.text
    assert "font: 16px system-ui" in said.text  # the style of the test's own page


def test_a_damaged_test_is_a_page_with_its_own_sentence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, client
) -> None:
    folder = tmp_path / "a <b> folder"
    monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(folder))
    store(folder, key="{")
    said = client.get(f"{ADDRESS}/{TEST}")
    assert said.status_code == 500
    assert said.headers["content-type"].startswith("text/html")
    assert "cannot be read. Move it out of that folder, then ask again." in said.text
    assert "a &lt;b&gt; folder" in said.text
    assert "<b>" not in said.text


def test_an_answer_for_an_unknown_test_is_still_data(client) -> None:
    said = client.post(f"{ADDRESS}/00000000/answer", json={"pair": 1, "side": "L"})
    assert (said.status_code, said.json()) == (404, {"detail": NOT_FOUND})
