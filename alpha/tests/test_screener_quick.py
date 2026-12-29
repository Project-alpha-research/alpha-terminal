"""Our screener route gives their answer in less time, tested over HTTP beside their own app."""

from __future__ import annotations

import statistics
import time
from urllib.error import HTTPError

import pytest
from alpha_terminal.launcher import build_app
from fastapi.testclient import TestClient
from lse_terminal.engine import server

MIXED = {
    "columns": [{"key": "symbol", "label": "Symbol é €"}, {"key": "tags", "label": '"</b>'}],
    "count": 2,
    "data": [
        {"symbol": "AAA", "price": 1.5, "small": 1e-9, "volume": 12345678901234567890, "gap": None},
        {
            "symbol": "ÅB",
            "price": -0.1,
            "whole": 3.0,
            "tags": ["x", [1, 2.5, None, []]],
            "on": True,
        },
    ],
}


class Screener:
    """The `lse` provider: it gives `answer`, or raises it when it is an error."""

    name = "lse"

    def __init__(self, answer: object, key: bool = True) -> None:
        self.answer = answer
        self.key = key

    def configured(self) -> bool:
        return self.key

    def screener(self) -> object:
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


class NoScreener:
    name = "plain"


def clients(*providers: object) -> tuple[TestClient, TestClient]:
    """Their app and ours, each with these providers."""
    apps = server.create_app(), build_app()
    for app in apps:
        for provider in providers:
            app.state.registry.register(provider)
    theirs, ours = (TestClient(app, base_url="http://127.0.0.1") for app in apps)
    return theirs, ours


def test_a_large_answer_takes_less_than_two_thirds_of_their_time() -> None:
    row = {f"column_{i}": [i * 1.37, i, f"text {i}", None][i % 4] for i in range(49)}
    pair = clients(Screener({"data": [dict(row) for _ in range(5_000)]}))
    taken: tuple[list[float], list[float]] = ([], [])
    # In turns, so that a busy moment of the computer falls on both.
    for _ in range(5):
        for client, times in zip(pair, taken, strict=True):
            started = time.perf_counter()
            assert client.get("/api/screener").status_code == 200
            times.append(time.perf_counter() - started)
    theirs, ours = (statistics.median(times) for times in taken)
    assert ours < theirs * 2 / 3


@pytest.mark.parametrize("query", ["", "?provider=lse"])
def test_the_bytes_are_those_of_their_route(query: str) -> None:
    theirs, ours = (c.get(f"/api/screener{query}") for c in clients(Screener(MIXED)))
    assert ours.status_code == 200
    assert ours.json() == MIXED
    assert ours.content == theirs.content
    assert ours.headers["content-type"] == theirs.headers["content-type"]


@pytest.mark.parametrize(
    ("provider", "asked", "status", "sentence"),
    [
        (NoScreener(), "plain", 404, "plain has no screener feed"),
        (Screener({}, key=False), "lse", 409, "Enter your LSE API key to use the screener."),
        (
            Screener(HTTPError("http://x", 429, "slow down", None, None)),
            "lse",
            429,
            "LSE reached a request or download limit for the screener. "
            "Check your allowance before retrying.",
        ),
        (Screener(OSError("gone")), "lse", 502, "LSE could not load the screener. Try again."),
    ],
    ids=["no-screener", "no-key", "upstream-limit", "upstream-gone"],
)
def test_their_errors_go_through(provider, asked: str, status: int, sentence: str) -> None:
    theirs, ours = (c.get(f"/api/screener?provider={asked}") for c in clients(provider))
    assert (ours.status_code, ours.json()) == (status, {"detail": sentence})
    assert ours.content == theirs.content


def test_the_start_fails_plainly_when_their_route_is_gone(monkeypatch: pytest.MonkeyPatch) -> None:
    app = server.create_app()
    app.router.routes[:] = [r for r in app.routes if getattr(r, "path", None) != "/api/screener"]
    monkeypatch.setattr(server, "create_app", lambda: app)
    with pytest.raises(RuntimeError, match="did not start: their app has no GET route /api/scree"):
        build_app()
