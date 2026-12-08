"""The terminal client, tested over HTTP against a fake terminal that records each request."""

from __future__ import annotations

import httpx
import pytest
from alpha_terminal.terminal_api import DEFAULT_URL, TerminalApi, TerminalApiError, default_url


def fake(handler) -> tuple[TerminalApi, list[httpx.Request]]:
    seen: list[httpx.Request] = []

    def record(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return handler(request)

    client = httpx.Client(transport=httpx.MockTransport(record), base_url="http://127.0.0.1")
    return TerminalApi(client=client), seen


def ok(_request: httpx.Request) -> httpx.Response:
    return httpx.Response(200, json={"ok": True})


def test_unreachable_terminal_is_a_plain_error_without_status() -> None:
    def down(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    api, _ = fake(down)
    with pytest.raises(TerminalApiError) as error:
        api.get("/api/data")
    assert error.value.status is None
    assert str(error.value).startswith("ALPHA Terminal does not answer at http://127.0.0.1")
    assert "Start it with alpha-terminal, then run this command again." in str(error.value)


def test_timeout_is_the_same_plain_error() -> None:
    def slow(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=request)

    api, _ = fake(slow)
    with pytest.raises(TerminalApiError) as error:
        api.put("/api/x", {"a": 1})
    assert error.value.status is None


def test_refusal_carries_status_and_detail() -> None:
    def refuse(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, json={"detail": "dataset needs a symbol name"})

    api, _ = fake(refuse)
    with pytest.raises(TerminalApiError) as error:
        api.post("/api/data/import", {"symbol": ""})
    assert error.value.status == 400
    assert "dataset needs a symbol name" in str(error.value)
    assert str(error.value).startswith("The terminal refused POST /api/data/import (400): ")


def test_refusal_without_json_detail_shows_the_first_200_characters() -> None:
    api, _ = fake(lambda _r: httpx.Response(500, text="x" * 500))
    with pytest.raises(TerminalApiError) as error:
        api.get("/api/data")
    assert error.value.status == 500
    assert str(error.value).endswith("(500): " + "x" * 200)


def test_answer_that_is_not_json_is_refused() -> None:
    api, _ = fake(lambda _r: httpx.Response(200, text="<html>"))
    with pytest.raises(TerminalApiError) as error:
        api.get("/api/data")
    assert error.value.status == 200
    assert str(error.value) == "The terminal sent an answer that is not JSON for /api/data."


def test_no_key_is_ever_sent() -> None:
    api, seen = fake(ok)
    api.get("/api/data")
    assert "x-api-key" not in seen[0].headers
    assert "authorization" not in seen[0].headers


def test_window_sets_the_header_and_params_reach_the_query() -> None:
    api, seen = fake(ok)
    assert api.get("/api/x", {"a": 1}, window="w1") == {"ok": True}
    assert seen[0].headers["X-LSE-Window"] == "w1"
    assert seen[0].url.params["a"] == "1"


def test_put_sends_the_body_as_json_with_the_window() -> None:
    api, seen = fake(ok)
    api.put("/api/x", [1, 2], window="w2")
    assert seen[0].method == "PUT"
    assert seen[0].content == b"[1,2]"
    assert seen[0].headers["X-LSE-Window"] == "w2"


def test_default_url_follows_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ALPHA_TERMINAL_URL", "http://127.0.0.1:9999")
    assert default_url() == "http://127.0.0.1:9999"
    monkeypatch.setenv("ALPHA_TERMINAL_URL", "")
    assert default_url() == DEFAULT_URL
    monkeypatch.delenv("ALPHA_TERMINAL_URL")
    assert default_url() == "http://127.0.0.1:7787"
