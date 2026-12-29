"""The terminal client, tested over HTTP against a fake terminal that records each request."""

from __future__ import annotations

import socket
import threading
from collections.abc import Iterator
from contextlib import contextmanager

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


NOT_THERE = (
    "ALPHA Terminal does not answer at http://127.0.0.1. "
    "Start it with alpha-terminal, then run this command again."
)
BROKE_OFF = (
    "ALPHA Terminal stopped answering during PUT /api/x. "
    "Check whether the change was made before you run it again."
)
SLOW = "The terminal is running but did not answer /api/x in time. Try again in a minute."


@pytest.mark.parametrize(
    ("failure", "sentence", "slow"),
    [
        (httpx.ConnectError, NOT_THERE, False),
        (httpx.ConnectTimeout, NOT_THERE, False),
        (httpx.ReadError, BROKE_OFF, False),
        (httpx.RemoteProtocolError, BROKE_OFF, False),
        (httpx.ReadTimeout, SLOW, True),
    ],
)
def test_each_failure_of_the_connection_has_its_own_sentence(
    failure: type[httpx.TransportError], sentence: str, slow: bool
) -> None:
    def fail(request: httpx.Request) -> httpx.Response:
        raise failure("raw words", request=request)

    api, _ = fake(fail)
    with pytest.raises(TerminalApiError) as error:
        api.put("/api/x", {"a": 1})
    assert (str(error.value), error.value.status, error.value.slow) == (sentence, None, slow)


@contextmanager
def server_that_sends(answer: bytes) -> Iterator[str]:
    """A real local server: it reads one request, sends `answer` and closes the connection."""
    with socket.create_server(("127.0.0.1", 0)) as listener:
        listener.settimeout(10)

        def serve() -> None:
            connection, _ = listener.accept()
            with connection:
                connection.recv(65536)
                connection.sendall(answer)

        thread = threading.Thread(target=serve, daemon=True)
        thread.start()
        yield f"http://127.0.0.1:{listener.getsockname()[1]}"
        thread.join(10)


@pytest.mark.parametrize(
    "sent",
    [b"", b'HTTP/1.1 200 OK\r\nContent-Length: 100\r\n\r\n{"candles": ['],
    ids=["before the answer", "in the middle of the answer"],
)
def test_a_server_that_closes_the_connection_is_a_plain_error(sent: bytes) -> None:
    with server_that_sends(sent) as url:
        api = TerminalApi(url, timeout=10)
        with pytest.raises(TerminalApiError) as error:
            api.get("/api/x")
        api.close()
    assert str(error.value) == BROKE_OFF.replace("PUT", "GET")
    assert (error.value.status, error.value.slow) == (None, False)


def test_refusal_carries_status_and_detail() -> None:
    def refuse(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, json={"detail": "dataset needs a symbol name"})

    api, _ = fake(refuse)
    with pytest.raises(TerminalApiError) as error:
        api.post("/api/data/import", {"symbol": ""})
    assert error.value.status == 400
    assert error.value.slow is False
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


def test_a_test_that_sets_nothing_asks_an_address_where_nothing_answers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asked: list[str] = []

    def refuse(_transport: httpx.HTTPTransport, request: httpx.Request) -> httpx.Response:
        asked.append(str(request.url))
        raise httpx.ConnectError("refused", request=request)

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", refuse)
    with pytest.raises(TerminalApiError):
        TerminalApi().get("/api/x")
    assert asked == ["http://127.0.0.1:9/api/x"]


def test_default_url_follows_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ALPHA_TERMINAL_URL", "http://127.0.0.1:9999")
    assert default_url() == "http://127.0.0.1:9999"
    monkeypatch.setenv("ALPHA_TERMINAL_URL", "")
    assert default_url() == DEFAULT_URL
    monkeypatch.delenv("ALPHA_TERMINAL_URL")
    assert default_url() == "http://127.0.0.1:7787"


@pytest.mark.parametrize(
    ("answer", "said", "sentence"),
    [
        (
            httpx.Response(409, json={"detail": "Enter your key."}),
            "Enter your key.",
            "Enter your key.",
        ),
        (httpx.Response(500, text="Oops"), "Oops", None),
        (httpx.Response(422, json={"detail": [1]}), '{"detail":[1]}', None),
    ],
)
def test_a_refusal_keeps_the_plain_sentence_beside_the_whole_text(
    answer: httpx.Response, said: str, sentence: str | None
) -> None:
    api, _ = fake(lambda _request: answer)
    with pytest.raises(TerminalApiError) as error:
        api.get("/api/x")
    assert error.value.sentence == sentence
    assert str(error.value) == f"The terminal refused GET /api/x ({answer.status_code}): {said}"
