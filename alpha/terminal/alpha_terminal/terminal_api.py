"""A small client for the RUNNING terminal's local HTTP API.

Why it is built this way: our jobs must never hold the data key, so they ask the terminal, which
holds it, to do the work. This module reads no config file and sends no key. It turns every failure
into one error type with a sentence the user can act on, so a job never shows a raw httpx trace.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from typing import Any

import httpx

DEFAULT_URL = "http://127.0.0.1:7787"
_DETAIL_CHARS = 200
# The route for bars turns every error of LSE's package into a 502 with this text; the package
# itself puts the status first.
_FROM_LSE = re.compile(r"candles failed: \[(\d+)\]")


def default_url() -> str:
    """The terminal address: `ALPHA_TERMINAL_URL` when it is set and not empty."""
    return os.environ.get("ALPHA_TERMINAL_URL") or DEFAULT_URL


class TerminalApiError(RuntimeError):
    """The terminal did not answer or refused. `status` is None when it did not answer.

    `slow` is True only when the terminal is there but one answer took too long: the next call may
    still be answered, so a caller with more to read can go on. `source_status` is the status LSE
    itself gave when the terminal passes on its refusal of bars, and None in every other case.
    `sentence` is the terminal's own words for a refusal, without the route and the status, for a
    text the owner reads; None when the answer holds none.
    """

    def __init__(
        self,
        message: str,
        status: int | None = None,
        *,
        slow: bool = False,
        source_status: int | None = None,
        sentence: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.slow = slow
        self.source_status = source_status
        self.sentence = sentence


class TerminalApi:
    def __init__(
        self,
        base_url: str | None = None,
        *,
        client: httpx.Client | None = None,
        timeout: float = 60.0,
    ) -> None:
        self._client = client or httpx.Client(base_url=base_url or default_url(), timeout=timeout)

    def get(
        self, path: str, params: Mapping[str, object] | None = None, *, window: str | None = None
    ) -> Any:
        return self._send("GET", path, params=params, window=window)

    def post(self, path: str, body: Mapping[str, object], *, timeout: float | None = None) -> Any:
        # A test run can take longer than the client's usual limit; only that call asks for more
        # (or less), and every other caller keeps the default.
        extra = {} if timeout is None else {"timeout": timeout}
        return self._send("POST", path, json=body, **extra)

    def put(self, path: str, body: object, *, window: str | None = None) -> Any:
        return self._send("PUT", path, json=body, window=window)

    def close(self) -> None:
        self._client.close()

    def _send(self, method: str, path: str, *, window: str | None = None, **kwargs: Any) -> Any:
        headers = {"X-LSE-Window": window} if window else None
        try:
            response = self._client.request(method, path, headers=headers, **kwargs)
        except (httpx.ConnectError, httpx.ConnectTimeout) as error:
            base = str(self._client.base_url).rstrip("/")
            raise TerminalApiError(
                f"ALPHA Terminal does not answer at {base}. "
                "Start it with alpha-terminal, then run this command again."
            ) from error
        except httpx.TimeoutException as error:
            raise TerminalApiError(
                f"The terminal is running but did not answer {path} in time. "
                "Try again in a minute.",
                slow=True,
            ) from error
        except httpx.TransportError as error:
            # The request may have arrived, so a change can be made although no answer came back.
            raise TerminalApiError(
                f"ALPHA Terminal stopped answering during {method} {path}. "
                "Check whether the change was made before you run it again."
            ) from error
        if response.status_code >= 400:
            sentence = _sentence(response)
            detail = response.text[:_DETAIL_CHARS] if sentence is None else sentence
            raise TerminalApiError(
                f"The terminal refused {method} {path} ({response.status_code}): {detail}",
                response.status_code,
                source_status=_source_status(response.status_code, detail),
                sentence=sentence,
            )
        try:
            return response.json()
        except ValueError as error:
            raise TerminalApiError(
                f"The terminal sent an answer that is not JSON for {path}.", response.status_code
            ) from error


def _source_status(status: int, detail: str) -> int | None:
    found = _FROM_LSE.match(detail) if status == 502 else None
    return int(found[1]) if found else None


def _sentence(response: httpx.Response) -> str | None:
    try:
        detail = response.json().get("detail")
    except (ValueError, AttributeError):
        detail = None
    return detail if isinstance(detail, str) else None
