"""The contact for the SEC over HTTP: saved, removed, and never sent back or logged."""

from __future__ import annotations

import logging

import pytest
from alpha_terminal import owner_settings
from alpha_terminal.launcher import build_app
from fastapi.testclient import TestClient

ROUTE = "/api/alpha/owner-settings"
CONTACT = "Test Person test@example.invalid"
OWN_PAGE = {"Origin": "http://127.0.0.1", "Sec-Fetch-Site": "same-origin"}


@pytest.fixture
def client() -> TestClient:
    return TestClient(build_app(), base_url="http://127.0.0.1")


def test_save_read_and_remove_never_show_the_text(
    client: TestClient, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    asked = [client.get(ROUTE)]
    asked.append(client.post(ROUTE, json={"sec_contact": CONTACT}, headers=OWN_PAGE))
    asked.append(client.get(ROUTE))
    assert owner_settings.sec_contact() == CONTACT
    asked.append(client.post(ROUTE, json={"sec_contact": ""}, headers=OWN_PAGE))
    asked.append(client.get(ROUTE))
    assert [answer.status_code for answer in asked] == [200] * 5
    assert [answer.json() for answer in asked] == [
        {"sec_contact": kept} for kept in (False, True, True, False, False)
    ]
    seen = [answer.text + str(answer.headers) for answer in asked] + caplog.messages
    assert not any("example.invalid" in text for text in seen)


@pytest.mark.parametrize(
    "headers",
    [
        {"Origin": "https://evil.example"},
        {"Origin": "http://127.0.0.1:3000", "Sec-Fetch-Site": "same-site"},
    ],
    ids=["other-site", "other-port"],
)
def test_another_page_gets_the_answer_of_the_scan_button(client: TestClient, headers: dict) -> None:
    run = client.post("/api/alpha/system/run", json={"action": "scan"}, headers=headers)
    answer = client.post(ROUTE, json={"sec_contact": CONTACT}, headers=headers)
    assert (answer.status_code, answer.text) == (run.status_code, run.text)
    assert answer.status_code == 403
    assert not owner_settings.has_sec_contact()


def test_the_hosted_page_saves_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LSE_TERMINAL_HOSTED", "1")
    hosted = TestClient(build_app(), base_url="http://127.0.0.1")
    assert hosted.post(ROUTE, json={"sec_contact": CONTACT}, headers=OWN_PAGE).status_code == 403
    assert not owner_settings.has_sec_contact()


def test_an_accent_is_refused_in_words_that_do_not_repeat_it(client: TestClient) -> None:
    text = "Zoë Person zoe@example.invalid"
    answer = client.post(ROUTE, json={"sec_contact": text}, headers=OWN_PAGE)
    assert answer.status_code == 400
    assert "without accents" in answer.json()["detail"]
    assert "example.invalid" not in answer.text
    assert not owner_settings.has_sec_contact()


@pytest.mark.parametrize(
    "body",
    ["not json", "[]", "{}", '{"sec_contact": 7}', '{"sec_contact": null}', '"a b@c.d"', "\udcff"],
)
def test_a_body_that_is_not_text_keeps_what_was_there(client: TestClient, body: str) -> None:
    owner_settings.save_sec_contact(CONTACT)
    raw = body.encode("utf-8", "surrogateescape")
    answer = client.post(ROUTE, content=raw, headers=OWN_PAGE)
    assert answer.status_code == 400
    assert "sec_contact" in answer.json()["detail"]
    assert owner_settings.sec_contact() == CONTACT


def test_a_folder_that_cannot_be_written_is_one_sentence(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    def full(text: str) -> None:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(owner_settings, "save_sec_contact", full)
    answer = client.post(ROUTE, json={"sec_contact": CONTACT}, headers=OWN_PAGE)
    assert answer.status_code == 500
    assert answer.json()["detail"] == "The contact was not stored: No space left on device."
