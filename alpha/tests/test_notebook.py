"""Page helpers: layout, ink line, and writing a page without touching the owner's."""

from __future__ import annotations

import hashlib

import pytest
from alpha_terminal.launcher import build_app
from alpha_terminal.notebook import (
    REPORT_FOLDER,
    Line,
    create_page,
    ink_line,
    layout,
    page_sha256,
    replace_own_page,
    safe_text,
)
from alpha_terminal.terminal_api import TerminalApi
from fastapi.testclient import TestClient

LINES = [Line("T", 28, bold=True), Line("a"), Line("x\ny\nz", mono=True)]


@pytest.fixture()
def client() -> TestClient:
    return TestClient(build_app(), base_url="http://127.0.0.1")


@pytest.fixture()
def api(client: TestClient) -> TerminalApi:
    return TerminalApi(client=client)


def test_layout_stacks_one_block_per_line() -> None:
    blocks, next_y = layout(LINES)
    assert [b["id"] for b in blocks] == ["b1", "b2", "b3"]
    assert [b["y"] for b in blocks] == [40, 116, 172]
    assert [b["h"] for b in blocks] == [60, 40, 84]
    assert blocks[0]["bold"] is True
    assert blocks[2]["mono"] is True
    assert "bold" not in blocks[1] and "mono" not in blocks[1]
    assert next_y == 272


def test_a_sentence_that_wraps_gets_room_for_all_its_lines() -> None:
    long, after = layout([Line("word " * 39 + "words"), Line("a")])[0]
    assert len(long["text"]) == 200
    assert long["h"] >= 3 * 16 * 1.45
    assert long["w"] == 720
    assert after["y"] >= long["y"] + long["h"]
    # A narrow block and a large title wrap sooner.
    assert layout([Line("word " * 40)], w=360)[0][0]["h"] >= 5 * 16 * 1.45
    assert layout([Line("word " * 20, 28)])[0][0]["h"] >= 3 * 28 * 1.45


def test_a_table_is_as_wide_as_its_longest_line_and_does_not_wrap() -> None:
    (table,), _ = layout([Line("x" * 100 + "\nshort", mono=True)])
    assert 976 <= table["w"] <= 1000
    assert table["h"] == 62  # two typed lines, as before
    (small,), _ = layout([Line("short", mono=True)])
    assert small["w"] == 720
    (tall,), _ = layout([Line("x\n" * 49 + "x", mono=True)])
    assert tall["h"] >= 50 * 16 * 1.5


def test_layout_counts_ids_from_first_id_and_cleans_text() -> None:
    blocks, _ = layout([Line("costs $1")], first_id=7)
    assert blocks[0]["id"] == "b7"
    assert blocks[0]["text"] == "costs ＄1"


def test_safe_text_replaces_every_dollar() -> None:
    assert safe_text("costs $1 and $2") == "costs ＄1 and ＄2"


def test_ink_line_scales_points_into_the_box() -> None:
    block = ink_line("e1", [1, 2, 3], x=40, y=0, w=100, h=50)
    assert block is not None
    assert block["points"] == [[0.0, 50.0], [50.0, 25.0], [100.0, 0.0]]
    assert (block["id"], block["type"], block["x"], block["color"], block["width"]) == (
        "e1",
        "ink",
        40,
        "#2563eb",
        2,
    )


@pytest.mark.parametrize(("n", "points"), [(1000, 198), (200, 200)])
def test_ink_line_keeps_at_most_200_points_and_the_last_value(n: int, points: int) -> None:
    block = ink_line("e1", list(range(n)), x=0, y=0, w=100, h=50)
    assert block is not None
    assert len(block["points"]) == points
    assert block["points"][-1] == [100.0, 0.0]


def test_ink_line_draws_a_fall_of_one_bar_at_its_true_place() -> None:
    values = [100.0] * 2500
    values[1234] = 60.0
    block = ink_line("e1", values, x=0, y=0, w=720, h=50)
    assert block is not None
    assert len(block["points"]) <= 200
    assert [p for p in block["points"] if p[1] > 0] == [[round(720 * 1234 / 2499, 1), 50.0]]


def test_ink_line_flat_and_too_short() -> None:
    flat = ink_line("e1", [5, 5, 5], x=0, y=0, w=100, h=50)
    assert flat is not None
    assert [p[1] for p in flat["points"]] == [25.0, 25.0, 25.0]
    assert ink_line("e1", [5], x=0, y=0, w=100, h=50) is None


def test_page_sha256_hashes_sorted_compact_json() -> None:
    assert page_sha256([{"b": 1, "a": 2}]) == hashlib.sha256(b'[{"a":2,"b":1}]').hexdigest()


def test_create_page_writes_one_page_in_the_report_folder(api: TerminalApi) -> None:
    blocks, _ = layout(LINES)
    page = create_page(api, "T", REPORT_FOLDER, blocks)
    listed = api.get("/api/notebooks")
    assert [(n["id"], n["name"], n["folder"]) for n in listed] == [(page, "T", REPORT_FOLDER)]
    assert api.get(f"/api/notebooks/{page}")["blocks"] == blocks


def test_replace_own_page_rewrites_a_page_still_as_written(api: TerminalApi) -> None:
    blocks, _ = layout(LINES)
    page = create_page(api, "T", REPORT_FOLDER, blocks)
    new_blocks, _ = layout([Line("new")])
    done = replace_own_page(
        api, page, "T", REPORT_FOLDER, new_blocks, expected_sha=page_sha256(blocks)
    )
    assert done is True
    assert api.get(f"/api/notebooks/{page}")["blocks"] == new_blocks
    assert len(api.get("/api/notebooks")) == 1


def test_replace_own_page_leaves_a_page_the_owner_wrote_on(
    api: TerminalApi, client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    blocks, _ = layout(LINES)
    page = create_page(api, "T", REPORT_FOLDER, blocks)
    owner_doc = api.get(f"/api/notebooks/{page}")
    owner_doc["blocks"] = [
        *blocks,
        {
            "id": "mine",
            "type": "text",
            "x": 0,
            "y": 0,
            "w": 9,
            "h": 9,
            "text": "my idea",
            "size": 16,
        },
    ]
    api.put(f"/api/notebooks/{page}", owner_doc)
    left = client.get(f"/api/notebooks/{page}").content
    puts: list[str] = []
    real_put = api.put
    monkeypatch.setattr(
        api, "put", lambda path, *a, **k: (puts.append(path), real_put(path, *a, **k))[1]
    )
    new_blocks, _ = layout([Line("new")])
    done = replace_own_page(
        api, page, "T", REPORT_FOLDER, new_blocks, expected_sha=page_sha256(blocks)
    )
    assert done is False
    assert puts == []
    assert client.get(f"/api/notebooks/{page}").content == left


def test_replace_own_page_says_false_for_a_deleted_page(
    api: TerminalApi, client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    blocks, _ = layout(LINES)
    page = create_page(api, "T", REPORT_FOLDER, blocks)
    assert client.delete(f"/api/notebooks/{page}").status_code < 300
    puts: list[str] = []
    real_put = api.put
    monkeypatch.setattr(
        api, "put", lambda path, *a, **k: (puts.append(path), real_put(path, *a, **k))[1]
    )
    done = replace_own_page(api, page, "T", REPORT_FOLDER, blocks, expected_sha=page_sha256(blocks))
    assert done is False
    assert puts == []
