"""The Home board as the builder returns it, tested through `build_board()` and `board_hash()`."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from alpha_terminal.home import board as board_module
from alpha_terminal.home.board import BoardError, board_hash, build_board

LABEL = "Reading; no tested edge; today's list (survivors only)."


def widgets_copy(tmp_path: Path) -> Path:
    copy = tmp_path / "widgets"
    shutil.copytree(board_module.WIDGETS_DIR, copy)
    return copy


def test_the_board_has_one_widget_with_its_helpers_in_place() -> None:
    board = build_board()
    assert board["id"] == "alpha-home"
    assert board["name"] == "Home"
    assert list(board) == ["id", "name", "widgets"]
    (widget,) = board["widgets"]
    assert widget["id"] == "alpha-home-status"
    assert "__ALPHA_" not in widget["code"]
    assert LABEL in widget["code"]
    assert list(widget) == ["id", "title", "code", "w", "h", "every"]


def test_a_missing_widget_file_is_named(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    copy = widgets_copy(tmp_path)
    (copy / "status.js").unlink()
    monkeypatch.setattr(board_module, "WIDGETS_DIR", copy)
    with pytest.raises(BoardError) as err:
        build_board()
    assert "status.js" in str(err.value)


def test_a_token_left_in_the_code_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    copy = widgets_copy(tmp_path)
    (copy / "status.js").write_text("/*__ALPHA_COMMON__*/\n// __ALPHA_NOPE__\n")
    monkeypatch.setattr(board_module, "WIDGETS_DIR", copy)
    with pytest.raises(BoardError):
        build_board()


def test_the_hash_ignores_key_order_and_sees_a_changed_character() -> None:
    board = build_board()
    shuffled = dict(reversed(list(board.items())))
    shuffled["widgets"] = [dict(reversed(list(w.items()))) for w in board["widgets"]]
    assert list(shuffled) != list(board)
    assert board_hash(shuffled) == board_hash(board)

    changed = build_board()
    changed["widgets"][0]["code"] = changed["widgets"][0]["code"].replace("alpha_", "alphb_", 1)
    assert changed != board
    assert board_hash(changed) != board_hash(board)
