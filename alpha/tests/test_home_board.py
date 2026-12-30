"""The Home board as the builder returns it, tested through `build_board()` and `board_hash()`."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from alpha_terminal.home import board as board_module
from alpha_terminal.home.board import BoardError, board_hash, build_board, tokens
from alpha_terminal.markets.bars import FOOTER_LINE, NO_EDGE_LINE


def widgets_copy(tmp_path: Path) -> Path:
    copy = tmp_path / "widgets"
    shutil.copytree(board_module.WIDGETS_DIR, copy)
    return copy


def test_the_board_has_its_widgets_in_order_with_their_helpers_in_place() -> None:
    board = build_board()
    assert board["id"] == "alpha-home"
    assert board["name"] == "Home"
    assert list(board) == ["id", "name", "widgets"]
    assert [w["id"] for w in board["widgets"]] == [
        "alpha-home-things",
        "alpha-home-gainers",
        "alpha-home-losers",
        "alpha-home-gaps",
        "alpha-home-highs",
        "alpha-home-news",
        "alpha-home-week",
        "alpha-home-earnings",
        "alpha-home-trend",
        "alpha-home-breadth",
        "alpha-home-small-charts",
        "alpha-home-momentum",
        "alpha-home-vol",
        "alpha-home-unusual",
        "alpha-home-runs",
        "alpha-home-follows",
        "alpha-home-matches",
        "alpha-home-status",
    ]
    for widget in board["widgets"]:
        assert "__ALPHA_" not in widget["code"]
        assert NO_EDGE_LINE in widget["code"]
        assert "Reading; no tested edge" not in widget["code"]
        assert list(widget) == ["id", "title", "code", "w", "h", "every"]


def test_the_four_mover_widgets_share_one_file_and_each_holds_its_own_section() -> None:
    board = {w["id"]: w for w in build_board()["widgets"]}
    assert "alpha-home-movers" not in board
    for name, title in [
        ("gainers", "Gainers"),
        ("losers", "Losers"),
        ("gaps", "Gaps with volume"),
        ("highs", "Near 52-week high"),
    ]:
        widget = board[f"alpha-home-{name}"]
        assert widget["title"] == title
        assert (widget["w"], widget["h"], widget["every"]) == (6, 5, 60)
        assert f'const ALPHA_VARS = {{"section": "{name}"}};' in widget["code"]
        assert "/*__ALPHA_VARS__*/" not in widget["code"]
    earnings = board["alpha-home-earnings"]
    assert (earnings["title"], earnings["w"], earnings["h"], earnings["every"]) == (
        "Earnings, your markets",
        6,
        4,
        900,
    )


def test_a_widget_with_no_vars_gets_an_empty_object_where_the_file_has_the_token(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    copy = widgets_copy(tmp_path)
    (copy / "status.js").write_text("/*__ALPHA_VARS__*/\n// no vars here\n")
    monkeypatch.setattr(board_module, "WIDGETS_DIR", copy)
    status = next(w for w in build_board()["widgets"] if w["id"] == "alpha-home-status")
    assert status["code"].startswith("const ALPHA_VARS = {};")
    assert "/*__ALPHA_VARS__*/" not in status["code"]


def test_a_file_with_no_vars_token_is_left_as_it_is(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    copy = widgets_copy(tmp_path)
    (copy / "status.js").write_text("// plain\n")
    monkeypatch.setattr(board_module, "WIDGETS_DIR", copy)
    status = next(w for w in build_board()["widgets"] if w["id"] == "alpha-home-status")
    assert status["code"] == "// plain\n"


def test_the_page_lines_are_tokens_the_board_fills() -> None:
    assert NO_EDGE_LINE == "Readings; no tested edge."
    filled = tokens()
    assert filled["__ALPHA_NO_EDGE__"] == json.dumps(NO_EDGE_LINE)
    assert filled["__ALPHA_FOOTER__"] == json.dumps(FOOTER_LINE)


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


def _spec_copy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **change: object) -> Path:
    """A widgets copy whose first widget in home.json has the given fields changed."""
    copy = widgets_copy(tmp_path)
    spec = json.loads((copy / "home.json").read_text())
    spec["widgets"][0].update(change)
    (copy / "home.json").write_text(json.dumps(spec))
    monkeypatch.setattr(board_module, "WIDGETS_DIR", copy)
    return copy


def test_the_python_limits_equal_the_ones_the_dashboard_states() -> None:
    assert board_module.DASH_CODE_MAX == 60000
    assert (board_module.DASH_COLS, board_module.DASH_MIN_W) == (12, 3)
    assert (board_module.DASH_MIN_H, board_module.DASH_MAX_H) == (3, 14)
    assert board_module.DASH_EVERY == (0, 5, 15, 30, 60, 300, 900)
    assert board_module.DASH_MAX_WIDGETS == 60


def test_a_refresh_their_dashboard_does_not_offer_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _spec_copy(tmp_path, monkeypatch, every=120)
    with pytest.raises(BoardError, match="refresh"):
        build_board()


def test_code_over_the_limit_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    copy = widgets_copy(tmp_path)
    monkeypatch.setattr(board_module, "WIDGETS_DIR", copy)
    (copy / "status.js").write_text("//" + "x" * 59999)
    with pytest.raises(BoardError, match="60000"):
        build_board()


def test_code_of_exactly_the_limit_is_kept(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    copy = widgets_copy(tmp_path)
    monkeypatch.setattr(board_module, "WIDGETS_DIR", copy)
    (copy / "status.js").write_text("//" + "x" * 59998)
    widget = next(w for w in build_board()["widgets"] if w["id"] == "alpha-home-status")
    assert len(widget["code"]) == 60000


@pytest.mark.parametrize("change", [{"w": 13}, {"w": 2}, {"h": 2}, {"h": 15}])
def test_a_size_outside_the_grid_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: dict[str, int]
) -> None:
    _spec_copy(tmp_path, monkeypatch, **change)
    with pytest.raises(BoardError, match="size"):
        build_board()


def test_two_widgets_with_one_id_are_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    copy = _spec_copy(tmp_path, monkeypatch)
    spec = json.loads((copy / "home.json").read_text())
    spec["widgets"].append(dict(spec["widgets"][0]))
    (copy / "home.json").write_text(json.dumps(spec))
    with pytest.raises(BoardError, match="share the id"):
        build_board()


def test_too_many_widgets_are_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    copy = _spec_copy(tmp_path, monkeypatch)
    spec = json.loads((copy / "home.json").read_text())
    first = spec["widgets"][0]
    spec["widgets"] = [dict(first, id=f"alpha-w{n}") for n in range(61)]
    (copy / "home.json").write_text(json.dumps(spec))
    with pytest.raises(BoardError, match="60"):
        build_board()


@pytest.mark.parametrize("change", [{"title": "t" * 81}, {"id": "i" * 41}], ids=["title", "id"])
def test_a_text_the_dashboard_would_cut_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: dict[str, str]
) -> None:
    _spec_copy(tmp_path, monkeypatch, **change)
    with pytest.raises(BoardError, match="too long"):
        build_board()


def test_a_board_name_over_40_characters_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    copy = widgets_copy(tmp_path)
    spec = json.loads((copy / "home.json").read_text())
    spec["name"] = "n" * 41
    (copy / "home.json").write_text(json.dumps(spec))
    monkeypatch.setattr(board_module, "WIDGETS_DIR", copy)
    with pytest.raises(BoardError, match="too long"):
        build_board()
