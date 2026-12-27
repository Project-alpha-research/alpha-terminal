"""A test never sees the real home folder or the data key, and building the app stays offline.

The real LSE Terminal config folder holds the owner's data key, so a test that reached it could
read or overwrite that key. The autouse fixture in conftest.py moves every folder into `tmp_path`.
A second one, `offline_app`, keeps the build of the app fast and off the network; the tests here
prove that, and that their real sample files still load where a test asks for them.
"""

from __future__ import annotations

import os
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest


def test_home_config_and_key_are_isolated(tmp_path: Path) -> None:
    from lse_terminal.engine.config import config_dir

    assert config_dir().is_relative_to(tmp_path)
    assert Path.home().is_relative_to(tmp_path)
    assert Path(os.environ["BRUE_CONNECT_HOME"]).is_relative_to(tmp_path)
    assert "LSE_API_KEY" not in os.environ


def test_building_the_app_makes_no_network_call(monkeypatch: pytest.MonkeyPatch) -> None:
    from alpha_terminal.launcher import build_app

    asked: list[object] = []

    def refuse(request: object, *_args: object, **_kwargs: object) -> None:
        asked.append(getattr(request, "full_url", request))
        raise urllib.error.URLError("a test makes no network call")

    monkeypatch.setattr(urllib.request, "urlopen", refuse)
    build_app()
    # Their directory thread starts during the build and asks a moment after it.
    time.sleep(1)
    assert asked == []


def test_the_app_starts_without_their_samples() -> None:
    from alpha_terminal.launcher import build_app
    from lse_terminal.providers.userdata import load_manifest

    build_app()
    assert load_manifest() == {}


def test_their_real_samples_fill_a_new_config_folder(real_samples: None) -> None:
    from alpha_terminal.launcher import build_app
    from lse_terminal.providers.userdata import data_dir, load_manifest

    assert not data_dir().exists()
    build_app()
    library = load_manifest()
    assert {"AAPL", "USYIELDS"} <= set(library)
    assert {entry["source"] for entry in library.values()} == {"bundled-sample"}


def test_the_state_fixture_moves_our_state_folder(state: Path, tmp_path: Path) -> None:
    from alpha_terminal.paths import state_dir

    assert state == tmp_path / "state"
    assert state_dir() == state
