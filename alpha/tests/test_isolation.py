"""A test never sees the real home folder or the data key.

The real LSE Terminal config folder holds the owner's data key, so a test that reached it could
read or overwrite that key. The autouse fixture in conftest.py moves every folder into `tmp_path`.
"""

from __future__ import annotations

import os
from pathlib import Path


def test_home_config_and_key_are_isolated(tmp_path: Path) -> None:
    from lse_terminal.engine.config import config_dir

    assert config_dir().is_relative_to(tmp_path)
    assert Path.home().is_relative_to(tmp_path)
    assert Path(os.environ["BRUE_CONNECT_HOME"]).is_relative_to(tmp_path)
    assert "LSE_API_KEY" not in os.environ
