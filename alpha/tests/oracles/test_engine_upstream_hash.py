"""Our engine reuses three of their files, so a change in one of them must be seen and reviewed.

The engine subclasses their script runner and relies on its accounting and on the shapes in the
contract and research files. The hashes below were measured on 2026-12-08 at upstream 1aa095d.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import lse_terminal.backtest
import pytest

EXPECTED = {
    "runner.py": "28db1015e20e96e4e211dce2746e90ab0665ff80bd2c7762577184470dbcc8a6",
    "research.py": "b0d3dda094168163afe1042f353c35f62d09d136052fd633d7689599c8133202",
    "contract.py": "cbb35792800b37eb36218e853bc4e5a9c230bbf3e411b6c5bd01a70922be21f4",
}


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_their_backtest_file_is_unchanged(name: str) -> None:
    folder = Path(lse_terminal.backtest.__file__).parent
    found = hashlib.sha256((folder / name).read_bytes()).hexdigest()
    assert found == EXPECTED[name], (
        f"their lse_terminal/backtest/{name} changed (sha256 {found}). "
        "Our engine reuses its parts: review alpha_terminal/engine against the change, "
        "then store the new hash here."
    )
