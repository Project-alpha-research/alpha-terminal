"""The upstream guard: their files equal the base release plus the patch file, or the check fails.

The guard is what lets us keep taking their releases, so each way to break it has a test here. Each
test builds a small git repository that stands in for this one.
"""

from __future__ import annotations

import importlib.util
import subprocess
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "alpha_gate", Path(__file__).resolve().parents[1] / "scripts" / "gate.py"
)
assert _SPEC and _SPEC.loader
gate = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(gate)


def git(root: Path, *args: str) -> str:
    done = subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args],
        cwd=root, capture_output=True, text=True, check=True,
    )  # fmt: skip
    return done.stdout.strip()


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """An "upstream release" of two files, then one commit of ours under alpha/."""
    git(tmp_path, "init", "-q", "-b", "main")
    (tmp_path / "their").mkdir()
    (tmp_path / "their" / "server.py").write_text("print('theirs')\n")
    (tmp_path / "their" / "logo.bin").write_bytes(bytes(range(256)))
    git(tmp_path, "add", "-A")
    git(tmp_path, "commit", "-q", "-m", "upstream release")
    base = git(tmp_path, "rev-parse", "HEAD")
    (tmp_path / "alpha").mkdir()
    (tmp_path / "alpha" / "UPSTREAM_BASE").write_text(base + "\n")
    (tmp_path / "alpha" / "upstream.patch").write_bytes(b"")
    (tmp_path / "alpha" / "ours.py").write_text("OURS = True\n")
    (tmp_path / "CLAUDE.md").write_text("rules\n")
    git(tmp_path, "add", "-A")
    git(tmp_path, "commit", "-q", "-m", "our overlay")
    return tmp_path


def test_our_own_files_never_trip_the_guard(repo: Path) -> None:
    assert "no changes allowed" in gate.check_upstream(repo)
    (repo / "alpha" / "new_module.py").write_text("X = 1\n")  # not committed yet: still ours
    (repo / ".github").mkdir()
    (repo / ".github" / "ci.yml").write_text("on: push\n")
    assert "their files equal upstream" in gate.check_upstream(repo)


def test_an_edit_to_their_file_fails_and_names_the_file(repo: Path) -> None:
    (repo / "their" / "server.py").write_text("print('changed')\n")
    with pytest.raises(gate.GuardError, match=r"their/server\.py"):
        gate.check_upstream(repo)
    git(repo, "commit", "-q", "-am", "committed edit")  # a committed edit fails the same way
    with pytest.raises(gate.GuardError, match=r"their/server\.py"):
        gate.check_upstream(repo)


def test_a_binary_change_and_a_deleted_file_fail(repo: Path) -> None:
    (repo / "their" / "logo.bin").write_bytes(b"\x00\x01")
    with pytest.raises(gate.GuardError, match=r"their/logo\.bin"):
        gate.check_upstream(repo)
    git(repo, "checkout", "-q", "--", "their/logo.bin")
    (repo / "their" / "server.py").unlink()
    with pytest.raises(gate.GuardError, match=r"their/server\.py"):
        gate.check_upstream(repo)


def test_a_new_file_beside_their_code_fails(repo: Path) -> None:
    (repo / "their" / "sneaked_in.py").write_text("X = 1\n")
    with pytest.raises(gate.GuardError, match=r"new files outside alpha/: their/sneaked_in\.py"):
        gate.check_upstream(repo)


def test_the_exact_patch_file_allows_one_difference_and_nothing_more(repo: Path) -> None:
    (repo / "their" / "server.py").write_text("print('theirs')\n# ALPHA: one marked line\n")
    base = (repo / "alpha" / "UPSTREAM_BASE").read_text().strip()
    (repo / "alpha" / "upstream.patch").write_bytes(gate.upstream_difference(repo, base))
    assert "patch bytes allowed" in gate.check_upstream(repo)
    (repo / "their" / "server.py").write_text("print('theirs')\n# ALPHA: one marked line\n# more\n")
    with pytest.raises(gate.GuardError, match=r"their/server\.py"):
        gate.check_upstream(repo)


def test_a_base_outside_this_history_or_a_malformed_base_fails(repo: Path) -> None:
    (repo / "alpha" / "UPSTREAM_BASE").write_text("0" * 40 + "\n")
    with pytest.raises(gate.GuardError, match="not part of this history"):
        gate.check_upstream(repo)
    (repo / "alpha" / "UPSTREAM_BASE").write_text("1aa095d\n")
    with pytest.raises(gate.GuardError, match="one full commit id"):
        gate.check_upstream(repo)


def test_the_worker_setting_fails_loud_on_a_bad_value(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ALPHA_GATE_WORKERS", raising=False)
    assert gate._workers() == 1
    monkeypatch.setenv("ALPHA_GATE_WORKERS", "2")
    assert gate._workers() == 2
    for bad in ("0", "-1", "two", ""):
        monkeypatch.setenv("ALPHA_GATE_WORKERS", bad)
        with pytest.raises(ValueError, match="ALPHA_GATE_WORKERS"):
            gate._workers()
