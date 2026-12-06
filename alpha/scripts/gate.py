"""The one check for our own code in this repository.

Their code (everything outside `alpha/`, `.github/` and `CLAUDE.md`) is not ours to lint, format or
change. This script checks only what we add. It also proves that their files still equal the
upstream release named in `alpha/UPSTREAM_BASE`, except for the exact difference stored in
`alpha/upstream.patch`. That proof is what keeps their releases mergeable.

    python alpha/scripts/gate.py check      # ruff, our tests, then the upstream guard
    python alpha/scripts/gate.py upstream   # the upstream guard alone (standard library only)

`check` needs our environment (`uv sync --project alpha`); `upstream` needs only git.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ALPHA = Path(__file__).resolve().parents[1]
ROOT = ALPHA.parent
# What is ours at the repository root. Every other path belongs to upstream.
OURS = ("alpha", ".github", "CLAUDE.md")


class GuardError(Exception):
    """Their files differ from the upstream base in a way the patch file does not allow."""


def _git(root: Path, *args: str) -> bytes:
    done = subprocess.run(["git", *args], cwd=root, capture_output=True, check=False)
    if done.returncode:
        raise GuardError(f"git {' '.join(args[:2])} failed: {done.stderr.decode()[-300:]}")
    return done.stdout


def _their_paths() -> list[str]:
    return [".", *(f":(exclude){path}" for path in OURS)]


def upstream_difference(root: Path, base: str) -> bytes:
    """Their tracked files in the work tree against the base, as one stable patch.

    Full blob ids and no rename detection: the bytes then depend only on the content, not on the
    size of the repository or on git's settings.
    """
    return _git(
        root, "diff", "--full-index", "--binary", "--no-color", "--no-ext-diff", "--no-renames",
        base, "--", *_their_paths(),
    )  # fmt: skip


def check_upstream(root: Path = ROOT) -> str:
    """Raise GuardError unless their files equal the base release plus the patch file."""
    base = (root / "alpha" / "UPSTREAM_BASE").read_text().strip()
    if len(base) != 40 or any(c not in "0123456789abcdef" for c in base):
        raise GuardError("alpha/UPSTREAM_BASE must hold one full commit id of the upstream release")
    inside = subprocess.run(
        ["git", "merge-base", "--is-ancestor", base, "HEAD"], cwd=root, capture_output=True,
        check=False,
    )  # fmt: skip
    if inside.returncode:
        raise GuardError(
            f"the upstream base {base[:10]} is not part of this history. In a shallow copy, fetch "
            "the full history first."
        )
    allowed = (root / "alpha" / "upstream.patch").read_bytes()
    actual = upstream_difference(root, base)
    if actual != allowed:
        names = _git(root, "diff", "--name-only", "--no-renames", base, "--", *_their_paths())
        changed = names.decode().split()
        shown = ", ".join(changed[:8]) or "none"
        raise GuardError(
            "their files differ from the upstream base in a way alpha/upstream.patch does not "
            f"allow. Files that differ from the base: {shown}. Put our code under alpha/. A change "
            "to their files needs the owner's yes and the patch file made again."
        )
    extra = _git(root, "ls-files", "--others", "--exclude-standard", "--", *_their_paths())
    if extra.strip():
        shown = ", ".join(extra.decode().split()[:8])
        raise GuardError(f"new files outside alpha/: {shown}. Our files go under alpha/.")
    size = "no changes" if not allowed else f"{len(allowed)} patch bytes"
    return f"their files equal upstream {base[:10]} ({size} allowed)"


def _run(label: str, argv: list[str], env: dict[str, str] | None = None) -> bool:
    print(f"== {label}", flush=True)
    return subprocess.run(argv, cwd=ROOT, env=env, check=False).returncode == 0


def _workers() -> int:
    raw = os.environ.get("ALPHA_GATE_WORKERS")
    if raw is None:
        return 1
    if not raw.isdigit() or int(raw) < 1:
        raise ValueError(f"ALPHA_GATE_WORKERS must be a whole number of 1 or more, got {raw!r}")
    return int(raw)


def check() -> int:
    py = sys.executable
    ok = _run("ruff check", [py, "-m", "ruff", "check", "alpha"])
    ok &= _run("ruff format", [py, "-m", "ruff", "format", "--check", "alpha"])
    # Each test run gets its own home and config folder: a test must never read or write the real
    # ~/.config/lse-terminal, which holds the owner's data key.
    with tempfile.TemporaryDirectory(prefix="alpha-gate-") as tmp:
        env = dict(os.environ)
        env.update(
            HOME=f"{tmp}/home",
            LSE_TERMINAL_CONFIG_DIR=f"{tmp}/config",
            BRUE_CONNECT_HOME=f"{tmp}/brue",
            PYTHONDONTWRITEBYTECODE="1",
        )
        os.makedirs(f"{tmp}/home")
        argv = [py, "-m", "pytest", "-q", "--rootdir", str(ALPHA), "-c",
                str(ALPHA / "pyproject.toml"), str(ALPHA / "tests")]  # fmt: skip
        workers = _workers()
        if workers > 1:
            argv += ["-n", str(workers)]
        ok &= _run("our tests", argv, env)
    print("== upstream guard", flush=True)
    try:
        print(check_upstream())
    except GuardError as error:
        print(f"FAILED: {error}")
        ok = False
    print("check: passed" if ok else "check: FAILED")
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("command", choices=("check", "upstream"))
    command = parser.parse_args(argv).command
    if command == "check":
        return check()
    try:
        print(check_upstream())
    except GuardError as error:
        print(f"FAILED: {error}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
