"""No key and no home folder of a person in our files: this repository is public.

Why it is built this way: many changes land here without a person who reads each file, so a test
reads them all. It names the file, the line and the kind, and never the value, because the output
of a check is public too. The examples are put together from parts, so this file has no hit itself.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
# Names of the RD-Agent gateway and worker, and of one reading of a run, that stand beside the word
# "key" and are no key. Each is a whole value, letter for letter: a looser shape, such as "words
# with _" or "after ==", could hide a key.
PLAIN_NAMES = (
    "report_embedding_stats",
    "reasoning_effort",
    "ALPHA_GATEWAY_API_BASE",
    "LM_STUDIO_API_BASE",
    "alphaTrialCountNote",
)
KINDS = {
    "a home folder": r"(?<![\w.-])/(?:Users|home)/[A-Za-z0-9_][\w.-]*",
    # The look-behind keeps words such as "risk-" out.
    "an sk- key": r"(?<![A-Za-z0-9])sk-[\w-]{16}",
    "a GitHub token": r"gh[pousr]_\w{20}|github_pat_\w",
    "an AWS key": r"AKIA[0-9A-Z]{16}",
    "a private key": r"-----BEGIN [A-Z ]*PRIVATE KEY",
    # In quotes: any case of the name, also as `KEY: str = "..."`, `"key": "..."`, `"KEY", "..."`.
    # A value with *, <, > or a brace is a marker or a template and not a key.
    "a value given to a key name": (
        r"(?i:KEY|TOKEN|SECRET|PASSWORD)[\"']?\]?\s*(?::[^=\"']{1,30})?[:=,]{1,2}\s*"
        rf"[\"'](?!(?:{'|'.join(PLAIN_NAMES)})[\"'])[^\s\"'*<>{{}}]{{16,}}[\"']"
        # Without quotes, as in an .env file: capital names only, and no call. In code, a small
        # name is given other names all the time.
        r"|(?:KEY|TOKEN|SECRET|PASSWORD)\s*[:=]\s*[\w+/.=-]{16,}+(?![(\[])"
    ),
}


def private_lines(text: str) -> list[tuple[int, str]]:
    """The line number and the kind of each hit, and never the value."""
    return [
        (number, kind)
        for number, line in enumerate(text.splitlines(), 1)
        for kind, shape in KINDS.items()
        if re.search(shape, line)
    ]


VALUE = "a1B2" * 5


@pytest.mark.parametrize(
    ("line", "kind"),
    [
        ("see /" + "Users/somebody/alpha", "a home folder"),
        ('path = "/' + 'home/somebody"', "a home folder"),
        ("sk" + "-" + VALUE, "an sk- key"),
        *(("gh" + letter + "_" + VALUE, "a GitHub token") for letter in "pousr"),
        ("github" + "_pat_" + VALUE, "a GitHub token"),
        ("AK" + "IA" + "A1B2" * 4, "an AWS key"),
        ("-----BEGIN " + "PRIVATE KEY-----", "a private key"),
        ("-----BEGIN RSA " + "PRIVATE KEY-----", "a private key"),
        *(
            (f'MY_{name} = "{VALUE}"', "a value given to a key name")
            for name in ("KEY", "TOKEN", "SECRET", "PASSWORD")
        ),
        (f"LSE_API_KEY={VALUE}", "a value given to a key name"),
        (f'"api_key": "{VALUE}"', "a value given to a key name"),
        (f'API_KEY: str = "{VALUE}"', "a value given to a key name"),
        (f'monkeypatch.setenv("API_KEY", "{VALUE}")', "a value given to a key name"),
        (f'if key == "{VALUE}":', "a value given to a key name"),
        # A plain name hides only itself: not a longer value, and not a key on the same line.
        *(
            (line, "a value given to a key name")
            for name in PLAIN_NAMES
            for line in (
                f'KEY = "{name}{VALUE}"',
                f'KEY = "{VALUE}{name}"',
                f'if key == "{name}": key = "{VALUE}"',
            )
        ),
    ],
)
def test_each_shape_is_found_on_its_line(line: str, kind: str) -> None:
    assert private_lines(f"first\n{line}\nlast") == [(2, kind)]


@pytest.mark.parametrize(
    "line",
    [
        "alpha/terminal/alpha_terminal/home/board.py",
        "/home/<name>/x",
        f'"sha256": "{"0a" * 32}"',
        'KEY = "short"',
        "a risk-adjusted-return-of-the-year",
        "API_KEY = read_the_key_of_the_owner()",
        'if key == "report_embedding_stats" and type(value) is not bool:',
        'elif key == "reasoning_effort":',
        'if key == "alphaTrialCountNote":',
        'NAMES = ("ALPHA_GATEWAY_API_KEY", "ALPHA_GATEWAY_API_BASE")',
        'NAMES = {"LM_STUDIO_API_KEY", "LM_STUDIO_API_BASE"}',
    ],
)
def test_ordinary_lines_are_no_hit(line: str) -> None:
    assert private_lines(line) == []


def test_nothing_private_is_in_our_files() -> None:
    listed = subprocess.run(
        ["git", "ls-files", "-z", "alpha", ".github", "CLAUDE.md"],
        cwd=ROOT,
        capture_output=True,
        check=True,
    )
    names = [name for name in listed.stdout.decode().split("\0") if name]
    assert "CLAUDE.md" in names
    hits = []
    for name in names:
        path = ROOT / name
        # A file that was just deleted is still in git's list.
        raw = path.read_bytes() if path.is_file() else b""
        if b"\0" in raw:  # not text, by git's own rule
            continue
        found = private_lines(raw.decode("utf-8", "replace"))
        hits += [f"{name}:{number}: {kind}" for number, kind in found]
    assert not hits, "Private things in a public repository:\n" + "\n".join(hits)
