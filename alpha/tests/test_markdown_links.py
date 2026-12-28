"""Each relative link in our Markdown files leads to a file that is here.

Why it is built this way: a page carried from another repository keeps links to pages that stayed
behind, and a builder who follows one finds nothing. Only files that git tracks or would add are
read, so the environments' own packages are left out. A web address needs a network and is not
tested.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

ALPHA = Path(__file__).resolve().parents[1]
# [words](target) or [words](target "title"); the part after # names a heading and not a file.
LINK = re.compile(r"\]\(<?([^)\s>#]+)[^)]*\)")
ADDRESS = re.compile(r"[a-z][a-z0-9+.-]*:", re.IGNORECASE)


def dead_links(page: Path) -> list[str]:
    targets = LINK.findall(page.read_text(encoding="utf-8"))
    return [t for t in targets if not ADDRESS.match(t) and not (page.parent / t).exists()]


def _pages() -> list[Path]:
    listed = subprocess.run(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard", "--", "*.md"],
        cwd=ALPHA, capture_output=True, text=True, check=True,
    )  # fmt: skip
    # A page that was deleted and not yet committed is still in git's list.
    return [ALPHA / name for name in listed.stdout.split("\0") if name and (ALPHA / name).exists()]


def test_no_page_links_to_a_file_that_is_not_here() -> None:
    pages = _pages()
    assert ALPHA / "README.md" in pages
    dead = {str(p.relative_to(ALPHA)): links for p in pages if (links := dead_links(p))}
    assert dead == {}


@pytest.mark.parametrize(
    ("text", "dead"),
    [
        ("[a](here.md) [b](here.md#part) [c](#part)", []),
        ("[a](https://example.com/gone.md) [b](mailto:a@example.com)", []),
        ("[a](gone.md) and [b](../gone/too.md#part)", ["gone.md", "../gone/too.md"]),
        ('[a](gone.md "a title")', ["gone.md"]),
    ],
)
def test_only_a_relative_link_without_its_file_is_dead(
    tmp_path: Path, text: str, dead: list[str]
) -> None:
    page = tmp_path / "here.md"
    page.write_text(text, encoding="utf-8")
    assert dead_links(page) == dead
