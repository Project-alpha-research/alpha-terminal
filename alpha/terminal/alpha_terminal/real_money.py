"""The written list of what must be in place before any real money.

Prompt that leads here: "What must be in place before I use real money?"

Why it is built this way: ALPHA trades on paper only, and rules for real money are best written
before the day somebody wants it. So this is a page to fill in, and no code reads its limits. The
page stands beside this module because the docs folder is not in the installed package.
"""

from __future__ import annotations

from pathlib import Path


def before_real_money() -> str:
    """The list as text, with an empty line for each number that is the owner's to write."""
    return Path(__file__).with_name("before_real_money.md").read_text(encoding="utf-8").strip()
