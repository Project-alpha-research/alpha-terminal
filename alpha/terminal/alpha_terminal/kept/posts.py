"""Keep a post that the owner pasted, as a dated idea.

Why it is built this way: a post is a claim of somebody else. It is stored with the day it came and
nothing more; nothing in ALPHA reads a post into a test. The file only grows: a new line is put
after the bytes that are there, so a damaged line is never lost by the next post.

Example prompt: "Keep this post as an idea."

    from alpha_terminal.kept import keep_post
    print(keep_post("the text of the post", source="where it was", link="https://..."))
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import filelock

from alpha_terminal.engine.datastore import _write_atomically
from alpha_terminal.kept.store import read_lines
from alpha_terminal.paths import state_dir
from alpha_terminal.text import cut

LOCK_TIMEOUT = 30  # seconds
TEXT_CHARS = 4000
# These three limits keep the printed list below 3,000 characters.
MAX_POSTS = 20
SHOWN_CHARS = 100
SOURCE_CHARS = 20


def _path() -> Path:
    return state_dir() / "kept" / "posts.jsonl"


def keep_post(text: str, source: str = "", link: str = "") -> str:
    """Add the post to the kept ones, unless its text is there, and say so in words."""
    whole = text.strip()
    if not whole:
        return "Nothing is kept. Paste the text of the post."
    kept = whole[:TEXT_CHARS]
    path = _path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with filelock.FileLock(f"{path}.lock", timeout=LOCK_TIMEOUT):
            before = path.read_bytes() if path.exists() else b""
            old = next((p for p in read_lines(path, "text")[0] if p["text"] == kept), None)
            post = old or {
                "received_at": datetime.now(UTC).isoformat(timespec="seconds"),
                "text": kept,
                "source": source.strip(),
                "link": link.strip(),
            }
            if old is None:
                gap = b"\n" if before and not before.endswith(b"\n") else b""
                line = json.dumps(post).encode() + b"\n"
                _write_atomically(path.parent, path, before + gap + line)
    except filelock.Timeout:
        return (
            f"Nothing is kept. The file {path} is held by another program for more than "
            f"{LOCK_TIMEOUT} seconds. Close it, then keep the post again."
        )
    except OSError as error:
        return f"Nothing is kept. The file {path} cannot be used ({error}). Check the disk."
    said = ["This post was there already."] if old else []
    said.append(
        f"Kept as an idea of {post['received_at'][:10]}. It is a claim to test, not a signal."
    )
    if len(whole) > TEXT_CHARS:
        said.append(f"Only the first {TEXT_CHARS:,} characters are kept.")
    return " ".join(said)


def kept_posts() -> str:
    """The newest kept posts, each cut to one line, as text to print."""
    posts, whole = read_lines(_path(), "text")
    said = [f"{len(posts)} kept in all, the newest first. Each is a claim to test, not a signal."]
    for post in posts[: -MAX_POSTS - 1 : -1]:
        source = f" ({post['source'][:SOURCE_CHARS]})" if post["source"] else ""
        shown = cut(post["text"], SHOWN_CHARS)
        said.append(f"{post['received_at'][:10]}{source}: {shown}")
    if not posts:
        said = ["No post is kept yet."] if whole else []
    if not whole:
        said.append(
            "The file kept/posts.jsonl cannot be read in full; restore it from the daily backup."
        )
    return "\n".join(said)
