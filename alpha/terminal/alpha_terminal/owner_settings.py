"""Small settings that only the owner can give, kept in one private file.

Why it is built this way: some free sources ask a program to say who uses it. That name and address
belong to the owner, so they are typed once in the terminal, stored in our state folder with rights
for this user alone, and never printed, logged or put in an error. The file is read at each call,
so a change counts at once.
"""

from __future__ import annotations

import json
import re

from alpha_terminal.files import locked, write_whole
from alpha_terminal.paths import state_dir

FILE = "owner-settings.json"
SEC_CONTACT = "sec_contact"
MAX_CHARS = 200
SEC_CONTACT_MISSING = (
    "The SEC wants to know who asks: type your name and email address once in the ALPHA panel, "
    "under System, SEC contact."
)
# "Firstname Lastname name@example.com": words, then one address.
_CONTACT = re.compile(r"[^\s@]+(?: [^\s@]+)* [^\s@]+@[^\s@]+\.[^\s@]+")


class OwnerSettingError(ValueError):
    """A setting is missing, unusable or locked; the message never repeats what was typed."""


def _read() -> dict:
    try:
        found = json.loads((state_dir() / FILE).read_bytes())
    except (OSError, ValueError):
        return {}
    return found if isinstance(found, dict) else {}


def _tidy(text: object) -> str:
    return " ".join(text.split()) if isinstance(text, str) else ""


def _usable(contact: str) -> bool:
    # A header holds plain letters only; an accent would make every request fail.
    return bool(
        contact.isascii()
        and contact.isprintable()
        and len(contact) <= MAX_CHARS
        and _CONTACT.fullmatch(contact)
    )


def save_sec_contact(text: str) -> None:
    contact = _tidy(text)
    if contact and not _usable(contact):
        raise OwnerSettingError(
            "Type a name and an email address, without accents, such as: "
            "Firstname Lastname name@example.com"
        )
    path = state_dir() / FILE
    with locked(path, OwnerSettingError):
        kept = {k: v for k, v in _read().items() if k != SEC_CONTACT}
        if contact:
            kept[SEC_CONTACT] = contact
        # The temporary file is made for this user alone (mkstemp), and the rename keeps that.
        write_whole(path, json.dumps(kept).encode())


def sec_contact() -> str:
    """The owner's contact for the SEC, or `OwnerSettingError` with one sentence."""
    contact = _tidy(_read().get(SEC_CONTACT))
    if not _usable(contact):
        raise OwnerSettingError(SEC_CONTACT_MISSING)
    return contact


def has_sec_contact() -> bool:
    return _usable(_tidy(_read().get(SEC_CONTACT)))
