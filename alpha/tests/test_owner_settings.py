"""The owner's own settings: kept private, checked, and never repeated."""

from __future__ import annotations

import os
import stat

import pytest
from alpha_terminal import owner_settings
from alpha_terminal.paths import state_dir

CONTACT = "Test Person test@example.invalid"


def test_contact_is_kept_private_and_a_missing_one_is_one_sentence() -> None:
    assert not owner_settings.has_sec_contact()
    with pytest.raises(owner_settings.OwnerSettingError, match="SEC contact"):
        owner_settings.sec_contact()
    for wrong in ("name", "name@", "a@b.c", "Zoë a@b.c", "x" * 200 + " a@b.c", "A a@b.c d"):
        with pytest.raises(owner_settings.OwnerSettingError) as said:
            owner_settings.save_sec_contact(wrong)
        assert "accents" in str(said.value)
        assert "a@b.c" not in str(said.value)
    owner_settings.save_sec_contact("  Test   Person test@example.invalid ")
    assert owner_settings.sec_contact() == CONTACT
    path = state_dir() / owner_settings.FILE
    assert os.name == "nt" or stat.S_IMODE(path.stat().st_mode) == 0o600
    owner_settings.save_sec_contact("")
    assert not owner_settings.has_sec_contact()
