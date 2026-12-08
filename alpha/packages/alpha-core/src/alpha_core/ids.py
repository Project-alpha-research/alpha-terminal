"""The one home of the lower-case hex identity patterns shared above core."""

from __future__ import annotations

import re
from typing import Final

# Both are fullmatch patterns: use .fullmatch, never .match.
#: A lower-case SHA-256 hex digest (64 characters).
SHA256_RE: Final = re.compile(r"[0-9a-f]{64}")
#: A run id: 16 lower-case hex characters.
RUN_ID_RE: Final = re.compile(r"[0-9a-f]{16}")
