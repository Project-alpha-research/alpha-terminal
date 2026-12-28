"""Lab program: fetch the Kronos weights once, at fixed revisions, and check each file.

It runs only when the owner allowed it (`alpha_terminal.forecast.allow_weights`). It asks the hub
for the named files of each repository, as nobody: no token is read or sent. The hub publishes a
SHA-256 for a large file and git's own blob id for a small one, so each file is checked by the one
it has; a file that differs is removed.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

from lab_io import ProgramError, serve


def _digest(path: Path, kind: str) -> str:
    if kind == "git":
        data = path.read_bytes()
        return hashlib.sha1(b"blob %d\0" % len(data) + data, usedforsecurity=False).hexdigest()
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, kind).hexdigest()


def main(payload: dict) -> dict:
    os.environ["HF_HOME"] = payload["cache"]  # its own notes stay beside the weights
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import HfHubHTTPError

    kept = []
    for repo in payload["repos"]:
        for name, (kind, expected) in repo["files"].items():
            try:
                path = Path(
                    hf_hub_download(
                        repo["id"],
                        name,
                        revision=repo["revision"],
                        cache_dir=payload["cache"],
                        endpoint=payload.get("endpoint"),
                        token=False,
                    )
                )
            except (HfHubHTTPError, OSError) as error:
                raise ProgramError(
                    f"The weights {repo['id']} could not be fetched ({type(error).__name__}). "
                    "Check the internet connection, then ask again."
                ) from None
            if _digest(path, kind) != expected:
                path.resolve().unlink()
                raise ProgramError(
                    f"The file {name} fetched for {repo['id']} is not the expected one, so it was "
                    "removed."
                )
            kept.append(str(path))
    return {"files": kept}


if __name__ == "__main__":
    serve(main)
