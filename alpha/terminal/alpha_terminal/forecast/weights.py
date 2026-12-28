"""Which Kronos weights we use, whether they are on this computer, and the one way to fetch them.

Why it is built this way: the weights are a download the owner allows once, never a side effect of a
forecast. So the forecast only looks for the files and says how to allow them, and the revisions,
sizes and checksums are fixed here: the same name can never bring another model later.
"""

from __future__ import annotations

from pathlib import Path

from alpha_terminal.lab import run_lab
from alpha_terminal.paths import state_dir

# Read from the hub's public listing on 2026-12-26 (no weights were fetched for it).
REPOS = (
    {
        "id": "NeoQuasar/Kronos-small",
        "revision": "901c26c1332695a2a8f243eb2f37243a37bea320",
        "bytes": 98_980_656,
        "files": {
            "config.json": ("git", "66df12427eadc6ad1980fae63ad5aef4f93bc9d6"),
            "model.safetensors": (
                "sha256",
                "b082dfcbd8e8c142a725c8bbb99781802f38fec81210e13479effb32b3c3e020",
            ),
        },
    },
    {
        "id": "NeoQuasar/Kronos-Tokenizer-base",
        "revision": "0e0117387f39004a9016484a186a908917e22426",
        "bytes": 15_842_368,
        "files": {
            "config.json": ("git", "050b676e14720956dc6ff93a755e65dee5536807"),
            "model.safetensors": (
                "sha256",
                "59d85f6af76a2c3b8240ea06cb21db4213b4eeca053f246b23e29cf832fc6bee",
            ),
        },
    },
)
DOWNLOAD_TIMEOUT = 580.0


def weights_folder() -> Path:
    return state_dir() / "models"


def weights_here() -> bool:
    return all(
        (_snapshot(repo) / name).exists()  # a link to the file, so a half fetch does not count
        for repo in REPOS
        for name in repo["files"]
    )


def _snapshot(repo: dict) -> Path:
    """Where the hub library keeps one revision of a repository."""
    name = "models--" + repo["id"].replace("/", "--")
    return weights_folder() / name / "snapshots" / repo["revision"]


def missing_sentence() -> str:
    size = sum(repo["bytes"] for repo in REPOS) / 1e6
    names = " and ".join(repo["id"] for repo in REPOS)
    return (
        f"The Kronos weights are not on this computer; to allow one download of {size:.0f} MB from "
        f"huggingface.co ({names}), run: from alpha_terminal.forecast import allow_weights; "
        "allow_weights()"
    )


def hub_model() -> dict:
    """What the lab needs to load the weights from our folder, offline."""
    model, tokenizer = REPOS
    return {
        "kind": "kronos",
        "model": model["id"],
        "model_revision": model["revision"],
        "tokenizer": tokenizer["id"],
        "tokenizer_revision": tokenizer["revision"],
        "cache": str(weights_folder()),
    }


def allow_weights(*, endpoint: str | None = None) -> str:
    """Fetch the weights now. Call it only when the owner has said yes to the download."""
    if weights_here():
        return "The Kronos weights are already on this computer."
    folder = weights_folder()
    folder.mkdir(parents=True, exist_ok=True)
    payload = {"repos": list(REPOS), "cache": str(folder), "endpoint": endpoint}
    run_lab("kronos_weights", payload, DOWNLOAD_TIMEOUT)
    return f"The Kronos weights are on this computer, in {folder}. Run the forecast again."
