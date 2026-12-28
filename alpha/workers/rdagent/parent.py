"""End this process when the one that started it is gone.

Why: `kill -9` on the supervisor would otherwise leave a gateway that still spends money and a
worker that still runs beside the next one. macOS has no parent-death signal, so a thread asks.

    python parent.py <command> ...      # the same for a program that is not ours (Ollama)
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import threading
import time


def end_with_parent(sent: int, *, group: bool) -> None:
    """Send `sent` to this process (or its whole group) within a second of the parent's end."""
    parent = os.getppid()

    def watch() -> None:
        while os.getppid() == parent:
            time.sleep(0.5)
        if group:
            os.killpg(os.getpgrp(), sent)
        os.kill(os.getpid(), sent)
        time.sleep(5)
        os.kill(os.getpid(), signal.SIGKILL)

    threading.Thread(target=watch, daemon=True).start()


if __name__ == "__main__":
    end_with_parent(signal.SIGTERM, group=True)
    raise SystemExit(subprocess.call(sys.argv[1:]))
