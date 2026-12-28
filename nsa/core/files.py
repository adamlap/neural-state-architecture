"""File operations that behave the same on Linux and Windows."""
from __future__ import annotations

import os
import time


def replace_file(source, destination, *, timeout: float = 2.0) -> None:
    """Atomically replace ``destination``, waiting out short-lived Windows locks.

    Windows refuses the rename while another thread or process has the destination
    open, for example during a concurrent save or a virus scan. Elsewhere a refusal
    is a real permission problem, so it is raised at once.
    """
    deadline = time.monotonic() + timeout
    while True:
        try:
            os.replace(source, destination)
            return
        except PermissionError:
            if os.name != "nt" or time.monotonic() >= deadline:
                raise
            time.sleep(0.005)
