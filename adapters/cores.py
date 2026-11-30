"""Machine-wide cap on concurrent CPU-bound subprocesses (user, 2026-11-30:
at most 64 cores). Each engine run or prewarm shard holds one of
INFEREVO_MAX_CORES slots (default 64) while it runs; slots are flock()ed
files, so the cap holds across processes and nesting (search -> evaluation
-> probes / prewarm) and a crashed holder releases its slot. One slot is one
engine process: a Tier-3 engine waits while its worker prices a miss, so the
pair uses about one core.
"""
from __future__ import annotations

import fcntl
import os
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

LOCKS = Path(tempfile.gettempdir()) / "inferevo-cores"


def limit() -> int:
    return max(1, int(os.environ.get("INFEREVO_MAX_CORES", "64")))


@contextmanager
def core():
    LOCKS.mkdir(exist_ok=True)
    n, start = limit(), os.getpid()
    while True:
        for i in range(n):
            fd = os.open(LOCKS / f"slot-{(start + i) % n}", os.O_CREAT | os.O_RDWR, 0o600)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                os.close(fd)
                continue
            try:
                yield
            finally:
                fcntl.flock(fd, fcntl.LOCK_UN)
                os.close(fd)
            return
        time.sleep(0.2)
