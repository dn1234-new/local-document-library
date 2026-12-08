"""Progress lines for long steps (reading a big PDF, embedding many chunks), on stderr.

    p = Progress("Embedding", total=3954, unit="chunks")
    p.update(640)   ->  "  Embedding: 640 of 3,954 chunks (16%), about 3 min left"

A line is printed at most every EVERY seconds, so short steps print nothing. The last
line ("done in ...") is printed only if an earlier line was.
"""
import sys
import time

EVERY = 5.0
CURRENT: dict | None = None   # the step in progress now: {"what", "done", "total"} (read by the chat server)


def _duration(seconds: float) -> str:
    if seconds < 90:
        return f"{max(1, round(seconds))} s"
    if seconds < 90 * 60:
        return f"{round(seconds / 60)} min"
    return f"{seconds / 3600:.1f} h"


class Progress:
    def __init__(self, what: str, total: int, unit: str, every: float = EVERY, out=None):
        self.what, self.total, self.unit, self.every = what, total, unit, every
        self.out = out or sys.stderr
        self.start = self.last = time.monotonic()
        self.shown = False

    def line(self, done: int) -> str:
        elapsed = time.monotonic() - self.start
        pct = round(100 * done / self.total) if self.total else 100
        text = f"  {self.what}: {done:,} of {self.total:,} {self.unit} ({pct}%)"
        if 0 < done < self.total:
            text += f", about {_duration(elapsed / done * (self.total - done))} left"
        return text

    def update(self, done: int) -> None:
        global CURRENT
        now = time.monotonic()
        CURRENT = None if done >= self.total else {"what": self.what, "done": done, "total": self.total}
        if done >= self.total:
            if self.shown:
                print(f"  {self.what}: all {self.total:,} {self.unit} done in {_duration(now - self.start)}",
                      file=self.out, flush=True)
            return
        if now - self.last >= self.every:
            print(self.line(done), file=self.out, flush=True)
            self.last, self.shown = now, True
