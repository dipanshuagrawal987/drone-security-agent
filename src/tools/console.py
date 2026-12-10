"""Console output designed to be filmed: a header per step, a progress bar, one summary
line per step, and a final box with the results (BUILD_SPEC_V3 Section 4)."""
from __future__ import annotations

import shutil
import sys
import time


def setup() -> None:
    """Make sure the box and bar characters print on Windows terminals too."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass


def width() -> int:
    return max(60, min(100, shutil.get_terminal_size((90, 20)).columns - 2))


def title(text: str) -> None:
    w = width()
    print()
    print("╔" + "═" * (w - 2) + "╗")
    print("║ " + text.ljust(w - 4)[: w - 4] + " ║")
    print("╚" + "═" * (w - 2) + "╝")


def step(n: int, total: int, text: str) -> None:
    print()
    print(f"[{n}/{total}] {text}")
    print("      " + "─" * (width() - 8))


def info(text: str) -> None:
    print(f"      {text}")


def ok(text: str) -> None:
    print(f"      ✔ {text}")


def warn(text: str) -> None:
    print(f"      ⚠ {text}")


def fail(text: str) -> None:
    print(f"      ✘ {text}")


class Progress:
    """A one-line progress bar: ██████░░░░ 120/176 frames  58 frames/s"""

    def __init__(self, total: int, unit: str = "frames"):
        self.total, self.unit, self.t0, self.last = max(1, total), unit, time.perf_counter(), 0.0

    def update(self, done: int, extra: str = "") -> None:
        now = time.perf_counter()
        if done < self.total and now - self.last < 0.1:
            return
        self.last = now
        bar_w = 30
        filled = int(bar_w * done / self.total)
        rate = done / (now - self.t0) if now > self.t0 else 0.0
        line = f"      {'█' * filled}{'░' * (bar_w - filled)} {done}/{self.total} {self.unit}  {rate:.0f}/s {extra}"
        sys.stdout.write("\r" + line.ljust(width()))
        sys.stdout.flush()
        if done >= self.total:
            sys.stdout.write("\n")

    @property
    def seconds(self) -> float:
        return time.perf_counter() - self.t0


def box(lines: list[str], heading: str = "") -> None:
    w = width()
    print()
    top = "┌─ " + heading + " " if heading else "┌"
    print(top + "─" * (w - len(top) - 1) + "┐")
    for line in lines:
        print("│ " + line.ljust(w - 4)[: w - 4] + " │")
    print("└" + "─" * (w - 2) + "┘")
