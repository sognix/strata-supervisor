"""How busy the CPU is for this container: the processes in it (supervisor, Strata, its engine), not the whole host.

cgroup v2 counts the CPU time of the container in cpu.stat (`usage_usec`). The load is the time used between two
samples over the time the container could have used: the wall time times the CPUs it may use (the quota in
cpu.max, else the CPUs this process may run on). 100 % means every such CPU was busy. /proc/stat would give the
whole host (every container and Unraid itself); the dashboard shows what the model costs (user, 2026-12-10).
"""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path
from typing import Callable

MIN_SAMPLE_S = 0.5  # two status reads closer than this (several open tabs) keep the last figure


def usage_usec(cgroup_dir: Path) -> int | None:
    """CPU time used by the container since it started, in microseconds; None without cgroup v2."""
    try:
        for line in (cgroup_dir / "cpu.stat").read_text(encoding="ascii").splitlines():
            key, _, value = line.partition(" ")
            if key == "usage_usec" and value.strip().isdigit():
                return int(value)
    except OSError:
        pass
    return None


def cpus_allowed(cgroup_dir: Path) -> float:
    """How many CPUs the container may use: the quota from cpu.max ("<quota> <period>" or "max <period>"),
    never more than the CPUs it may run on."""
    try:
        count = float(len(os.sched_getaffinity(0)))
    except (AttributeError, OSError):
        count = float(os.cpu_count() or 1)
    try:
        quota, _, period = (cgroup_dir / "cpu.max").read_text(encoding="ascii").strip().partition(" ")
        if quota.isdigit() and period.isdigit() and int(period) > 0:
            count = min(count, int(quota) / int(period))
    except OSError:
        pass
    return max(count, 0.01)


class CpuLoad:
    """The container's CPU load between the last two reads. The first read has no figure yet."""

    def __init__(self, cgroup_dir: Path = Path("/sys/fs/cgroup"), clock: Callable[[], float] = time.monotonic) -> None:
        self._cgroup_dir = cgroup_dir
        self._clock = clock
        self._lock = threading.Lock()
        self._last: tuple[float, int] | None = None
        self._pct: float | None = None

    def read(self) -> dict:
        """`{"pct": 0-100 or None, "cpus": CPUs the container may use}`."""
        cpus = cpus_allowed(self._cgroup_dir)
        used = usage_usec(self._cgroup_dir)
        now = self._clock()
        with self._lock:
            if used is None:
                self._last, self._pct = None, None
            elif self._last is None or used < self._last[1]:
                self._last = (now, used)          # first sample, or the counter started over
            elif now - self._last[0] >= MIN_SAMPLE_S:
                seconds = now - self._last[0]
                self._pct = min(100.0, max(0.0, 100.0 * (used - self._last[1]) / 1e6 / (seconds * cpus)))
                self._last = (now, used)
            return {"pct": None if self._pct is None else round(self._pct, 1), "cpus": round(cpus, 2)}
