"""Tests for the container's CPU load (host/cpu.py). Run: python3 -m unittest discover -s test/python"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "app" / "backend"))

from strata_webui.host import cpu  # noqa: E402


class CpuLoadTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.cg = Path(self._tmp.name)
        self.now = 100.0
        self.load = cpu.CpuLoad(self.cg, clock=lambda: self.now)

    def stat(self, usec: int, quota: str = "max 100000") -> None:
        (self.cg / "cpu.stat").write_text(f"usage_usec {usec}\nuser_usec 1\nsystem_usec 1\n")
        (self.cg / "cpu.max").write_text(quota + "\n")

    def test_share_of_the_quota(self) -> None:
        # a quota of 4 CPUs (400000/100000): 2 s of CPU time in 1 s is half of it
        self.stat(10_000_000, "400000 100000")
        self.assertEqual(self.load.read(), {"pct": None, "cpus": 4.0})     # first read: nothing to compare yet
        self.now += 1.0
        self.stat(12_000_000, "400000 100000")
        self.assertEqual(self.load.read()["pct"], 50.0)

    def test_close_reads_keep_the_last_figure(self) -> None:
        self.stat(0, "100000 100000")
        self.load.read()
        self.now += 1.0
        self.stat(250_000, "100000 100000")
        self.assertEqual(self.load.read()["pct"], 25.0)
        self.now += 0.1                                  # another tab asks at once
        self.stat(350_000, "100000 100000")
        self.assertEqual(self.load.read()["pct"], 25.0)

    def test_no_quota_counts_the_cpus_it_may_run_on(self) -> None:
        self.stat(0)
        self.assertGreaterEqual(self.load.read()["cpus"], 1)

    def test_without_cgroup_v2(self) -> None:
        self.assertEqual(self.load.read()["pct"], None)
        self.now += 1.0
        self.assertEqual(self.load.read()["pct"], None)


if __name__ == "__main__":
    unittest.main()
