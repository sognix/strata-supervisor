"""Error messages: prefix by who reports it, every one logged, repeats logged once (core/messages.py)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "app" / "backend"))

from strata_webui.core import messages  # noqa: E402


class MessagesTest(unittest.TestCase):
    def setUp(self) -> None:
        messages._last.clear()
        patcher = mock.patch.object(messages, "log")
        self.log = patcher.start()
        self.addCleanup(patcher.stop)

    def test_prefix_and_log(self) -> None:
        self.assertEqual(messages.strata_error("No such model."), "Strata error: No such model.")
        self.assertEqual(messages.supervisor_error("Port busy."), "Strata Supervisor error: Port busy.")
        self.assertEqual([c.args for c in self.log.call_args_list],
                         [("[X]", "Strata error: No such model."), ("[X]", "Strata Supervisor error: Port busy.")])

    def test_no_double_prefix(self) -> None:
        self.assertEqual(messages.strata_error("Strata error: x"), "Strata error: x")
        self.assertEqual(messages.supervisor_error("Strata error: x"), "Strata error: x")

    def test_repeat_logged_once_until_it_changes_or_clears(self) -> None:
        for _ in range(3):
            messages.maybe(messages.strata_error, "stuck", "model-state")
        messages.maybe(messages.strata_error, "other", "model-state")
        self.assertIsNone(messages.maybe(messages.strata_error, None, "model-state"))
        messages.maybe(messages.strata_error, "other", "model-state")
        self.assertEqual(self.log.call_count, 3)


if __name__ == "__main__":
    unittest.main()
