"""Tests for stage timer logging context manager."""

import io
import logging
import unittest

from src.helpers.stage_timer import stage


class TestStageTimerExtra(unittest.TestCase):
    """Stage timer tests; why: production pipeline relies on clear timing markers for profiling and debugging."""

    def test_stage_logs_start_and_end(self):
        """Test start/end markers; why: consistent logs simplify triage; expect: both markers; verify: captured log contains both tokens."""
        buf = io.StringIO()
        log = logging.getLogger("test-stage")
        log.setLevel(logging.INFO)
        handler = logging.StreamHandler(buf)
        handler.setLevel(logging.INFO)
        log.handlers = [handler]
        log.propagate = False

        with stage(log, "unit"):
            pass

        txt = buf.getvalue()
        self.assertIn("==> [START] unit", txt)
        self.assertIn("<== [END] unit", txt)

    def test_stage_logs_end_on_exception(self):
        """Test finally behavior; why: errors must not hide stage end; expect: end marker even if exception; verify: captured log contains END."""
        buf = io.StringIO()
        log = logging.getLogger("test-stage-exc")
        log.setLevel(logging.INFO)
        handler = logging.StreamHandler(buf)
        handler.setLevel(logging.INFO)
        log.handlers = [handler]
        log.propagate = False

        class Boom(Exception):
            pass

        with self.assertRaises(Boom):
            with stage(log, "boom"):
                raise Boom("x")

        txt = buf.getvalue()
        self.assertIn("==> [START] boom", txt)
        self.assertIn("<== [END] boom", txt)
