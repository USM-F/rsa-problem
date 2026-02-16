"""Tests for solver output capture redirection."""

import io
import logging
import unittest

from src.helpers.solver_output_capture import capture_solver_output


class TestSolverOutputCaptureExtra(unittest.TestCase):
    """Capture tests; why: solver stdout/stderr must be routed to logs for post-mortem debugging."""

    def test_capture_solver_output_forwards_stdout_to_logger(self):
        """Test stdout forwarding; why: native solver logs are critical; expect: printed line appears in logger; verify: substring in captured logs."""
        buf = io.StringIO()
        log = logging.getLogger("test-capture")
        log.setLevel(logging.DEBUG)
        handler = logging.StreamHandler(buf)
        handler.setLevel(logging.DEBUG)
        log.handlers = [handler]
        log.propagate = False

        with capture_solver_output(
            log, enabled=True, level=logging.INFO, prefix="solver | "
        ):
            print("HELLO_SOLVER", flush=True)

        txt = buf.getvalue()
        self.assertIn("solver | HELLO_SOLVER", txt)

    def test_capture_solver_output_disabled_is_noop(self):
        """Test disabled mode; why: must not change global fds when off; expect: no exception; verify: context exits."""
        buf = io.StringIO()
        log = logging.getLogger("test-capture-noop")
        log.setLevel(logging.DEBUG)
        handler = logging.StreamHandler(buf)
        handler.setLevel(logging.DEBUG)
        log.handlers = [handler]
        log.propagate = False

        with capture_solver_output(log, enabled=False):
            pass

        self.assertEqual(buf.getvalue(), "")
