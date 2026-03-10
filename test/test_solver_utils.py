"""Tests for shared solver utility helpers."""

import unittest

from src.signal_routing.solver_utils import build_solve_params


class TestSolverUtils(unittest.TestCase):
    """Shared solver utility tests."""

    def test_build_solve_params_honors_emit_solver_output(self):
        """Solve parameters must preserve the requested output flag."""

        class Cfg:
            class solver:
                time_limit_sec = 5.0
                threads = 1
                relative_gap = 0.0
                random_seed = 0

        quiet = build_solve_params(Cfg, emit_solver_output=False)
        noisy = build_solve_params(Cfg, emit_solver_output=True)

        self.assertFalse(quiet.enable_output)
        self.assertTrue(noisy.enable_output)
