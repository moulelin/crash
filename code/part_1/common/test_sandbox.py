"""Regression tests for suite-level failure precedence in sandbox.py."""

import subprocess
import unittest
from unittest.mock import patch

import sandbox


ITEM = {
    "kind": "stdio",
    "inputs": ["first\n", "second\n"],
    "outputs": ["expected\n", "expected\n"],
    "time_limit": 1,
}


def completed(stdout="expected\n", returncode=0, stderr=""):
    return subprocess.CompletedProcess([], returncode, stdout=stdout, stderr=stderr)


class FailurePrecedenceTest(unittest.TestCase):
    def test_later_runtime_error_overrides_wrong_answer(self):
        with patch.object(sandbox.subprocess, "run", side_effect=[
            completed(stdout="wrong\n"), completed(returncode=1, stderr="boom")
        ]):
            self.assertEqual(sandbox.run_code("pass", ITEM), "runtime_error")

    def test_later_timeout_overrides_wrong_answer(self):
        with patch.object(sandbox.subprocess, "run", side_effect=[
            completed(stdout="wrong\n"), subprocess.TimeoutExpired("python", 1)
        ]):
            self.assertEqual(sandbox.run_code("pass", ITEM), "timeout")

    def test_later_runtime_error_overrides_timeout(self):
        with patch.object(sandbox.subprocess, "run", side_effect=[
            subprocess.TimeoutExpired("python", 1), completed(returncode=1, stderr="boom")
        ]):
            self.assertEqual(sandbox.run_code("pass", ITEM), "runtime_error")

    def test_wrong_answer_after_all_tests_finish(self):
        with patch.object(sandbox.subprocess, "run", side_effect=[
            completed(stdout="wrong\n"), completed(stdout="expected\n")
        ]):
            self.assertEqual(sandbox.run_code("pass", ITEM), "wrong_answer")

    def test_verbose_uses_same_precedence(self):
        with patch.object(sandbox.subprocess, "run", side_effect=[
            completed(stdout="wrong\n"), subprocess.TimeoutExpired("python", 1)
        ]):
            label, detail = sandbox.run_code_verbose("pass", ITEM)
        self.assertEqual(label, "timeout")
        self.assertIn("time limit", detail)


if __name__ == "__main__":
    unittest.main()
