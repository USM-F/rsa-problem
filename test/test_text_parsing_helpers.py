"""Unit tests for deterministic TXT parsing helpers."""

import tempfile
import unittest
from pathlib import Path

from src.helpers.text_parsing import parse_three_ints, parse_two_ints, read_data_lines


class TestTextParsingHelpers(unittest.TestCase):
    """Tests for read_data_lines/parse_*; why: parsing is the first fail-fast barrier for optimization pipelines."""

    def test_read_data_lines_strips_comments_and_blanks(self):
        """Test comment/blank filtering; why: inputs may contain noise; expect: only data lines remain; verify: exact list equality."""
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "in.txt"
            p.write_text(
                "\n".join(
                    [
                        "",
                        "# full line comment",
                        "  # indented comment",
                        "1 2",
                        "",
                        "3 4   ",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            self.assertEqual(read_data_lines(p), ["1 2", "3 4"])

    def test_read_data_lines_empty_raises(self):
        """Test empty input rejection; why: mathematical core must not run on empty data; expect: ValueError; verify: assertRaises."""
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "empty.txt"
            p.write_text("\n# only comment\n\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                read_data_lines(p)

    def test_parse_two_ints_valid(self):
        """Test parse_two_ints; why: headers use 2 ints; expect: tuple of ints; verify: equality."""
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "x.txt"
            p.write_text("ignored\n", encoding="utf-8")
            self.assertEqual(parse_two_ints("10 20", p, ctx="hdr"), (10, 20))

    def test_parse_two_ints_invalid_arity_raises(self):
        """Test arity enforcement; why: prevents silent format drift; expect: ValueError; verify: assertRaises."""
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "x.txt"
            p.write_text("ignored\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                parse_two_ints("1 2 3", p, ctx="hdr")

    def test_parse_three_ints_invalid_type_raises(self):
        """Test type enforcement; why: prevents non-integer tokens entering model; expect: ValueError; verify: assertRaises."""
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "x.txt"
            p.write_text("ignored\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                parse_three_ints("1 a 3", p, ctx="demand")
