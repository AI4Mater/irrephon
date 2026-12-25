"""Run the examples of the manual and compare them with the printed output."""

import contextlib
import doctest
import importlib
import io
import re
import unittest
import warnings
from pathlib import Path

import numpy as np

DOCS = Path(__file__).resolve().parents[1] / "docs"
NUMBER = re.compile(r"[-+]?\d+\.?\d*(?:e[-+]?\d+)?")


def blocks(text):
    """Python blocks, each with the text block that follows it or None."""
    found = re.finditer(r"^```python\n(.*?)^```\n(?:\n```text\n(.*?)^```$)?", text, re.S | re.M)
    return [(m[1], m[2]) for m in found]


def same(printed, expected):
    """Equal words, and numbers equal to 2% or two units of the last printed digit."""
    if NUMBER.sub("#", printed).split() != NUMBER.sub("#", expected).split():
        return False
    for a, b in zip(NUMBER.findall(printed), NUMBER.findall(expected), strict=True):
        digits = len(b.partition(".")[2])
        if abs(float(a) - float(b)) > max(2.1 * 10.0**-digits if "." in b else 0, 0.02 * abs(float(b)) * ("." in b)):
            return False
    return True


def run(path):
    """Yield the output and expected text of every example in one namespace."""
    space = {"__name__": "manual"}
    for code, expected in blocks(path.read_text()):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), np.printoptions(linewidth=100):
            exec(compile(code, str(path), "exec"), space)
        yield code, out.getvalue(), expected


class ManualTests(unittest.TestCase):
    def check(self, name):
        count = 0
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for code, printed, expected in run(DOCS / name):
                self.assertEqual(expected is None, not printed, code)
                if expected is not None:
                    self.assertTrue(same(printed, expected), f"{code}\nprinted:\n{printed}\nexpected:\n{expected}")
                    count += 1
        self.assertGreater(count, 0)

    def test_docstrings(self):
        attempted = 0
        for name in ("differences", "harmonic", "order", "order_design", "spectra", "structure"):
            result = doctest.testmod(importlib.import_module(f"irrephon.{name}"))
            self.assertEqual(result.failed, 0, name)
            attempted += result.attempted
        self.assertGreater(attempted, 0)


for page in ["tutorial.md", *sorted(f"theory/{p.name}" for p in (DOCS / "theory").glob("[1-9]*.md"))]:
    name = re.sub(r"\W+", "_", page.removesuffix(".md"))
    setattr(ManualTests, f"test_{name}", lambda self, page=page: self.check(page))


if __name__ == "__main__":
    unittest.main()
