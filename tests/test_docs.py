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
NUMBER = re.compile(r"[-+]?\d+\.?\d*(?:[eE][-+]?\d+)?")


def blocks(text):
    """Python blocks, each with the text block that follows it or None."""
    found = re.finditer(r"^```python\n(.*?)^```\n(?:\n```text\n(.*?)^```$)?", text, re.S | re.M)
    return [(m[1], m[2]) for m in found]


def same(printed, expected):
    """Equal words, equal integers, and decimals equal to one unit of the last printed digit."""
    # A minus sign can take the place of the space that NumPy puts after a bracket.
    words = [re.sub(r"\[\s+", "[", NUMBER.sub("#", s)).split() for s in (printed, expected)]
    if words[0] != words[1]:
        return False
    for a, b in zip(NUMBER.findall(printed), NUMBER.findall(expected), strict=True):
        mantissa, _, exponent = b.lower().partition("e")
        unit = 10.0 ** (int(exponent or 0) - len(mantissa.partition(".")[2])) if "." in b else 0
        if abs(float(a) - float(b)) > 1.01 * unit:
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
        text = (DOCS / name).read_text()
        fences = re.findall(r"^```(.*)$", text, re.M)
        self.assertEqual(set(fences[1::2]), {""})
        self.assertLessEqual(set(fences[::2]), {"python", "text", "bash"})
        found = blocks(text)
        # Every example runs, and every printed output belongs to one.
        self.assertEqual(len(found), fences.count("python"))
        self.assertEqual(sum(expected is not None for _, expected in found), fences.count("text"))
        count = 0
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for code, printed, expected in run(DOCS / name):
                self.assertEqual(expected is None, not printed, code)
                if expected is not None:
                    self.assertTrue(same(printed, expected), f"{code}\nprinted:\n{printed}\nexpected:\n{expected}")
                    count += 1
        self.assertGreater(count, 0)

    def test_comparison(self):
        self.assertTrue(same("a 0.12 3 1.0E-05", "a 0.13 3 1.0e-5"))
        for printed, expected in (("0.0", "0.2"), ("1.9e-5", "1.0e-5"), ("3.473", "3.53"), ("3", "4"), ("a", "b")):
            self.assertFalse(same(printed, expected), printed)

    def test_docstrings(self):
        attempted = 0
        for name in ("differences", "harmonic", "order", "order_design", "spectra", "structure"):
            result = doctest.testmod(importlib.import_module(f"irrephon.{name}"))
            self.assertEqual(result.failed, 0, name)
            attempted += result.attempted
        self.assertGreater(attempted, 0)


for page in ["../README.md", "tutorial.md", *sorted(f"theory/{p.name}" for p in (DOCS / "theory").glob("[1-9]*.md"))]:
    name = re.sub(r"\W+", "_", page.removesuffix(".md")).strip("_")
    setattr(ManualTests, f"test_{name}", lambda self, page=page: self.check(page))


if __name__ == "__main__":
    unittest.main()
