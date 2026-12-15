"""Run the synthetic CFEA correctness tests."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

from r4a.common import bootstrap

bootstrap()

from r4a.checks import synthetic_tests


class R4ALogicTests(unittest.TestCase):
    def test_synthetic_suite(self) -> None:
        results = synthetic_tests()
        failed = [item for item in results if not item["passed"]]
        self.assertFalse(failed, failed)


if __name__ == "__main__":
    unittest.main()
