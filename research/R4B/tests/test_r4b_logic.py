"""Stage-local logic tests. They do not encode video."""

from __future__ import annotations

import unittest

from r4b.common import bootstrap


class R4BLogicTest(unittest.TestCase):
    def test_synthetic(self) -> None:
        bootstrap()
        from r4b.checks import synthetic_tests

        failed = [item for item in synthetic_tests() if not item["passed"]]
        self.assertEqual(failed, [])


if __name__ == "__main__":
    unittest.main()
