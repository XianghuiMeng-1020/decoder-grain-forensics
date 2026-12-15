import unittest

from r4ar.common import bootstrap


class R4ARLogicTest(unittest.TestCase):
    def test_synthetic(self):
        bootstrap()
        from r4ar.checks import synthetic_tests

        failed = [item for item in synthetic_tests() if not item["passed"]]
        self.assertEqual(failed, [])


if __name__ == "__main__":
    unittest.main()
