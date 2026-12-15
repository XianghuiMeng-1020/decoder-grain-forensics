import unittest

from r5.common import bootstrap


class R5Logic(unittest.TestCase):
    def test_synthetic(self):
        bootstrap()
        from r5.checks import synthetic_tests
        tests = synthetic_tests()
        failed = [item["id"] for item in tests if not item["passed"]]
        self.assertEqual(failed, [])


if __name__ == "__main__":
    unittest.main()
