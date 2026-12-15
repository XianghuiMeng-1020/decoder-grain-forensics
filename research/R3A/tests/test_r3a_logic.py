import unittest

from r3a.common import bootstrap

bootstrap()

from r3a.checks import run_logic


class LogicTests(unittest.TestCase):
    def test_logic_checks_execute_and_pass(self):
        results = run_logic()
        failed = [row for row in results if not row["passed"]]
        self.assertFalse(failed, failed)


if __name__ == "__main__":
    unittest.main()
