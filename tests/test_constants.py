import unittest
from app import constants as c


class TestConstants(unittest.TestCase):
    def test_risk_limits(self):
        self.assertLessEqual(c.TARGET_RISK_MAX_PCT, c.MAX_RISK_PCT)
        self.assertLess(c.TARGET_RISK_MIN_PCT, c.TARGET_RISK_MAX_PCT)

    def test_rules(self):
        self.assertEqual(c.NEWS_BLOCK_HOURS, 4)
        self.assertEqual(c.MIN_TRADE_SECONDS, 300)
        self.assertEqual(c.LEVERAGE, 100)
        self.assertEqual(c.ACCOUNT_START_USD, 5000.0)


if __name__ == "__main__":
    unittest.main()
