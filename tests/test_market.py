import math
import random
import unittest

from market import Order, Portfolio, clear_auction, settle, validate_order


class MarketTests(unittest.TestCase):
    def test_buy_affordability_uses_rounded_limit(self):
        order = validate_order(Order("a", "buy", 100, 0.001), Portfolio(0.025, 0), 100.0)
        self.assertEqual(order.limit_price, 0.01)
        self.assertEqual(order.quantity, 2)
        self.assertLessEqual(order.quantity * order.limit_price, 0.025)

    def test_non_finite_orders_are_rejected(self):
        for price in (math.inf, math.nan, -1.0):
            order = validate_order(Order("a", "buy", 1, price), Portfolio(100, 0), 100)
            self.assertEqual(order.side, "hold")

    def test_no_short_selling(self):
        order = validate_order(Order("a", "sell", 10, 4), Portfolio(0, 3), 100)
        self.assertEqual(order.quantity, 3)

    def test_settlement_conserves_cash_and_shares(self):
        portfolios = {"a": Portfolio(100, 0), "b": Portfolio(0, 5)}
        orders = [Order("a", "buy", 3, 10), Order("b", "sell", 3, 8)]
        result = clear_auction(orders, random.Random(42))
        self.assertEqual(result.volume, 3)
        settle(portfolios, result)
        self.assertAlmostEqual(sum(p.cash for p in portfolios.values()), 100)
        self.assertEqual(sum(p.shares for p in portfolios.values()), 5)


if __name__ == "__main__":
    unittest.main()
