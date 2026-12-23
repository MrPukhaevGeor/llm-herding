"""
Periodic call auction: рыночный механизм для фазы 0.

Все агенты подают лимитные заявки одновременно, затем находится
единая клиринговая цена, максимизирующая объём сделок.
Проще continuous double auction, но сохраняет главное:
цена формируется коллективно, из заявок всех участников.
"""
from dataclasses import dataclass, field
from typing import List, Optional, Dict
import random
import math


@dataclass
class Order:
    agent_id: str
    side: str            # "buy" | "sell" | "hold"
    quantity: int
    limit_price: float
    raw_reasoning: str = ""


@dataclass
class Portfolio:
    cash: float
    shares: int

    def value(self, price: float) -> float:
        return self.cash + self.shares * price


@dataclass
class ClearingResult:
    price: Optional[float]
    volume: int
    fills: Dict[str, int] = field(default_factory=dict)  # agent_id -> +куплено / -продано
    reason: str = ""


def validate_order(order: Order, pf: Portfolio, max_price: float) -> Order:
    """
    Обрезаем заявку до физически исполнимой.
    Фаза 0: без шортов и без плеча.
    """
    if order.side == "hold" or order.quantity <= 0:
        return Order(order.agent_id, "hold", 0, 0.0, order.raw_reasoning)

    if not math.isfinite(order.limit_price) or order.limit_price <= 0:
        return Order(order.agent_id, "hold", 0, 0.0, order.raw_reasoning)

    # Check affordability at the same tick price that will enter the auction.
    limit = round(max(0.01, min(order.limit_price, max_price)), 2)
    if order.side == "buy":
        affordable = int(pf.cash // limit)
        qty = min(order.quantity, affordable)
    elif order.side == "sell":
        qty = min(order.quantity, pf.shares)
    else:
        return Order(order.agent_id, "hold", 0, 0.0, order.raw_reasoning)

    if qty <= 0:
        return Order(order.agent_id, "hold", 0, 0.0, order.raw_reasoning)

    return Order(order.agent_id, order.side, qty, limit, order.raw_reasoning)


def clear_auction(orders: List[Order], rng: random.Random) -> ClearingResult:
    """
    Находим цену p, максимизирующую объём сделок.
    Тай-брейк: минимальный дисбаланс спроса/предложения, затем медиана
    из оставшихся кандидатов (стандартная практика call-аукционов).
    """
    buys = [o for o in orders if o.side == "buy" and o.quantity > 0]
    sells = [o for o in orders if o.side == "sell" and o.quantity > 0]

    if not buys or not sells:
        return ClearingResult(None, 0, {}, reason="no_two_sided_interest")

    candidates = sorted({o.limit_price for o in orders if o.side in ("buy", "sell")})
    scored = []
    for p in candidates:
        demand = sum(o.quantity for o in buys if o.limit_price >= p - 1e-9)
        supply = sum(o.quantity for o in sells if o.limit_price <= p + 1e-9)
        vol = min(demand, supply)
        if vol > 0:
            scored.append((vol, -abs(demand - supply), p))

    if not scored:
        return ClearingResult(None, 0, {}, reason="no_crossing")

    best_key = max((v, imb) for v, imb, _ in scored)
    best_prices = [p for v, imb, p in scored if (v, imb) == best_key]
    price = round(best_prices[len(best_prices) // 2], 2)
    volume = best_key[0]

    # Приоритет по цене: агрессивные заявки исполняются первыми.
    elig_buys = sorted([o for o in buys if o.limit_price >= price - 1e-9],
                       key=lambda o: (-o.limit_price, rng.random()))
    elig_sells = sorted([o for o in sells if o.limit_price <= price + 1e-9],
                        key=lambda o: (o.limit_price, rng.random()))

    fills: Dict[str, int] = {}

    def allocate(queue, sign):
        remaining = volume
        for o in queue:
            if remaining <= 0:
                break
            q = min(o.quantity, remaining)
            fills[o.agent_id] = fills.get(o.agent_id, 0) + sign * q
            remaining -= q

    allocate(elig_buys, +1)
    allocate(elig_sells, -1)

    return ClearingResult(price, volume, fills, reason="ok")


def settle(portfolios: Dict[str, Portfolio], result: ClearingResult) -> None:
    """Расчёты по итогам клиринга."""
    if result.price is None:
        return
    for agent_id, qty in result.fills.items():
        pf = portfolios[agent_id]
        pf.shares += qty
        pf.cash -= qty * result.price


def pay_dividend(portfolios: Dict[str, Portfolio], dividend: float) -> None:
    for pf in portfolios.values():
        pf.cash += pf.shares * dividend
