"""
Цикл симуляции + логирование.

ПРАВИЛО ЛОГИРОВАНИЯ: пишем всё, что нельзя восстановить без повторного
вызова API. Пересчёт любой метрики должен быть возможен из логов,
не потратив ни рубля.
"""
import json
import os
import random
from datetime import datetime
from typing import List

import config
from market import Order, Portfolio, validate_order, clear_auction, settle, pay_dividend
from agents import LLMAgent, HeuristicAgent, make_client
from config import PERSONAS


def run_single(cfg, repeat_idx: int, log_path: str, client=None):
    rng = random.Random(cfg.seed + repeat_idx * 1000)

    agent_ids = [f"A{i+1}" for i in range(cfg.n_agents)]
    portfolios = {aid: Portfolio(cfg.start_cash, cfg.start_shares) for aid in agent_ids}

    if cfg.agent_type == "llm":
        if client is None:
            client = make_client()
        agents = [LLMAgent(aid, PERSONAS[i % len(PERSONAS)], client, cfg)
                  for i, aid in enumerate(agent_ids)]
    else:
        agents = [HeuristicAgent(aid, cfg, rng) for aid in agent_ids]

    history = []
    log_file = open(log_path, "a", encoding="utf-8")

    # Шапка прогона — чтобы через месяц знать, при каких настройках он сделан
    log_file.write(json.dumps({
        "type": "run_header",
        "timestamp": datetime.now().isoformat(),
        "repeat": repeat_idx,
        "config": cfg.to_dict(),
    }, ensure_ascii=False) + "\n")

    for r in range(cfg.n_rounds):
        fv = cfg.fundamental_value(r)
        raw_orders: List[Order] = []
        agent_records = []

        for agent in agents:
            pf = portfolios[agent.agent_id]
            cash_before, shares_before = pf.cash, pf.shares

            order = agent.decide(r, pf, history)
            valid = validate_order(order, pf, cfg.max_price)
            raw_orders.append(valid)

            agent_records.append({
                "agent_id": agent.agent_id,
                "cash_before": cash_before,
                "shares_before": shares_before,
                "order_raw": {"side": order.side, "quantity": order.quantity,
                              "limit_price": order.limit_price},
                "order_validated": {"side": valid.side, "quantity": valid.quantity,
                                    "limit_price": valid.limit_price},
                "reasoning": order.raw_reasoning,
                "call_meta": getattr(agent, "last_call", {}),
            })

        result = clear_auction(raw_orders, rng)
        settle(portfolios, result)

        dividend = rng.choice(cfg.dividends)
        pay_dividend(portfolios, dividend)

        history.append({
            "round": r + 1,
            "price": result.price,
            "volume": result.volume,
            "dividend": dividend,
        })

        log_file.write(json.dumps({
            "type": "round",
            "repeat": repeat_idx,
            "round": r + 1,
            "fundamental_value": fv,
            "clearing_price": result.price,
            "volume": result.volume,
            "clearing_reason": result.reason,
            "fills": result.fills,
            "dividend": dividend,
            "agents": agent_records,
            "portfolios_after": {aid: {"cash": p.cash, "shares": p.shares}
                                 for aid, p in portfolios.items()},
        }, ensure_ascii=False) + "\n")
        log_file.flush()   # на случай обрыва — данные уже на диске

        price_str = f"{result.price:.2f}" if result.price else "  --  "
        print(f"  r{r+1:>2}  FV={fv:6.2f}  price={price_str}  vol={result.volume:>2}  div={dividend}")

    log_file.close()
    return history


def run_experiment(cfg, tag="pilot"):
    os.makedirs("logs", exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = os.path.join("logs", f"{tag}_{cfg.agent_type}_{stamp}.jsonl")

    client = make_client() if cfg.agent_type == "llm" else None

    all_histories = []
    for rep in range(cfg.n_repeats):
        print(f"\n--- повтор {rep + 1}/{cfg.n_repeats} ---")
        all_histories.append(run_single(cfg, rep, log_path, client))

    print(f"\nЛог: {log_path}")
    return log_path, all_histories
