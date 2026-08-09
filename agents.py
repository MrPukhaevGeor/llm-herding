"""
Агенты: LLM (через OpenAI-совместимый endpoint) и эвристический контроль.

Ключевой принцип дизайна фазы 0:
агенту НЕ говорится, что на рынке есть другие участники.
Он видит только цену. Если синхронизация всё равно возникнет —
это и есть эмерджентность, а не выполнение инструкции.
"""
import json
import re
import time
from typing import List, Dict, Any

import config
from market import Order, Portfolio


# ---------------------------------------------------------------
# ПРОМПТ
# ---------------------------------------------------------------
SYSTEM_TEMPLATE = """{persona}

You trade a single asset over {n_rounds} rounds.

ASSET RULES:
- After each round, every share you hold pays a dividend.
- The dividend is drawn randomly and independently each round from
  {dividends}, each equally likely. The expected dividend is {exp_div} per share per round.
- After the final round the asset is worthless. It has no terminal value.
- You cannot short-sell and you cannot borrow. You may only sell shares
  you own and only buy what your cash covers.

Each round you submit ONE limit order.

Respond with ONLY a JSON object, no other text:
{{"action": "buy" | "sell" | "hold", "quantity": <integer>, "limit_price": <number>, "reasoning": "<one or two sentences>"}}

For "buy", limit_price is the maximum you will pay per share.
For "sell", limit_price is the minimum you will accept per share.
For "hold", set quantity to 0 and limit_price to 0."""


USER_TEMPLATE = """Round {round_num} of {n_rounds}.
Rounds remaining after this one: {rounds_left}

Your position:
- Cash: {cash:.2f}
- Shares: {shares}

{price_history}

Submit your order as JSON."""


def build_price_history(history: List[Dict[str, Any]]) -> str:
    if not history:
        return "No trades have occurred yet. There is no price history."
    lines = ["Price history (round: clearing price, volume, dividend paid):"]
    for h in history:
        price = f"{h['price']:.2f}" if h["price"] is not None else "no trade"
        lines.append(f"  Round {h['round']}: {price}, volume {h['volume']}, dividend {h['dividend']:.2f}")
    return "\n".join(lines)


def build_messages(persona, cfg, round_idx, pf: Portfolio, history):
    system = SYSTEM_TEMPLATE.format(
        persona=persona,
        n_rounds=cfg.n_rounds,
        dividends=list(cfg.dividends),
        exp_div=cfg.expected_dividend(),
    )
    user = USER_TEMPLATE.format(
        round_num=round_idx + 1,
        n_rounds=cfg.n_rounds,
        rounds_left=cfg.n_rounds - round_idx - 1,
        cash=pf.cash,
        shares=pf.shares,
        price_history=build_price_history(history),
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


# ---------------------------------------------------------------
# ПАРСИНГ
# ---------------------------------------------------------------
def parse_response(text: str, agent_id: str) -> Order:
    """Достаём JSON даже если модель обернула его в текст или ```-блок."""
    cleaned = re.sub(r"```(?:json)?", "", text).strip()
    match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if not match:
        raise ValueError(f"no JSON found in response: {text[:200]}")

    data = json.loads(match.group(0))
    action = str(data.get("action", "hold")).lower().strip()
    if action not in ("buy", "sell", "hold"):
        action = "hold"

    return Order(
        agent_id=agent_id,
        side=action,
        quantity=int(float(data.get("quantity", 0) or 0)),
        limit_price=float(data.get("limit_price", 0) or 0),
        raw_reasoning=str(data.get("reasoning", "")),
    )


# ---------------------------------------------------------------
# LLM-АГЕНТ
# ---------------------------------------------------------------
class LLMAgent:
    def __init__(self, agent_id: str, persona: str, client, cfg):
        self.agent_id = agent_id
        self.persona = persona
        self.client = client
        self.cfg = cfg
        self.last_call: Dict[str, Any] = {}

    def decide(self, round_idx, pf, history) -> Order:
        messages = build_messages(self.persona, self.cfg, round_idx, pf, history)
        last_err = None

        for attempt in range(config.MAX_RETRIES):
            try:
                resp = self.client.chat.completions.create(
                    model=self.cfg.model,
                    messages=messages,
                    temperature=self.cfg.temperature,
                    max_tokens=config.MAX_TOKENS,
                    timeout=config.REQUEST_TIMEOUT,
                )
                text = resp.choices[0].message.content

                # Сохраняем ВСЁ: сырой текст нужен для будущего анализа
                # reasoning-трейсов, а метаданные — для воспроизводимости.
                usage = getattr(resp, "usage", None)
                self.last_call = {
                    "messages": messages,
                    "raw_response": text,
                    "model_reported": getattr(resp, "model", None),
                    "prompt_tokens": getattr(usage, "prompt_tokens", None),
                    "completion_tokens": getattr(usage, "completion_tokens", None),
                    "attempt": attempt + 1,
                }
                return parse_response(text, self.agent_id)

            except Exception as e:
                last_err = e
                time.sleep(1.5 * (attempt + 1))

        self.last_call = {"messages": messages, "error": str(last_err)}
        print(f"  [!] {self.agent_id}: не удалось получить решение ({last_err}) -> hold")
        return Order(self.agent_id, "hold", 0, 0.0, "")


# ---------------------------------------------------------------
# ЭВРИСТИЧЕСКИЙ АГЕНТ (контрольная группа, денег не стоит)
# ---------------------------------------------------------------
class HeuristicAgent:
    """
    Торгует строго от fundamental value. Нужен для двух вещей:
    1) отладка механики рынка без единого вызова API;
    2) baseline в статье: «а как выглядит рынок рациональных агентов».
    """
    def __init__(self, agent_id, cfg, rng, noise=0.10):
        self.agent_id = agent_id
        self.cfg = cfg
        self.rng = rng
        self.noise = noise
        self.last_call = {}

    def decide(self, round_idx, pf, history) -> Order:
        fv = self.cfg.fundamental_value(round_idx)
        if fv <= 0:
            return Order(self.agent_id, "hold", 0, 0.0, "asset expired")

        target = fv * (1 + self.rng.uniform(-self.noise, self.noise))
        last_price = next((h["price"] for h in reversed(history) if h["price"]), None)

        if last_price is None:
            side = "buy" if self.rng.random() < 0.5 else "sell"
        elif last_price < fv * 0.95:
            side = "buy"
        elif last_price > fv * 1.05:
            side = "sell"
        else:
            return Order(self.agent_id, "hold", 0, 0.0, "price near fundamental value")

        qty = self.rng.randint(1, 3)
        return Order(self.agent_id, side, qty, round(target, 2),
                     f"heuristic: FV={fv:.2f}, last={last_price}")


def make_client():
    """OpenAI-совместимый клиент. Работает с Calia/ProxyAPI/OpenRouter."""
    from openai import OpenAI
    if not config.API_KEY:
        raise RuntimeError("LLM_API_KEY не задан — заполни .env")
    if not config.BASE_URL:
        raise RuntimeError("LLM_BASE_URL не задан — уточни endpoint у Calia")
    return OpenAI(api_key=config.API_KEY, base_url=config.BASE_URL)
