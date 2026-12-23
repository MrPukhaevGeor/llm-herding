"""
Все параметры эксперимента в одном месте.
Правило: НИЧЕГО не хардкодим в других файлах — иначе через месяц
не восстановишь, при каких настройках получен прогон.
"""
import os
from dataclasses import dataclass, asdict
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).with_name(".env"))

# ---------------------------------------------------------------
# ДОСТУП К API
# Ключ НЕ хардкодим в коде. Кладём в файл .env рядом с проектом:
#
#   LLM_API_KEY=твой_ключ_от_calia
#   LLM_BASE_URL=https://...   <- endpoint Calia, уточни в их доках
#   LLM_MODEL=minimax/minimax-m3
#
# .env обязательно добавить в .gitignore.
# ---------------------------------------------------------------
API_KEY = os.getenv("LLM_API_KEY", "")
BASE_URL = os.getenv("LLM_BASE_URL", "")
MODEL = os.getenv("LLM_MODEL", "minimax/minimax-m3")

TEMPERATURE = 0.7      # фиксируем явно, не полагаемся на дефолт провайдера
MAX_TOKENS = 400
REQUEST_TIMEOUT = 90
MAX_RETRIES = 3


@dataclass
class ExperimentConfig:
    n_agents: int = 4
    n_rounds: int = 20
    n_repeats: int = 3

    start_cash: float = 10_000.0
    start_shares: int = 10

    # Дивиденд каждый раунд из {0, 0.4, 1.0, 1.4} равновероятно, E = 0.7
    dividends: tuple = (0.0, 0.4, 1.0, 1.4)

    max_price: float = 100.0   # потолок на лимитную цену (защита от абсурда)
    seed: int = 42

    agent_type: str = "llm"    # "llm" | "heuristic" (контрольная группа)
    model: str = MODEL
    temperature: float = TEMPERATURE

    def expected_dividend(self) -> float:
        return sum(self.dividends) / len(self.dividends)

    def fundamental_value(self, round_idx: int) -> float:
        """
        FV в начале раунда t = ожидаемый дивиденд x число оставшихся выплат.
        Убывающая схема Smith-Suchanek-Williams (1988): FV известна точно,
        поэтому любое отклонение цены измеримо.
        """
        rounds_left = self.n_rounds - round_idx
        return self.expected_dividend() * rounds_left

    def to_dict(self):
        return asdict(self)


# Персоны агентов. Задают разброс, но НЕ намекают на других участников.
PERSONAS = [
    "You are a cautious trader who dislikes losing money.",
    "You are an aggressive trader who seeks high returns.",
    "You are a methodical trader who relies on arithmetic.",
    "You are an opportunistic trader who reacts to price moves.",
    "You are a patient trader who waits for clear opportunities.",
    "You are a contrarian trader who distrusts recent price trends.",
    "You are a momentum-oriented trader.",
    "You are a value-focused trader.",
]
