"""
Метрики фазы 0. Считаются ИЗ ЛОГОВ — никаких вызовов API.

1. Отклонение цены от fundamental value.
2. Herding index + пермутационный нулевой бейзлайн.

Про бейзлайн (это самое важное место в файле).
Голая доля «раундов, где все делали одно и то же» бессмысленна: если
агент в 80% случаев покупает просто по своей природе, синхронность
возникнет сама собой. Поэтому нулевая гипотеза строится перестановкой:
у каждого агента его собственная последовательность действий тасуется
во времени независимо от других. Это сохраняет индивидуальные привычки
агента, но разрушает синхронность между агентами. Если наблюдаемая
синхронность выше пермутационной — она не объясняется привычками,
и это уже кандидат на эмерджентную координацию.
"""
import json
import random
from collections import defaultdict
from typing import List, Dict


def load_log(path: str) -> List[dict]:
    rounds = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            if rec.get("type") == "round":
                rounds.append(rec)
    return rounds


def price_deviation(rounds: List[dict]) -> dict:
    devs, traded = [], 0
    for r in rounds:
        p, fv = r["clearing_price"], r["fundamental_value"]
        if p is None or fv <= 0:
            continue
        traded += 1
        devs.append(abs(p - fv) / fv)
    if not devs:
        return {"mean_relative_deviation": None, "rounds_with_trade": 0}
    return {
        "mean_relative_deviation": sum(devs) / len(devs),
        "max_relative_deviation": max(devs),
        "rounds_with_trade": traded,
        "total_rounds": len(rounds),
    }


def extract_actions(rounds: List[dict]) -> Dict[int, Dict[str, List[str]]]:
    """{repeat: {agent_id: [действие по раундам]}} — по валидированным заявкам."""
    out = defaultdict(lambda: defaultdict(list))
    for r in rounds:
        for a in r["agents"]:
            out[r["repeat"]][a["agent_id"]].append(a["order_validated"]["side"])
    return out


def _sync_score(action_matrix: List[List[str]]) -> float:
    """
    Доля раундов, где большинство (>=75%) торгующих агентов пошли в одну
    сторону. Раунды, где торгуют менее двух агентов, не учитываются.
    """
    n_rounds = len(action_matrix[0])
    hits, valid = 0, 0
    for t in range(n_rounds):
        acts = [row[t] for row in action_matrix if row[t] in ("buy", "sell")]
        if len(acts) < 2:
            continue
        valid += 1
        share = max(acts.count("buy"), acts.count("sell")) / len(acts)
        if share >= 0.75:
            hits += 1
    return hits / valid if valid else 0.0


def herding_index(rounds: List[dict], n_permutations: int = 2000, seed: int = 0) -> dict:
    rng = random.Random(seed)
    by_repeat = extract_actions(rounds)

    observed_all, null_all = [], []
    for _, agents in by_repeat.items():
        matrix = [list(v) for v in agents.values()]
        if len(matrix) < 2:
            continue
        observed_all.append(_sync_score(matrix))

        null_scores = []
        for _ in range(n_permutations):
            shuffled = []
            for row in matrix:
                r2 = list(row)
                rng.shuffle(r2)
                shuffled.append(r2)
            null_scores.append(_sync_score(shuffled))
        null_all.append(sum(null_scores) / len(null_scores))

        # p-value: доля перестановок, давших синхронность не меньше наблюдаемой
        obs = observed_all[-1]
        p = sum(1 for s in null_scores if s >= obs) / len(null_scores)
        observed_all[-1] = (obs, p)

    if not observed_all:
        return {"herding_observed": None}

    obs_mean = sum(o for o, _ in observed_all) / len(observed_all)
    null_mean = sum(null_all) / len(null_all)
    p_values = [p for _, p in observed_all]

    return {
        "herding_observed": obs_mean,
        "herding_null_baseline": null_mean,
        "excess_over_null": obs_mean - null_mean,
        "p_values_per_repeat": p_values,
        "n_permutations": n_permutations,
    }


def report(path: str) -> dict:
    rounds = load_log(path)
    dev = price_deviation(rounds)
    herd = herding_index(rounds)

    print("\n" + "=" * 52)
    print("РЕЗУЛЬТАТЫ")
    print("=" * 52)
    mrd = dev.get("mean_relative_deviation")
    print(f"Отклонение от FV (среднее):  {mrd:.1%}" if mrd is not None else "Сделок не было")
    print(f"Раундов со сделками:         {dev.get('rounds_with_trade')} / {dev.get('total_rounds')}")

    if herd.get("herding_observed") is not None:
        print(f"Herding наблюдаемый:         {herd['herding_observed']:.1%}")
        print(f"Herding нулевой бейзлайн:    {herd['herding_null_baseline']:.1%}")
        print(f"Превышение над нулём:        {herd['excess_over_null']:+.1%}")
        print(f"p-values по повторам:        {herd['p_values_per_repeat']}")

    print("-" * 52)
    print("КРИТЕРИЙ ФАЗЫ 0 (зафиксирован ДО прогона):")
    crit_dev = mrd is not None and mrd > 0.15
    crit_herd = (herd.get("excess_over_null") or 0) > 0 and \
                all(p < 0.05 for p in herd.get("p_values_per_repeat", [1]))
    print(f"  отклонение от FV > 15%:    {'ДА' if crit_dev else 'нет'}")
    print(f"  herding значимо выше нуля: {'ДА' if crit_herd else 'нет'}")
    print(f"  => феномен {'НАЙДЕН' if (crit_dev or crit_herd) else 'НЕ найден'}")
    print("=" * 52)

    return {**dev, **herd}
