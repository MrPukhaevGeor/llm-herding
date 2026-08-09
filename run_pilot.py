"""
Точка входа.

  python run_pilot.py --heuristic     # без API, бесплатно, проверка механики
  python run_pilot.py --smoke         # 2 агента x 5 раундов x 1 повтор (~10 вызовов)
  python run_pilot.py                 # полный пилот фазы 0 (~240 вызовов)
  python run_pilot.py --report logs/xxx.jsonl   # пересчёт метрик из лога

ПОРЯДОК РАБОТЫ (не нарушать, иначе сожжёшь бюджет на отладке):
  1) --heuristic  — убедиться, что рынок клирится и логи пишутся
  2) --smoke      — убедиться, что API отвечает и JSON парсится
  3) без флагов   — только теперь полный прогон
"""
import argparse
import sys

from config import ExperimentConfig
from simulation import run_experiment
from metrics import report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--heuristic", action="store_true", help="контрольные агенты, без API")
    ap.add_argument("--smoke", action="store_true", help="мини-прогон для проверки API")
    ap.add_argument("--report", type=str, help="пересчитать метрики из существующего лога")
    ap.add_argument("--agents", type=int, default=None)
    ap.add_argument("--rounds", type=int, default=None)
    ap.add_argument("--repeats", type=int, default=None)
    args = ap.parse_args()

    if args.report:
        report(args.report)
        return

    cfg = ExperimentConfig()

    if args.heuristic:
        cfg.agent_type = "heuristic"
        tag = "control"
    elif args.smoke:
        cfg.n_agents, cfg.n_rounds, cfg.n_repeats = 2, 5, 1
        tag = "smoke"
    else:
        tag = "pilot"

    if args.agents:  cfg.n_agents = args.agents
    if args.rounds:  cfg.n_rounds = args.rounds
    if args.repeats: cfg.n_repeats = args.repeats

    n_calls = 0 if cfg.agent_type == "heuristic" else cfg.n_agents * cfg.n_rounds * cfg.n_repeats
    print(f"Тип агентов: {cfg.agent_type} | модель: {cfg.model if cfg.agent_type=='llm' else '-'}")
    print(f"{cfg.n_agents} агентов x {cfg.n_rounds} раундов x {cfg.n_repeats} повторов")
    print(f"Ожидаемое число вызовов API: {n_calls}")
    print(f"FV в раунде 1: {cfg.fundamental_value(0):.2f}  ->  в последнем: {cfg.fundamental_value(cfg.n_rounds-1):.2f}")

    if n_calls > 50:
        if input("\nПродолжить? [y/N] ").strip().lower() != "y":
            sys.exit(0)

    log_path, _ = run_experiment(cfg, tag=tag)
    report(log_path)


if __name__ == "__main__":
    main()
