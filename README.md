# Herding in a simulated market with language-model agents

A pilot study of whether language-model agents display correlated trading decisions when they receive market feedback but no explicit information about other participants.

## Experimental design

A periodic call auction matches buy and sell orders for one synthetic asset. The asset pays a randomly drawn dividend each round and has no terminal value. Its fundamental value is therefore known in expectation. Agents receive their own portfolio and the market's public price, volume and dividend history. They cannot borrow or short-sell.

The comparison group uses a simple fundamental-value heuristic. The simulator logs submitted and validated orders, executions, prices, dividends, model responses and configuration. The analysis measures relative price deviations and directional agreement (at least 75% of active traders agreeing in a round). Independent within-agent permutations preserve each agent's action frequencies but remove time alignment.

The permutation test is exploratory: common market shocks and time-varying agent policies can also produce synchronization. The pilot alone cannot establish emergent coordination or a causal role of LLMs.

## Running the pilot

Python environment:

```bash
python -m pip install -r requirements.txt
python run_pilot.py --heuristic
```

The heuristic run requires neither credentials nor paid calls. For live model calls, copy `.env.example` to `.env` and set `LLM_API_KEY`, `LLM_BASE_URL` and `LLM_MODEL`. Start with:

```bash
python run_pilot.py --smoke
```

The default full pilot uses 4 agents, 20 rounds and 3 repeats (240 decisions before retries); it asks for confirmation before issuing calls. Logs are written to `logs/`.

To analyse an existing log without accessing the model:

```bash
python run_pilot.py --report logs/your_run.jsonl
```

## Source layout

- `market.py` — order validation, auction clearing, portfolio settlement.
- `agents.py` — model-backed decisions and heuristic baseline.
- `simulation.py` — experiment loop and JSONL logging.
- `metrics.py` — price deviation and permutation-based herding metrics.
- `config.py` — experimental parameters and seed.

This is a research prototype. No completed pilot results are claimed here, and the simulator does not submit real trades.
