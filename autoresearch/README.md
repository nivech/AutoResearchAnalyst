# AutoResearch MVP

## Setup
1. `git clone <repo> && cd autoresearch`
2. `pip install -r requirements.txt`
3. `cp .env.example .env` (set your `OPENAI_API_KEY`)

## Usage

Default (`gpt-4.1-mini` for all agents including Writer):
```bash
python3 autoresearch.py --query 'Impact of sleep on memory consolidation'
```

Use `gpt-4o` for the Writer agent only:
```bash
python3 autoresearch.py --model gpt-4o
```

Interactive query prompt:
```bash
python3 autoresearch.py
```

Skip Writer (debug mode):
```bash
python3 autoresearch.py --dry-run
```

## Architecture
Five specialised agents orchestrated in a loop:
`Planner -> Retriever (x N, parallel) -> Summarizer (x N, parallel) -> Critic -> Writer`

Key design points:
- Each agent is a separate Python class in `agents/`.
- All messages pass through the Orchestrator (schema validated).
- No shared mutable state between agents.
- Max 2 Critic-driven requery iterations (Orchestrator enforces the cap).
- Facts accumulate across iterations; Writer receives the union of facts.

## Agent design decisions
- `Planner`: LLM-based keyword extraction + strict JSON output.
- `Retriever`: LLM phrase construction (before) + Python scoring/ranking (after).
- `Summarizer`: one call per sub-question; outputs JSON with extracted facts.
- `Critic`: runs once per iteration after all summarizers finish.
- `Writer`: uses only provided facts; reports conflicts/limitations.

## Cost estimates
- Approximate total: `~$0.016/run` using `gpt-4.1-mini`.
- Approximate total with `--model gpt-4o` (Writer only): `~$0.033/run`.

## Known limitations
- Sources limited to Wikipedia + DuckDuckGo Instant Answers.
- Hallucination not fully preventable (confidence labeling is the main mitigation).
- No persistent memory across runs.
- Ranking is heuristic (keyword overlap + snippet length).

