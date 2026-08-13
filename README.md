# FPL Assistant

An agentic chatbot for Fantasy Premier League: RAG-grounded strategy Q&A, live squad/transfer advice via tool-calling, a snake-draft recommendation engine, and a Classic FPL squad optimizer — all backed by the real, live FPL API.

See [ARCHITECTURE.md](./ARCHITECTURE.md) for the full design spec and current build status.

## What it does

Ask it things like:

- *"What's my current squad, and who are the biggest price risers this week?"*
- *"Should I take a 4-point hit to bring in a player with a great run of fixtures?"*
- *"I'm picking 5th in a 10-team snake draft — who should I target in the first three rounds?"*
- *"Build me the best Classic FPL squad for £100m, but I want Haaland in it no matter what."*
- *"Has my Draft league started yet, and who are the managers?"*
- *"I already have this squad — what's my best starting lineup?"*

The assistant decides per-message whether to pull live FPL data, search a grounded strategy corpus, run the draft/squad optimizers, or some combination — and grounds every factual claim in what its tools actually returned, not what sounds plausible.

## Capabilities

- **Live FPL data**: current squad, fixture difficulty (with promoted-club and blank/double-gameweek flagging), player stats (form, xG/xA, availability, set-piece duties), price movements — all from the public, no-auth Classic FPL API
- **RAG-grounded strategy Q&A**: scoring rules, gameweek strategy, chip timing, blank/double gameweek strategy — retrieved from a pgvector-backed corpus, not the model's memory
- **Snake draft engine**: value-over-replacement player valuation (backtested against real historical seasons), softmax-weighted draft simulation modeling real opponent behavior, live draft-state polling against the FPL Draft API so picks don't have to be tracked by hand
- **Classic squad optimizer**: budget-constrained integer programming (maximizes the *starting XI's* points, not just any 15 names) with support for locking in a must-have player, or evaluating a squad you already have instead of building one from scratch
- **Player search**: resolve a name to an ID, accent- and case-insensitive
- **Evaluation harness**: tool-usage scoring plus an opt-in LLM-as-judge content-grounding check — used throughout development to catch real hallucination bugs, not just plausible-looking ones

## Setup

Requires Python 3.11+ and PostgreSQL (for the RAG layer).

```bash
git clone git@github.com:djstozza/fpl-assistant.git
cd fpl-assistant
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,rag-local]"   # or rag-voyage instead of rag-local, see below
```

Copy `.env.example` to `.env` and fill in:

```bash
ANTHROPIC_API_KEY=       # console.anthropic.com
DATABASE_URL=postgresql://localhost/fpl_assistant_development
EMBEDDING_PROVIDER=local # or "voyage"
VOYAGE_API_KEY=          # only if EMBEDDING_PROVIDER=voyage
```

`rag-local` runs embeddings on-device via `sentence-transformers` (no extra API key). `rag-voyage` uses Voyage AI's API instead (needs `VOYAGE_API_KEY`, free tier is generous). Pick one, not both.

Create the database and ingest the strategy corpus:

```bash
createdb fpl_assistant_development
fpl-assistant-ingest
```

## Usage

```bash
fpl-assistant              # start the chat REPL
```

Or a local web chat UI instead of the terminal (`pip install -e ".[web]"` first):

```bash
fpl-assistant-web           # http://127.0.0.1:8000 -- local only, not reachable from other machines
```

Other commands:

```bash
fpl-assistant-eval          # run the eval harness (tool-usage scoring)
fpl-assistant-eval --judge  # + LLM-as-judge content-grounding check
fpl-assistant-backtest      # backtest the draft valuation model against historical data
```

## Development

```bash
pip install -e ".[dev]"
DATABASE_URL=postgresql://localhost/fpl_assistant_development pytest
```

## Project structure

```
fpl_assistant/
  agent/        orchestrator (manual tool-calling loop) + tool schemas/dispatch
  api/          FPL classic + Draft API clients, agent-facing tool functions
  classic/      Classic FPL squad optimizer (integer programming)
  draft/        valuation, VOR, snake-draft simulation, live draft state, backtesting
  rag/          pgvector store, embeddings, ingestion, retrieval
  eval/         interaction logging, eval dataset, tool-usage + LLM-judge scoring
  web/          local-only web chat UI (FastAPI, binds to 127.0.0.1 only)
corpus/         strategy content ingested into the vector store
tests/          pytest suite (mocked FPL/Draft API responses, no live calls)
```

## Notes

- All read-only tools use public, unauthenticated FPL/Draft API access — no login required. Live transfer/captain execution needs FPL login (see `fpl_assistant/api/auth.py`) and is in progress, not yet complete — the token layer is built and verified, the actual write endpoints (lineup/captain/transfers) aren't yet.
- The `.env` file (API keys, database URL) is gitignored and was never committed. Same for `.fpl_token_cache.json` (FPL auth's rotating refresh token, see `.env.example`).
