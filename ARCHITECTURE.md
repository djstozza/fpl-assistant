# FPL Assistant — Architecture Spec

An agentic chatbot for Fantasy Premier League: RAG-grounded strategy Q&A, live squad/transfer advice via tool-calling, and a draft-recommendation engine for snake drafts.

## Goals

- Demonstrate: LLM API integration, RAG, tool-calling agents, and basic evaluation
- Portfolio project for transitioning from senior Rails/JS engineer to AI engineer
- Personally useful: help manage a real FPL team and prep for a draft league

## Status (as of 2026-08-12)

This was written as a pre-build spec; the sections below are kept as the original plan and updated inline as of the date above, but check this summary first since some of that original plan (especially the v2/"not currently addressed" notes further down) is now stale, not current status.

**Done:**
- All 5 build-order steps (API tools, orchestrator, RAG, draft engine, eval harness)
- Draft engine: valuation (incl. clean_sheets-derived GKP projection, debutant price fallback, backtested), VOR, snake-draft simulation (softmax pick weighting, goalkeeper-timing penalty), constraint filtering, `get_draft_recommendation`
- Live draft-state polling (`get_draft_state`, section 4's Draft API notes wired up) -- `drafted_players`/`current_roster` no longer need to be typed in by hand during a live draft
- Section 5b, Classic squad selection -- built in this pass, not deferred to v2 as originally planned (see note in that section)
- `evaluate_squad` and `must_include`, `search_players` -- three additions beyond the original suggested signatures, built in response to real usage (see section 5b)
- Eval harness with LLM-as-judge content-grounding check (`--judge` flag), dataset covering all tools
- Backtesting module (`fpl_assistant/draft/backtest.py`), caching, promoted-club flagging, set-piece/availability data, departed-player filtering -- all "v1 additional considerations" below
- RAG corpus: scoring rules, gameweek strategy, chip strategy, blanks/doubles -- all four files exist and are ingested (the "v2, not currently addressed" note on chip strategy further down is stale)
- Blank/double gameweek detection in `get_fixtures` (`blank_gameweeks`/`double_gameweeks` per club, precomputed) -- distinct from the RAG content above, which covers the strategy question; this is the data-tool side. Verified against the live fixture list (380 upcoming fixtures scanned independently, zero doubles/blanks currently scheduled -- expected this early in the season, since they only appear once cup rounds create postponements later on); correctness of the detection logic itself is covered by unit tests with synthetic double/blank scenarios.
- `price_value_note` flag on `get_player_valuations`/VOR output -- surfaces established players whose last season was injury/absence-disrupted rather than a real decline (price/points regression residual + minutes threshold), so the draft engine doesn't silently underrate them. Calibrated against real 2025/26 cases (Isak, Saka). **Now also adjusts `projected_points`** (`PRICE_VALUE_ADJUSTMENT_WEIGHT`, a straight 50/50 average of the raw truncated-season points and a price-implied estimate), not just informational -- found live that leaving it purely informational let Isak (FPL's own `draft_rank` 5) sit at a *negative* VOR, invisible to any ranking that reads projected_points/vor rather than the note text. A full replacement (100% price-implied) was tried and rejected as too aggressive (put Palmer at 205 points, ahead of nearly every MID's actual season) before settling on the 50/50 average.
- `draft_rank` blend in `get_draft_recommendation`'s target list -- targets are now ranked by a 50/50 percentile blend of our own VOR and FPL's own staff-curated `draft_rank`, not VOR alone. Verified live: our points-only VOR had Saka/Isak/Palmer at VOR ranks 23/106/62 (MID+FWD); the blend moves them to 9/53/25.
- Same blend extended into `simulate_draft`'s own pick selection (`fpl_assistant/draft/vor.py`'s `blended_percentile`/`blended_effective_vor`, shared with the target-list blend above), after a mock draft board caught it missing: every simulated pick (opponents included) was still choosing by raw VOR alone, so a mock 8-team run had Saka fall to round 4 despite `draft_rank` 3, even though the target-list blend already existed. `blended_effective_vor` quantile-remaps the blended percentile back onto a real VOR-points value from the same candidate set, so `simulate_draft`'s calibrated softmax temperature/goalkeeper-timing penalty (both tuned in raw VOR-points units) didn't need to be re-derived -- degrades to an exact, provable identity (unchanged raw vor) when draft_rank data isn't available for anyone in a given candidate set, so every pre-existing test pool without draft_rank was unaffected. Re-verified live: with the fix, the same seeded 8-team mock run now has Saka go round 2 (vs round 4 before), close to the pick 3 he actually went in the real draft this project was used for live; goalkeeper-timing spot-checked at 0/200 round-1-2 picks against real data, matching the original calibration target.
- `get_draft_state` now sources drafted_players/my_roster/draft_status from `draft/{id}/choices`, not `league/{id}/element-status` -- the latter was found live to never update during an actual draft (stayed "pre"/all-undrafted for a full 120-pick draft). Re-verified live against the completed draft and a still-untouched league.
- `evaluate_trade` -- evaluates a proposed Draft league trade (players_out/players_in against current_roster): VOR delta, draft_rank delta, price_value_note pass-through, and whether the resulting roster stays legal. Deliberately returns facts, not a "good trade or not" verdict (no live trade data yet to calibrate a threshold) -- the agent synthesizes a recommendation from the numbers. `resolve_roster`/`validate_roster_legality` were pulled out of `recommend.py` into `constraints.py` so both tools share one legality check.
- Fixed a real wrong assumption found while building the above: `max_per_club` defaulted to 3 everywhere (copied from Classic FPL's genuine 3-per-club rule), but the Draft game enforces no per-club cap at all -- confirmed live two ways, a real completed draft (league 29028) legally rostered 5 Arsenal players, and the Draft API's `bootstrap-static` settings has no club-limit field. `draft/constraints.py`'s `DEFAULT_MAX_PER_CLUB` is now `SQUAD_SIZE` (effectively unconstrained); `classic/optimize.py` now has its own, correctly-still-3, decoupled constant.
- UI beyond the CLI, v1 of it -- `fpl-assistant-web` (`fpl_assistant/web/app.py`), a local web chat UI wrapping the same `Orchestrator` the CLI uses. Deliberately scoped to `127.0.0.1` only, never a shared/hosted deployment: a bring-your-own-key browser flow and a Slack bot were both considered and rejected, since both either put a real API key through a browser/server you're trusting, or default to one shared key everyone's usage bills against -- the thing this scope decision exists to avoid. Verified live: served the page, ran a real end-to-end chat round trip (a real tool call + real Claude response) over HTTP, and confirmed via `lsof` it's listening on 127.0.0.1 only, not 0.0.0.0.
- FPL authentication (`fpl_assistant/api/auth.py`, `fpl-assistant-auth-check`) -- the token bootstrap/refresh/persistence layer live transfer/captain execution needs. FPL migrated login to OIDC (PingOne) sometime in 2026; the old email+password -> session-cookie flow this project originally assumed (see "Not done" below, historically) no longer works and there's no scriptable replacement -- the first token can only come from a real interactive browser login, with the refresh token then pulled from that browser's own localStorage (a one-time manual step, documented in `.env.example`). This module picks up from there: exchanges the refresh token for a short-lived access token, and persists the *new* refresh token FPL issues on every exchange (they're single-use/rotating) in a separate gitignored cache file, `chmod 600`, so the manual step is only needed once. `verify()` proactively confirms the whole chain still works via one real authenticated call, so a stale refresh token surfaces at startup rather than mid-session. A real refresh-token staleness event happened live during development (the cached one went bad between sessions, `invalid_grant: Refresh token does not exist`) -- confirmed the documented recovery path (redo the browser step, clear the cache file) actually works, not just in theory.
- Classic FPL lineup/captain writes (`FPLClient.get_editable_team`/`set_lineup_and_captain` in `fpl_assistant/api/client.py`) -- `GET`/`POST my-team/{team_id}/`, reverse-engineered from a real captured browser request (DevTools, not guessed) plus a real live GET to see the read-side shape. `picks` must be the complete 15-player list each save (`{element, position, is_captain, is_vice_captain}` only -- `get_editable_team`'s picks carry extra read-only fields that need stripping first), confirmed FPL takes the whole squad at once, not a per-player delta. A real successful save was observed returning both 200 (the captured browser request) and 202 (a script-driven call) -- both treated as success, a genuine unexplained discrepancy worth noting rather than picking one as "correct." Verified live end-to-end with a true no-op (current captain/vice-captain echoed back unchanged, confirmed via a re-read afterward showing identical state) -- the user explicitly approved the real write before it was sent, per this project's confirm-before-write rule for any action with real consequences.
- Draft league lineup/captain writes (`DraftClient.get_editable_team`/`set_lineup_and_captain` in `fpl_assistant/api/draft_client.py`) -- same pattern, but a genuinely different endpoint shape from Classic's, confirmed live via its own separate real captured browser request: `entry/{id}/my-team` (no trailing slash, unlike Classic's `my-team/{id}/`), and the write body is `{"picks": [...]}` only -- no `chip` key at all, since Draft doesn't have Classic-style chips. `is_captain`/`is_vice_captain` are moot in this project's actual leagues (`captains_disabled: true`), confirmed live every pick already has both false. Verified live end-to-end the same way as Classic -- explicit approval, true no-op write, re-read confirming unchanged state.
- Draft league waiver claims (`DraftClient.submit_waiver_claims`) -- `POST draft/entry/{id}/waivers` (note the extra `draft/` path segment vs the lineup URL), a bare JSON array body, not an object -- `[{element_in, element_out, priority}, ...]`. Two genuinely surprising things found only by testing live, not from the single captured request alone: (1) `priority` is scoped to *that call's own claims list* (1..N for N entries in this request), not a global position in the existing pending queue -- a real 400 (`"Priorities must be from 1 to 1"`) caught this; (2) repeated submissions **accumulate**, they don't replace each other -- confirmed by inspecting the real app UI (there's no GET on this endpoint, confirmed live it 405s) after multiple real submissions, seeing all of them still pending together. Returns 201 Created (not 200/202 like lineup) with a list of created claim objects (`id`, `added`, `kind: "w"`, `result: "p"` for pending, etc.) -- genuinely richer than an echo of the input. Verified live, several times, against a real account -- including one deliberate user-directed submission made *after* being warned it would likely create duplicate pending entries alongside earlier ones, a real accepted tradeoff rather than an accident.
- Draft league trade proposals (`DraftClient.propose_trade`/`withdraw_trade`) -- genuinely different body shape from every other write method: a JSON *object* (`{"receiver": entry_id, "trades": [{element_in, element_out}, ...]}`), no `priority` field (a trade's legs all happen together, not a fallback list). `POST draft/entry/{id}/trades/` (trailing slash, unlike my-team/waivers) returns 201 with a *list of every trade between that entry pair*, not just the new one (confirmed live: proposing after a prior withdrawal showed both, old at `state: "w"`, new at `state: "o"`) -- a caller can't assume the response is length-1. Withdrawal is `DELETE draft/entry/{id}/trade/{trade_id}/withdraw` -- singular "trade", no trailing slash, a different naming convention from the proposal endpoint's plural -- returns 200 (not 204, despite being a DELETE with no body) with the updated trade object, legs under `tradeitem_set` not `trades`. Verified live end-to-end: proposed a real trade based on `evaluate_trade`'s output, withdrew it, then re-proposed the identical trade through this project's own code (not just a manual browser action) to confirm it independently.
- **Real bug found and fixed while building the trade proposal above**: Draft and Classic API element ids were assumed identical for the same player (`draft/state.py`'s docstring claimed this, "verified" against one spot-checked player) -- confirmed live this is false for a real, current batch of ~27 recently-transferred players (checked programmatically: 21 of 587 ids diverged at the time), where the two APIs assigned the same id range to different real people (e.g. id 580 was Ronald Araujo, a DEF, in Draft's data, but a different real person, a MID named Charles, in Classic's). This wasn't cosmetic -- it silently broke roster-legality validation for any real team that happened to own one of the affected (very plausibly recently-drafted or waivered) players, blocking `evaluate_trade` entirely for that roster. Fixed for `get_player_valuations` (used by `evaluate_trade`, `get_draft_recommendation`, `simulate_draft`) and, in a follow-up pass, for `get_draft_state`'s `my_roster` too -- the identical bug, found independently in a second module. The reusable part (cross-referencing a Classic-only field to a Draft-sourced id, safely) is now centralized in `api/identity.py`'s `cross_reference_classic_field_by_code`, joined by `code` -- a stable Opta-linked player identifier both APIs carry, distinct from `id` (each API's own sequential index into its *current* elements list, which is exactly what silently reassigns and caused this bug) -- rather than raw id or name matching (an earlier version used `(first_name, second_name)`, also verified live to work, but `code` has no theoretical collision risk). `get_draft_state` needed an even simpler fix than `get_player_valuations` -- it never actually needed Classic-only data (no price lookup), so it now sources identity directly from `DraftClient`'s own bootstrap-static with no cross-reference at all, and its `client: FPLClient` parameter was removed entirely (not just left unused) since nothing in the module needs it anymore. `draft_client=None` callers (e.g. `classic/optimize.py`) are untouched throughout -- this only activates where the divergence risk actually exists. Verified live both times: `evaluate_trade` and `get_draft_state` both now correctly resolve id 580 to Araujo (DEF), not Charles (MID).

- Classic FPL transfer writes (`FPLClient.make_transfers`) -- `POST transfers/`, a plain path with no per-entry segment at all (unlike my-team/{id}/): `entry_id` and `event` (gameweek) go in the request body instead, alongside `chip` and a `transfers` list of `{element_in, element_out, purchase_price, selling_price}`. Confirmed live (captured via browser DevTools against a real account) that both prices must be supplied by the caller, not computed server-side -- Classic's selling price can genuinely differ from purchase price under real profit-taking rules, so a caller needs the real current selling_price from `get_editable_team`'s picks, not just now_cost. Verified only via the real capture, not re-run through this project's own code -- unlike the other write endpoints this session, a Classic transfer is immediate (not async/pending like a waiver or trade) and consumes a real free transfer or costs points, so there's no safe no-op to test with; committing as verified-via-capture rather than manufacturing a real transfer just to prove the client method.

**Not done** (still genuinely open, not stale claims):
- Draft league trade acceptance-side actions (accepting/rejecting an *incoming* trade, as opposed to proposing/withdrawing one you sent) -- still unverified and would need its own captured browser request
- Any agent-facing tool/orchestrator wiring for the write actions above -- what's built so far is at the API client level only, callable from a script but not yet exposed as something the chat agent can invoke (deliberately: the confirm-before-write behavior this project committed to needs designing at the tool/orchestrator layer, not assumed to fall out of the client method existing)
- Multi-provider support
- A shared/hosted UI for other people to use -- explicitly out of scope for now (see the web UI note above); would need its own auth/billing design, not an extension of the local-only version

## System overview

```
Chat interface
      |
Agent orchestrator (Claude + tool calling)
      |                    |
Vector store (RAG)    FPL API tools
strategy & rules      live squad, fixtures, stats
      |                    |
      +--------------------+
               |
      Response to user
      (grounded, cited answer)
```

## Components

### 1. Chat interface
Simplest layer. Start with a CLI or notebook; add a basic web frontend later once the backend logic works. Don't over-invest here early.

### 2. Agent orchestrator
The core. Claude decides per-message whether to retrieve strategy context, call a live-data tool, both, or answer directly. Use function calling with a small tool schema (aim for 3-6 tools, not a heavy framework) — easier to debug and better for learning the underlying mechanics.

### 3. Vector store (RAG)
- Suggested: pgvector (you already know Postgres)
- Corpus: official FPL rules, gameweek strategy write-ups, historical captaincy/differential articles
- Handles judgment-based questions ("should I take a hit for this transfer?")

### 4. FPL API tools
Thin wrappers around the FPL API. Handles fact-based questions.

Suggested tool signatures:
```
get_my_team(team_id) -> current squad, bank, free transfers
get_fixtures(team_id, num_gameweeks) -> fixture difficulty for owned players' clubs
get_player_stats(player_id) -> form, xG/xA, minutes, price changes
get_price_changes() -> recent/predicted price movements
```

**Actually built** (superset of the above): `get_my_team`, `get_fixtures` (now also flags low-confidence fixtures for promoted clubs), `get_player_stats` (now also returns `availability_note` and `set_piece_duties`), `get_price_changes`, plus `search_players(query, limit)` -- name-to-ID lookup, added once every other tool taking a `player_id` turned out to have no way to resolve one from a name the user actually typed.

**Auth notes (Classic FPL API, `fantasy.premierleague.com/api/`):**
- No login required for most of what this project needs, given a known team ID (found in your FPL URL: `fantasy.premierleague.com/entry/<TEAM_ID>/event/30`):
  - `entry/{team_id}/` — general team info
  - `entry/{team_id}/event/{gw}/picks/` — squad picks for a given gameweek
  - `entry/{team_id}/history/`, `entry/{team_id}/transfers/`
  - `bootstrap-static/` — all player/team IDs, prices, deadlines
  - `fixtures/`, `element-summary/{player_id}/`
- Login required for:
  - `my-team/{manager_id}/` — bank balance and free transfers in a slightly different format than the public picks endpoint
  - Anything involving in-progress (not-yet-finalized) transfers for the current gameweek
  - Any write action — setting captain, making transfers via the API (must match the authenticated manager ID)
- **v1 scope**: build read-only features (squad viewing, fixture analysis, transfer *suggestions*) using only the public team-ID endpoints — no auth needed. Treat "assistant executes transfers/captain changes on your behalf" as a stretch goal requiring login.
- **Draft API (confirmed 2026-08-10)**: FPL Draft (the mode the draft-recommendation engine targets) runs on a separate backend at `draft.premierleague.com/api/`, not the classic-game API above. Confirmed by direct testing against a live league — no authentication required for any of these:
  - `bootstrap-static` — draft-specific player data (includes `draft_rank`)
  - `game` — overall draft game state (`current_event`, `processing_status`, `waivers_processed`)
  - `league/{league_id}/details` — league metadata (`draft_dt`, `draft_status`: pre/in-progress/done, `order_method`) and `league_entries` (manager names mapped to entry IDs)
  - `league/{league_id}/element-status` — per-player status for the whole player pool: `status` (`"a"` = available) and `owner` (entry ID if drafted, `null` if not). This is the ground-truth source for `drafted_players` in the recommendation engine.
  - `draft/{league_id}/choices` — pick-by-pick feed (`choices` array; empty pre-draft), for live ordering of who picked what during an active draft, as opposed to the `element-status` snapshot.
  - **Design implication**: draft team tracking can be pure polling against `element-status`/`choices` on an interval during a live draft — no manual tracking fallback or auth flow needed.
  - **Built**: `get_draft_state(league_id, my_entry_id)` wraps `league/{id}/details` + `league/{id}/element-status`, returning `drafted_players`/`my_roster` ready to feed into `get_draft_recommendation` below -- and reuses the classic API's already-cached `bootstrap-static` for player name/team/position enrichment rather than a second fetch, since Draft- and classic-API element/team IDs were confirmed identical for the same player. Doesn't resolve `seed_position`: not derivable from league details pre-draft, and `choices`' populated shape was never verified live (every league checked during development was still `draft_status: "pre"`) -- stayed a required human-supplied input rather than an unverified parse.

### 5. Draft recommendation engine
New tool category, not a new subsystem — plugs into the orchestrator like the FPL API tools.

**Core algorithm:**
1. **Player valuation** — start simple: last season's points, or a blend of xG/xA + minutes + fixture-adjusted multiplier. Don't over-engineer v1.
   - **Edge case: players with no PL history** (debutants, new signings from other leagues/competitions) have no prior-season points or PL xG/xA to feed the valuation function.
     - **v1**: don't fake a confident projection. Pull the player's official FPL price from `bootstrap-static/` as a rough external signal (FPL's own staff already price new signings based on transfer fee, reputation, and expected role — a genuine judgment call, not stats-derived), and flag the player as "unknown/high-variance" in the tool's output rather than ranking them as if their number were as reliable as an established player's. Let the human make the final call on draft-day gambles.
     - **v2**: pull the player's stats from their previous league (goals/assists/xG per 90 in the Championship, Bundesliga, Eredivisie, etc.) and apply a league-strength adjustment factor to project expected PL output — a well-known technique among FPL analysts (e.g. discounting Championship output more heavily than Bundesliga output). Requires a secondary data source beyond the FPL API itself.
2. **Value-over-replacement (VOR)** — a player's draft value = projected points minus the next-best available player at that position. This is what makes draft strategy nontrivial (e.g. a mediocre keeper becomes valuable once all good keepers are gone).
3. **Snake draft simulation** — given a seed position and league size, simulate forward assuming opponents draft roughly by ADP or VOR ranking (plus some randomness to model human unpredictability). Predicts what's likely still available at your next pick.
4. **Constraint filtering** — at each simulated pick, filter candidates by roster legality before ranking by value:
   - Positional: exactly 2 GK, 5 DEF, 5 MID, 3 FWD (15 total)
   - Starting XI validity: 1 GK + at least 3 DEF + at least 1 FWD among 10 outfield players
   - Club cap: max N players per club — **make this a configurable parameter** (e.g. `max_per_club: 3`), don't hardcode; confirm your league's actual rule since this is a Classic FPL rule and may not be enforced the same way in Draft
   - Availability: player not yet drafted by anyone in the league

**Two modes:**
- **Pre-draft**: run valuation + simulation once, produce a round-by-round target list (2-3 alternates per round) for your seed position. Build this first — it's the harder algorithmic core.
- **Pick-by-pick (live)**: re-run the same engine incrementally after each pick (yours or an opponent's), removing drafted players and recomputing. Mostly a thin state-tracking wrapper around the pre-draft logic, plus handling when opponents deviate from the simulated assumptions.

Suggested tool signature:
```
get_draft_recommendation(seed_position, league_size, current_roster, drafted_players, max_per_club=3) -> ranked target list
```

### 5b. Classic squad selection

**Built** (originally planned as v2/deferred, see below -- ended up built in the same pass as the rest of v1 once the draft engine was solid). A second, distinct optimization mode alongside the draft engine — not a mode switch on the same algorithm, since the underlying problem is different.

**Why it's different from draft:** Draft has no budget or prices — scarcity comes from other managers picking before you (solved via VOR + snake simulation). Classic FPL has a fixed budget and per-player prices — scarcity comes from money, not turn order. This is a **constrained optimization / knapsack-style problem**: maximize total projected points subject to:
- Total cost ≤ £100m (configurable)
- Exactly 2 GK, 5 DEF, 5 MID, 3 FWD (15 total)
- Max N players per club (configurable, default 3)
- (Optionally) starting XI formation validity

**Approach:** integer/linear programming (e.g. Python's `PuLP` or `scipy.optimize.linprog` with integer constraints) rather than the simulate-forward-and-rank approach draft mode uses.

**Shared vs. new:** the player valuation step (points projection, debutant handling — see above) is fully reusable between draft and classic modes. Only the allocation logic differs.

Suggested tool signature:
```
get_classic_squad_recommendation(budget=100.0, max_per_club=3) -> optimal 15-man squad within budget
```

**Actually built** (superset of the above): `get_classic_squad_recommendation(budget, max_per_club, must_include)` -- the objective maximizes the *starting XI's* projected points, not all 15 players' (an earlier version that maximized total-squad points bought two full-price goalkeepers, since it had no notion that bench points don't count in real Classic FPL -- this is what the "(Optionally) starting XI formation validity" note two paragraphs up turned out not to be optional for). `must_include` (player IDs) locks specific players into the squad without forcing them into the starting XI. Also returns `club_counts` and `default_max_per_club` precomputed -- both added after the eval harness's LLM-as-judge check caught the model miscounting/misstating them when left to work it out from the raw squad list.

Two more tools round this out: `evaluate_squad(player_ids)` scores a *given* 15-man squad (e.g. the user's real team) rather than building one from scratch -- solved by direct enumeration over legal starting-XI splits, not another MILP, since the squad is already fixed. `search_players(query, limit)` resolves a name to the player_id these tools need (see section 4).

**Why build it (originally planned as v2, not v1):** draft mode was the immediate personal use case and the v1 priority. Classic mode was expected to come afterward because it demonstrates a genuinely different algorithmic skill (constrained optimization vs. simulation) on top of the same data/valuation layer — good breadth for a portfolio without duplicating work. In practice it got pulled into the same build pass once the draft engine, RAG layer, and eval harness were solid, rather than deferred to a separate v2 phase.

### 6. Evaluation
Log (question, tools called, retrieved context, final answer) for every interaction. Build a small test set of representative questions with expected/acceptable answers. Use this to check whether prompt or retrieval changes actually improve things — this is the most underrated skill for an AI engineering portfolio.

**Built**: `fpl_assistant/eval/` -- interaction logging, a representative question dataset scored on tool-usage correctness (`expected_tools`/`forbidden_tools`), and an opt-in `--judge` flag adding an LLM-as-judge content-grounding check (a second real API call, a stricter model than the one under test, forced-tool-call verdict schema rather than free-text parsing). Concrete payoff, not theoretical: running it against the newer tools found three real grounding bugs (invented unsupported color, a reversed boolean, an inline-counting error) that unit tests couldn't have caught since the code was returning correct data -- the model was misdescribing it. Fixed by both a system-prompt grounding instruction and by moving two facts (`club_counts`, `default_max_per_club`) into the tool output instead of leaving the model to compute them.

## Suggested build order

1. FPL API tools (standalone, no AI needed yet — just data plumbing)
2. Agent orchestrator with basic tool-calling wired to the API tools
3. RAG layer (vector store + strategy corpus)
4. Draft recommendation engine — pre-draft mode first, then pick-by-pick
5. Evaluation harness

## Tech stack notes
- Backend: Python (most LLM/RAG tooling lives here) or keep it in Ruby/JS if you'd rather lean on existing strengths for the plumbing — the tool-calling pattern is language-agnostic
- Vector DB: pgvector
- LLM: Claude API (Anthropic SDK) — build v1 tightly coupled to this, don't abstract prematurely
- Data source: FPL public API (no auth required)
- **Design note**: keep the "call the model" step isolated in a single function/module rather than scattering provider-specific calls throughout the codebase. This is just good structure (not a multi-provider abstraction project) — it means swapping or comparing providers later isn't painful, without spending v1 time on an abstraction layer you don't need yet.

## Additional considerations

### v1
- **Explainability** — every recommendation (transfer, captain, draft pick) should come with a short "why" grounded in the actual data used, not just a bare answer. Ties into the eval story: you can check whether the reasoning is actually consistent with the data pulled, not just whether the final answer looks plausible. **Built** — a system-prompt instruction, checked by the eval harness's `--judge` flag rather than just asserted (see section 6).
- **Backtesting the valuation model** — separate from the agent-level eval harness (see Evaluation above). Validate the points-projection formula against last season's actual results before trusting it for this season's draft/transfers. Concrete "did my model actually work" story for interviews. **Built** — `fpl_assistant/draft/backtest.py`; also used to test several candidate signals (clean_sheets, xGI, FPL's newer defensive-contribution stats) before deciding whether to adopt any of them, not just to validate the one already in use.
- **Caching / rate limits** — the FPL API isn't officially documented or rate-limit-published. Cache `bootstrap-static/` and fixture data locally rather than hitting the API on every tool call — better latency, and avoids hammering an undocumented public API. **Built** — `fpl_assistant/cache.py` (`FileCache`), used by the classic API client. The Draft API client deliberately does *not* cache: `element-status` changes every pick during a live draft, sometimes seconds apart, so a stale cached snapshot would be actively wrong, not just suboptimal.
- **Promoted clubs** — teams newly up from the Championship have limited/no PL history as a *team* (distinct from the individual-player debutant problem above), which affects fixture-difficulty ratings and projections for all their players, not just one. Apply the same "flag as high-variance" treatment used for debutant players. **Built** — `get_fixtures` flags `low_confidence` fixtures for promoted clubs, inferred from what fraction of a club's current squad has real prior-season points (bootstrap-static has no explicit promotion/relegation field).
- **Set-piece and role data** — penalty takers, corner/free-kick takers, and starting-XI certainty (a rotation risk isn't worth the same as a guaranteed starter). Matters a lot for projection accuracy; not captured by raw stats alone. **Built** — `availability_note` (injury/suspension/doubt, from `status`/`news`) and `set_piece_duties` (penalties/free-kicks/corners, from the `*_order` fields) on valuations and `get_player_stats`. Deliberately exposed as explainability fields, not baked into `projected_points` as a numeric discount — no backtested basis for how much a preseason knock should discount a full-season projection by. Finding this data also surfaced a real bug: players who'd definitively left their club (`status: "u"`) were still being valued as legitimate picks; now excluded from the pool entirely.

### v2
- **Chip strategy** — when to use wildcard, bench boost, triple captain, free hit (Classic). A natural RAG-answerable strategy question. **Built** — `corpus/chip-strategy.md`, ingested and confirmed retrievable live. (This note originally said "not currently addressed" — it was wrong by the time of the "Status" section's date above; check the corpus directory directly rather than trusting this list before recommending it as future work again.)
- **Gameweek blanks/doubles** — postponed fixtures (cup collisions) mean some gameweeks have teams playing 0 or 2 games. Significantly affects transfer and captaincy advice. **Built**: `corpus/blanks-doubles.md` for the strategy question, and `get_fixtures`'s `blank_gameweeks`/`double_gameweeks` fields for the data-tool side (see Status section above) -- these were two genuinely separate gaps and both are now closed.

## Future extensions (not v1)
- **Multi-provider support** — deprioritized for v1. Building a clean provider-agnostic layer (so a ChatGPT user could use this too) is a legitimate but separate skill from RAG/agents/eval, which is the core portfolio focus here. Revisit as a v2 experiment specifically for the evaluation story — e.g. comparing how different models handle the draft-recommendation reasoning or RAG-grounded answers — rather than as a day-one requirement. Still not built.
- **UI beyond CLI** — see UI section below; sequence as CLI → Slack bot / minimal web chat → dashboard, only once the backend is solid (it now is). Still not built.
- **Live transfer/captain execution** — requires FPL login/auth (see Auth notes above); stays read-only/recommendation-only. Still not built.

## UI
- **v1**: CLI or REPL loop — keeps focus on the orchestrator/RAG/agent logic rather than frontend work. **Built** — `fpl_assistant/cli.py` (`fpl-assistant` command).
- **v2**: simple web chat interface, plain HTML/JS with a FastAPI `/chat` endpoint. **Built** — `fpl_assistant/web/app.py` (`fpl-assistant-web` command). Scoped local-only (binds `127.0.0.1`, never a shared/hosted deployment) after weighing the alternative shapes below against not wanting to pay for other people's API usage:
  - A bring-your-own-key browser flow was considered and rejected: the key still has to touch a browser and a server at some point, which is a real, avoidable risk for a tool this size, not just a billing question.
  - A Slack bot was considered and rejected for the same underlying reason: Slack has no natural per-user-key mechanism, so a shared installation defaults to one API key everyone's usage bills against. `Socket Mode` would solve the "no public hosting" half of this, but not the billing half.
  - Since it's local-only, the browser never sees the API key at all -- the server reads it from `.env` exactly like the CLI does, same trust model, just a nicer interface.
- **v3 (optional, not built)**: a small dashboard — chat panel plus persistent squad/fixtures/draft-board views. Only worth it once there's a reason to want persistent views beyond chat; the mock-draft-board Artifacts built ad hoc this session already cover a lot of that need.
- **A shared/hosted UI for other people** (league-mates, etc.) is explicitly a distinct, larger decision from any of the above -- not something the local-only version should quietly grow into. Would need its own auth/billing story (self-hosted-per-person, or a real BYOK/spend-cap design) if it's ever wanted.
