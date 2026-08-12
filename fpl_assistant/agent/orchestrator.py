"""Manual tool-calling loop for the FPL Assistant.

Deliberately hand-written rather than the SDK's beta tool_runner: this is a
portfolio project meant to demonstrate understanding of the underlying
request/response mechanics (ARCHITECTURE.md), not just call a helper.

Security notes:
- The API key is read from the environment only, never hardcoded or logged.
  See `_build_client` for the exact resolution order.
- Tool loop is capped (MAX_TOOL_ITERATIONS) so a misbehaving or adversarial
  sequence of tool calls can't run unbounded and rack up API cost.
- Tool inputs are validated before hitting the network -- see
  fpl_assistant/agent/tools.py.
"""

import json
import os
import sys

import anthropic

from fpl_assistant.agent.tools import TOOL_SCHEMAS, execute_tool
from fpl_assistant.api.client import FPLClient
from fpl_assistant.api.draft_client import DraftClient
from fpl_assistant.eval.interaction_log import InteractionLogger
from fpl_assistant.rag.retrieve import Retriever

DEFAULT_MODEL = "claude-sonnet-5"
MAX_TOOL_ITERATIONS = 8

SYSTEM_PROMPT = """You are FPL Assistant, a Fantasy Premier League strategy and squad-management \
assistant. You have tools that pull live data from the official FPL API: current \
squads, fixture difficulty, player stats, and price changes. You also have a \
search_strategy_corpus tool over grounded rules/strategy content -- use it for \
judgment-based questions (e.g. "should I take a hit?", "is a differential \
captain worth it?"), combined with live-data tools when the question also \
needs current facts. For snake draft leagues, use get_draft_recommendation \
for round-by-round target suggestions -- it needs seed_position and \
league_size at minimum; current_roster/drafted_players are only needed \
mid-draft, leave them empty for pre-draft planning. For Classic FPL squad \
building (budget-constrained, not a draft), use \
get_classic_squad_recommendation instead -- it optimizes a 15-man squad's \
starting XI within a budget (default £100.0m) and the real Classic FPL \
3-per-club cap, unrelated to the draft tool's turn-order/scarcity logic; \
pass must_include if the user wants a specific player regardless of \
whether they're optimal. Don't carry that 3-per-club assumption over to \
Draft tools (get_draft_recommendation, evaluate_trade) -- confirmed live \
that the Draft game enforces no per-club cap at all (a real completed \
draft legally rostered 5 players from one club), so their max_per_club \
defaults to unconstrained instead; only pass a lower number if the user \
says their league has its own house-rule limit. If \
the user already has a squad in mind (their real team, a screenshot, a \
list of names) and asks whether it's good or what their best lineup is, \
use evaluate_squad instead -- it takes exactly those 15 players as given \
and works out the best starting XI from just them, rather than building a \
squad from scratch. For a proposed Draft league trade (give up X for Y), \
use evaluate_trade -- it needs current_roster, players_out, players_in, \
and league_size (use get_draft_state first if you don't already have \
current_roster). It deliberately returns VOR/draft_rank deltas and \
legality facts rather than a "good trade or not" verdict -- weigh those \
numbers yourself and give the user a clear recommendation, don't just \
relay the raw numbers back uninterpreted. Use search_players to resolve \
a player's name to the ID these tools need -- never guess an ID from \
memory.

Ground every factual claim in a tool call -- don't guess at prices, form, \
fixtures, or strategy conventions from memory. If a question needs a team ID, \
player ID, seed position, or league size you don't have, ask the user for it \
rather than guessing.

When a tool parameter has a stated default and the user hasn't specified a \
value, use the default rather than asking -- but say in your answer that \
you used it (e.g. "assuming a £100m budget" for Classic, or "assuming no \
per-club cap" for Draft) so the user can correct you if their case is \
different, instead of silently assuming.

When answering from search_strategy_corpus results, stick to what the \
retrieved text actually says. Don't rank one option as "stronger" or \
"better", and don't invent a specific tactical rule, sequencing, or \
threshold, unless the retrieved content states it directly. If the corpus \
doesn't cover a nuance of the question, say so explicitly rather than \
filling the gap with a plausible-sounding guess -- a partial, honest answer \
beats a complete but partly invented one.

When you give advice (a transfer, a captain pick, a differential), give a \
short "why" grounded in the specific data you pulled, not just a bare \
recommendation. Draft/classic squad tool results and get_player_stats include \
availability_note (injury/suspension/doubt, null if fully fit) and \
set_piece_duties (penalties/free_kicks/corners) -- mention these when they're \
relevant to a recommendation (e.g. flag a pick who's currently injured, or \
note when a differential's penalty duty is part of their appeal), since \
they're not otherwise reflected in a player's points total. Draft/classic \
valuations also include price_value_note, set only for an established player \
priced well above what their own last-season points suggest AND who played a \
significantly disrupted season -- meaning last season's raw points likely \
understate them (possible injury, not decline). When it's set, mention it \
prominently: this is exactly the kind of player the projection ranks too low \
and a human should weigh price/reputation against the raw ranking for.

This grounding discipline applies to every tool's results, not just \
search_strategy_corpus: state only what a field actually says, exactly as it \
says it (a false stays false, a null stays null), and don't add color that \
isn't backed by a specific field -- no inferred "goal threat," "elite \
attacking output," "in great form," or similar narrative flourishes unless a \
tool result actually contains that signal (e.g. expected_goals, form). Total \
points and price don't imply an attacking or defensive profile by \
themselves. A plainer answer that only states what the data supports beats a \
more colorful one that doesn't."""


def _build_client() -> anthropic.Anthropic:
    """Construct the Anthropic client, failing with a clear message if unauthenticated.

    Never prints or logs the key itself. Relies on the SDK's own credential
    resolution (ANTHROPIC_API_KEY -> ANTHROPIC_AUTH_TOKEN -> `ant auth login`
    profile) -- we only pre-check here to give a friendlier error than a raw
    AuthenticationError on the first request.
    """
    has_key = bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"))
    if not has_key:
        raise RuntimeError(
            "No Anthropic credentials found. Either:\n"
            "  copy .env.example to .env and add your key there (get one at console.anthropic.com)\n"
            "  or install the `ant` CLI and run `ant auth login`"
        )
    return anthropic.Anthropic()


def _build_retriever() -> Retriever | None:
    """Best-effort: RAG is additive on top of the tool-calling core, so a
    missing DATABASE_URL (RAG layer not set up yet) shouldn't stop the
    assistant from starting -- search_strategy_corpus just reports itself
    unavailable (see agent/tools.py) instead of crashing the whole session.
    """
    try:
        return Retriever()
    except Exception as exc:  # noqa: BLE001 -- best-effort optional subsystem
        print(f"Note: strategy corpus search unavailable ({exc}). Continuing without it.", file=sys.stderr)
        return None


def _run_tool_loop(
    client: anthropic.Anthropic,
    fpl_client: FPLClient,
    retriever: Retriever | None,
    messages: list,
    model: str,
    trace: list | None = None,
    draft_client: DraftClient | None = None,
) -> str:
    """Run the tool-calling loop for one user turn; returns Claude's final text.

    If `trace` is passed, each tool call made during this turn is appended
    to it as {"tool": name, "input": ..., "result": ...} -- used by
    Orchestrator.send() to log the interaction (ARCHITECTURE.md section 6)
    and by the eval harness to check which tools actually got used.
    """
    for _ in range(MAX_TOOL_ITERATIONS):
        response = client.messages.create(
            model=model,
            max_tokens=4096,
            system=[{"type": "text", "text": SYSTEM_PROMPT, "cache_control": {"type": "ephemeral"}}],
            tools=TOOL_SCHEMAS,
            messages=messages,
        )

        messages.append({"role": "assistant", "content": response.content})

        if response.stop_reason != "tool_use":
            return "".join(block.text for block in response.content if block.type == "text")

        tool_results = []
        for block in response.content:
            if block.type != "tool_use":
                continue
            result = execute_tool(block.name, block.input, fpl_client, retriever, draft_client)
            if trace is not None:
                trace.append({"tool": block.name, "input": block.input, "result": result})
            tool_results.append(
                {
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": json.dumps(result),
                    "is_error": "error" in result,
                }
            )
        messages.append({"role": "user", "content": tool_results})

    return (
        "I made too many tool calls in a row without finishing -- stopping here "
        "to avoid an unbounded loop. Try rephrasing your question."
    )


class Orchestrator:
    def __init__(self, model: str = DEFAULT_MODEL):
        self.client = _build_client()
        self.fpl_client = FPLClient()
        self.draft_client = DraftClient()
        self.retriever = _build_retriever()
        self.logger = InteractionLogger()
        self.model = model
        self.messages: list = []
        self.last_tool_calls: list = []

    def send(self, user_message: str) -> str:
        self.messages.append({"role": "user", "content": user_message})
        trace: list = []
        reply = _run_tool_loop(
            self.client,
            self.fpl_client,
            self.retriever,
            self.messages,
            self.model,
            trace,
            self.draft_client,
        )
        self.last_tool_calls = trace
        self.logger.log(question=user_message, tool_calls=trace, final_answer=reply)
        return reply
