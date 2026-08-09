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

import anthropic

from fpl_assistant.agent.tools import TOOL_SCHEMAS, execute_tool
from fpl_assistant.api.client import FPLClient

DEFAULT_MODEL = "claude-sonnet-5"
MAX_TOOL_ITERATIONS = 8

SYSTEM_PROMPT = """You are FPL Assistant, a Fantasy Premier League strategy and squad-management \
assistant. You have tools that pull live data from the official FPL API: current \
squads, fixture difficulty, player stats, and price changes.

Ground every factual claim in a tool call -- don't guess at prices, form, or \
fixtures from memory. If a question needs a team ID or player ID you don't \
have, ask the user for it rather than guessing.

When you give advice (a transfer, a captain pick, a differential), give a \
short "why" grounded in the specific data you pulled, not just a bare \
recommendation."""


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


def _run_tool_loop(
    client: anthropic.Anthropic,
    fpl_client: FPLClient,
    messages: list,
    model: str,
) -> str:
    """Run the tool-calling loop for one user turn; returns Claude's final text."""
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
            result = execute_tool(block.name, block.input, fpl_client)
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
        self.model = model
        self.messages: list = []

    def send(self, user_message: str) -> str:
        self.messages.append({"role": "user", "content": user_message})
        reply = _run_tool_loop(self.client, self.fpl_client, self.messages, self.model)
        return reply
