"""Tool schemas and dispatch for the agent orchestrator.

Schemas use `strict: true` so the API guarantees `tool_use.input` validates
against the schema exactly (see Anthropic docs: Strict Tool Use). That covers
type/shape, but not value sanity -- team_id and player_id get interpolated
directly into FPL API URL paths (see fpl_assistant/api/client.py), so we
additionally bound-check them here before making any network call. A
malformed or adversarial ID should fail fast with a clear tool error, not
turn into a weird outbound request.
"""

from fpl_assistant.api.client import FPLAPIError, FPLClient
from fpl_assistant.api import tools as fpl_tools
from fpl_assistant.rag.retrieve import Retriever

# FPL entity IDs are small positive integers in practice (low hundreds of
# thousands at most). This bound is generous headroom, not a real limit --
# its job is to reject obviously-bogus values (negative, zero, absurdly
# large) before they reach the network layer.
MAX_REASONABLE_ID = 100_000_000


class ToolValidationError(ValueError):
    pass


def _validate_int(value, field_name: str, minimum: int, maximum: int) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise ToolValidationError(f"{field_name} must be an integer, got {value!r}")
    if not (minimum <= value <= maximum):
        raise ToolValidationError(
            f"{field_name} must be between {minimum} and {maximum}, got {value}"
        )
    return value


def _validate_id(value, field_name: str) -> int:
    return _validate_int(value, field_name, 1, MAX_REASONABLE_ID)


TOOL_SCHEMAS = [
    {
        "name": "get_my_team",
        "description": (
            "Get the current squad, bank balance, and this-gameweek transfer "
            "activity for an FPL team. Requires the team's public team ID "
            "(found in the team's FPL URL: fantasy.premierleague.com/entry/<TEAM_ID>/...). "
            "Does not include free-transfers-remaining (requires login)."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "team_id": {"type": "integer", "description": "The FPL team ID"},
            },
            "required": ["team_id"],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "name": "get_fixtures",
        "description": (
            "Get upcoming fixture difficulty for the clubs of players in a team's "
            "squad, over the next N gameweeks. Useful for transfer and captaincy "
            "planning based on opponent strength."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "team_id": {"type": "integer", "description": "The FPL team ID"},
                "num_gameweeks": {
                    "type": "integer",
                    "description": "How many upcoming gameweeks to look at, e.g. 5",
                },
            },
            "required": ["team_id", "num_gameweeks"],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "name": "get_player_stats",
        "description": (
            "Get form, season totals, expected goals/assists, price, and recent "
            "gameweek-by-gameweek history for a single player, by FPL player ID."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "player_id": {"type": "integer", "description": "The FPL player ID"},
            },
            "required": ["player_id"],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "name": "search_strategy_corpus",
        "description": (
            "Search grounded FPL strategy content (scoring rules, gameweek "
            "strategy, captaincy/differential guidance) for judgment-based "
            "questions -- e.g. 'should I take a hit for this transfer?' or "
            "'is a differential captain worth it here?'. Returns relevant "
            "excerpts to ground your reasoning, not a direct answer -- use "
            "live-data tools alongside this for questions that also need "
            "current squad/fixture/price facts."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "The strategy question or topic to search for",
                },
            },
            "required": ["query"],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "name": "get_price_changes",
        "description": (
            "Get the biggest recent price risers and fallers across all FPL "
            "players, derived from bootstrap-static price-change data."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "limit": {
                    "type": "integer",
                    "description": "Max risers and max fallers to return, e.g. 10",
                },
            },
            "required": ["limit"],
            "additionalProperties": False,
        },
        "strict": True,
    },
]


def execute_tool(
    name: str, tool_input: dict, client: FPLClient, retriever: Retriever | None = None
) -> dict:
    """Run one tool call and return a JSON-serializable result.

    Never raises: validation, FPL API, and corpus-search failures are caught
    and returned as structured errors so the orchestrator can report them
    back to the model as a tool_result with is_error=True, rather than
    crashing the loop.

    `retriever` is optional and may be None -- the RAG layer needs
    DATABASE_URL configured (see ARCHITECTURE.md), which not every run of
    the assistant will have set up; search_strategy_corpus degrades to a
    tool error in that case rather than the whole orchestrator refusing to
    start.
    """
    try:
        if name == "get_my_team":
            team_id = _validate_id(tool_input["team_id"], "team_id")
            return fpl_tools.get_my_team(team_id, client=client)

        if name == "get_fixtures":
            team_id = _validate_id(tool_input["team_id"], "team_id")
            # Presence check, not `tool_input.get(...) or 5` -- an explicit 0
            # is falsy and would silently become the default instead of
            # being rejected by the range check below.
            num_gameweeks = tool_input["num_gameweeks"] if "num_gameweeks" in tool_input else 5
            num_gameweeks = _validate_int(num_gameweeks, "num_gameweeks", 1, 38)
            return fpl_tools.get_fixtures(team_id, num_gameweeks=num_gameweeks, client=client)

        if name == "get_player_stats":
            player_id = _validate_id(tool_input["player_id"], "player_id")
            return fpl_tools.get_player_stats(player_id, client=client)

        if name == "search_strategy_corpus":
            query = tool_input["query"]
            if not isinstance(query, str) or not query.strip():
                raise ToolValidationError("query must be a non-empty string")
            if retriever is None:
                return {
                    "error": "Strategy corpus search is not configured "
                    "(DATABASE_URL/RAG layer not set up -- see ARCHITECTURE.md)."
                }
            try:
                results = retriever.search(query, limit=5)
            except Exception as exc:  # noqa: BLE001 -- network/DB failures, not just ours
                return {"error": f"Strategy corpus search failed: {exc}"}
            return {"results": results}

        if name == "get_price_changes":
            limit = tool_input["limit"] if "limit" in tool_input else 10
            limit = _validate_int(limit, "limit", 1, 100)
            return fpl_tools.get_price_changes(client=client, limit=limit)

        raise ToolValidationError(f"Unknown tool: {name}")

    except ToolValidationError as exc:
        return {"error": str(exc)}
    except FPLAPIError as exc:
        return {"error": f"FPL API request failed: {exc}"}
    except KeyError as exc:
        return {"error": f"Missing required field: {exc}"}
