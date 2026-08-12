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
from fpl_assistant.api.draft_client import DraftAPIError, DraftClient
from fpl_assistant.classic import optimize as classic_optimize
from fpl_assistant.draft import constraints as draft_constraints
from fpl_assistant.draft import recommend as draft_recommend
from fpl_assistant.draft import state as draft_state
from fpl_assistant.draft import trade as draft_trade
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


def _validate_number(value, field_name: str, minimum: float, maximum: float) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ToolValidationError(f"{field_name} must be a number, got {value!r}")
    if not (minimum <= value <= maximum):
        raise ToolValidationError(
            f"{field_name} must be between {minimum} and {maximum}, got {value}"
        )
    return float(value)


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
            "planning based on opponent strength. Also returns blank_gameweeks and "
            "double_gameweeks per club (explicit, already detected -- don't "
            "recompute by counting fixtures_by_club entries yourself), relevant "
            "for chip timing and squad coverage questions."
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
            "Get form, season totals, expected goals/assists, price, recent "
            "gameweek-by-gameweek history, current availability (injury/"
            "suspension/doubt, null if fully fit), and set-piece duties "
            "(penalties/free_kicks/corners this player takes for their club, if "
            "any) for a single player, by FPL player ID."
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
        "name": "search_players",
        "description": (
            "Look up FPL player IDs by name. Use this whenever you have a player's "
            "name but need their player_id for another tool (get_player_stats, "
            "get_classic_squad_recommendation's must_include, draft's "
            "current_roster/drafted_players) -- don't guess an ID from memory, "
            "player IDs are assigned per-season and not something you can reliably "
            "know. Matches on partial name (surname, first name, or full name), "
            "case-insensitive. If multiple players match, use team/position to "
            "disambiguate or ask the user."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Player name or partial name to search for, e.g. 'Haaland'",
                },
                "limit": {
                    "type": "integer",
                    "description": "Max matches to return, e.g. 10",
                },
            },
            "required": ["query", "limit"],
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
    {
        "name": "get_draft_state",
        "description": (
            "Get the live state of a Draft league: who's drafted whom so far, "
            "straight from the FPL Draft API (not the classic game API). Use "
            "this before get_draft_recommendation during an actual live draft, "
            "instead of asking the user to list every pick by hand -- returns "
            "league_size, drafted_players (feed straight into "
            "get_draft_recommendation's drafted_players), and a managers list "
            "(entry_id + name) so you can help the user find their own "
            "entry_id by matching their team/manager name. Pass my_entry_id "
            "once you know it (or the user tells you which manager they are) "
            "to also get my_roster (feed into current_roster). Doesn't return "
            "seed_position -- that's not derivable from this data pre-draft, "
            "ask the user for it separately."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "league_id": {
                    "type": "integer",
                    "description": "The Draft league ID (from the league's URL)",
                },
                "my_entry_id": {
                    "type": ["integer", "null"],
                    "description": (
                        "The user's own entry_id within this league, if known -- "
                        "look it up in a prior call's managers list by name if you "
                        "don't have it yet. Pass null if not yet known; you'll get "
                        "drafted_players but not my_roster."
                    ),
                },
            },
            "required": ["league_id", "my_entry_id"],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "name": "get_draft_recommendation",
        "description": (
            "Get round-by-round draft targets for a Fantasy Premier League "
            "snake draft. Simulates the rest of the draft using "
            "value-over-replacement rankings and returns 2-3 alternates per "
            "remaining round at the positions your squad still needs, "
            "predicted to still be available at that pick. Works both "
            "pre-draft (leave current_roster and drafted_players empty) and "
            "mid-draft (pass your squad so far and everyone's picks so far -- "
            "use get_draft_state to fetch these live instead of asking the "
            "user to list every pick by hand -- to resume from the next "
            "round). Ask the user for seed_position and league_size if you "
            "don't have them -- don't guess."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "seed_position": {
                    "type": "integer",
                    "description": "Your draft slot, 1-indexed (1 = first overall pick)",
                },
                "league_size": {
                    "type": "integer",
                    "description": "Number of teams/managers in the draft league",
                },
                "current_roster": {
                    "type": "array",
                    "items": {"type": "integer"},
                    "description": (
                        "Player IDs you've already drafted, if mid-draft. Defaults to an "
                        "empty list for pre-draft planning -- don't ask the user for this, "
                        "just omit it or pass an empty list."
                    ),
                },
                "drafted_players": {
                    "type": "array",
                    "items": {"type": "integer"},
                    "description": (
                        "Player IDs drafted by anyone so far (including yours), if "
                        "mid-draft. Defaults to an empty list for pre-draft planning -- "
                        "don't ask the user for this, just omit it or pass an empty list."
                    ),
                },
                "max_per_club": {
                    "type": "integer",
                    "description": (
                        "Max players allowed from one club per squad. Unlike Classic FPL, "
                        "the Draft game enforces no per-club cap by default (confirmed live "
                        "against both a real league's settings and an actual completed "
                        "draft) -- pass 15 (i.e. effectively unconstrained, since no squad "
                        "can exceed 15 players total anyway) unless the user says their "
                        "league imposes its own house-rule limit, in which case pass that "
                        "number instead. Don't default to 3 here -- that's the Classic FPL "
                        "rule, not Draft's."
                    ),
                },
            },
            "required": [
                "seed_position",
                "league_size",
                "current_roster",
                "drafted_players",
                "max_per_club",
            ],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "name": "get_classic_squad_recommendation",
        "description": (
            "Get an optimal 15-man Classic FPL squad within a budget: maximizes "
            "the starting XI's projected points subject to exactly 2 GKP/5 DEF/5 "
            "MID/3 FWD, a per-club cap, and the total squad cost staying within "
            "budget. The bench is filled with the cheapest legal options, not "
            "optimized for points, since bench players don't score in a normal "
            "gameweek -- this is a budget-constrained squad-building tool, "
            "distinct from get_draft_recommendation (which has no budget and "
            "instead models scarcity from opponents picking before you in a "
            "draft league). Use this for Classic FPL, not Draft."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "budget": {
                    "type": "number",
                    "description": (
                        "Total squad budget in £m. Defaults to 100.0 (the "
                        "standard Classic FPL starting budget) if not "
                        "specified -- don't ask the user for this unless "
                        "they mention a non-standard budget."
                    ),
                },
                "max_per_club": {
                    "type": "integer",
                    "description": (
                        "Max players allowed from one club per squad. Defaults "
                        "to 3 (the standard FPL rule) if not specified -- don't "
                        "ask the user for this unless they mention a different "
                        "limit."
                    ),
                },
                "must_include": {
                    "type": "array",
                    "items": {"type": "integer"},
                    "description": (
                        "Player IDs that must be in the 15-man squad, e.g. if the "
                        "user says they want a specific player regardless of "
                        "whether they're optimal (\"I want Haaland in my team\"). "
                        "Doesn't force them into the starting XI -- the optimizer "
                        "still decides that. Defaults to an empty list. If you have "
                        "a player's name but not their ID, use search_players first."
                    ),
                },
            },
            "required": ["budget", "max_per_club", "must_include"],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "name": "evaluate_squad",
        "description": (
            "Evaluate a specific 15-man Classic FPL squad the user already has or "
            "is considering -- e.g. they paste/describe their real team and ask "
            "'is this good?' or 'what's my best lineup?'. Unlike "
            "get_classic_squad_recommendation, this doesn't choose which players "
            "to use; it takes exactly the 15 given player_ids and works out the "
            "highest-scoring legal starting XI from just those players, plus "
            "total squad cost. Requires exactly 2 GKP/5 DEF/5 MID/3 FWD among the "
            "15 IDs -- use search_players first for any player you only have a "
            "name for."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "player_ids": {
                    "type": "array",
                    "items": {"type": "integer"},
                    "description": "Exactly 15 player IDs: 2 GKP, 5 DEF, 5 MID, 3 FWD",
                },
            },
            "required": ["player_ids"],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "name": "evaluate_trade",
        "description": (
            "Evaluate a proposed Draft league trade: giving up players_out "
            "(must already be on current_roster) for players_in (must not "
            "already be on it). Returns VOR and draft_rank deltas for the "
            "swap, any price_value_note on the traded players, and whether "
            "the resulting 15-man roster would still be legal (squad slots, "
            "per-club limit) -- it does NOT return a 'good trade or not' "
            "verdict, so weigh the numbers yourself when answering. Use "
            "get_draft_state first if you don't already have current_roster, "
            "and search_players for any player you only have a name for."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "players_out": {
                    "type": "array",
                    "items": {"type": "integer"},
                    "description": "Player IDs being given up, must already be on current_roster",
                },
                "players_in": {
                    "type": "array",
                    "items": {"type": "integer"},
                    "description": "Player IDs being received, must not already be on current_roster",
                },
                "current_roster": {
                    "type": "array",
                    "items": {"type": "integer"},
                    "description": "The user's full current squad (player IDs) before the trade",
                },
                "league_size": {
                    "type": "integer",
                    "description": "Number of teams/managers in the draft league",
                },
                "max_per_club": {
                    "type": "integer",
                    "description": (
                        "Max players allowed from one club per squad. Unlike Classic FPL, "
                        "the Draft game enforces no per-club cap by default (confirmed live) "
                        "-- pass 15 (effectively unconstrained) unless the user says their "
                        "league imposes its own house-rule limit, in which case pass that "
                        "number instead. Don't default to 3 here -- that's the Classic FPL "
                        "rule, not Draft's."
                    ),
                },
            },
            "required": [
                "players_out",
                "players_in",
                "current_roster",
                "league_size",
                "max_per_club",
            ],
            "additionalProperties": False,
        },
        "strict": True,
    },
]


def execute_tool(
    name: str,
    tool_input: dict,
    client: FPLClient,
    retriever: Retriever | None = None,
    draft_client: DraftClient | None = None,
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

    `draft_client` is optional and defaults to None -- get_draft_state
    constructs its own DraftClient if one isn't passed, same fallback
    pattern as `client: FPLClient | None = None` throughout this codebase
    (e.g. draft_recommend.get_draft_recommendation), kept as a parameter
    here mainly so tests can inject a mock without hitting the network.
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

        if name == "search_players":
            query = tool_input["query"]
            if not isinstance(query, str) or not query.strip():
                raise ToolValidationError("query must be a non-empty string")
            limit = tool_input["limit"] if "limit" in tool_input else 10
            limit = _validate_int(limit, "limit", 1, 50)
            return fpl_tools.search_players(query, client=client, limit=limit)

        if name == "get_draft_state":
            league_id = _validate_id(tool_input["league_id"], "league_id")
            my_entry_id = tool_input.get("my_entry_id")
            if my_entry_id is not None:
                my_entry_id = _validate_id(my_entry_id, "my_entry_id")
            return draft_state.get_draft_state(
                league_id, my_entry_id=my_entry_id, draft_client=draft_client, client=client
            )

        if name == "get_draft_recommendation":
            seed_position = _validate_id(tool_input["seed_position"], "seed_position")
            league_size = _validate_int(tool_input["league_size"], "league_size", 2, 20)
            current_roster = tool_input["current_roster"] if "current_roster" in tool_input else []
            drafted_players = (
                tool_input["drafted_players"] if "drafted_players" in tool_input else []
            )
            max_per_club = (
                tool_input["max_per_club"]
                if "max_per_club" in tool_input
                else draft_constraints.DEFAULT_MAX_PER_CLUB
            )
            max_per_club = _validate_int(max_per_club, "max_per_club", 1, 15)
            for field_name, value in [
                ("current_roster", current_roster),
                ("drafted_players", drafted_players),
            ]:
                if not isinstance(value, list) or not all(
                    isinstance(x, int) and not isinstance(x, bool) for x in value
                ):
                    raise ToolValidationError(f"{field_name} must be a list of integers")
            recommendations = draft_recommend.get_draft_recommendation(
                seed_position,
                league_size,
                current_roster=current_roster,
                drafted_players=drafted_players,
                max_per_club=max_per_club,
                client=client,
                draft_client=draft_client,
            )
            return {"recommendations": recommendations}

        if name == "get_classic_squad_recommendation":
            budget = tool_input["budget"] if "budget" in tool_input else classic_optimize.DEFAULT_BUDGET
            budget = _validate_number(budget, "budget", 1.0, 1000.0)
            max_per_club = (
                tool_input["max_per_club"]
                if "max_per_club" in tool_input
                else classic_optimize.DEFAULT_MAX_PER_CLUB
            )
            max_per_club = _validate_int(max_per_club, "max_per_club", 1, 15)
            must_include = tool_input["must_include"] if "must_include" in tool_input else []
            if not isinstance(must_include, list) or not all(
                isinstance(x, int) and not isinstance(x, bool) for x in must_include
            ):
                raise ToolValidationError("must_include must be a list of integers")
            result = classic_optimize.get_classic_squad_recommendation(
                budget=budget, max_per_club=max_per_club, must_include=must_include, client=client
            )
            return result

        if name == "evaluate_squad":
            player_ids = tool_input["player_ids"]
            if not isinstance(player_ids, list) or not all(
                isinstance(x, int) and not isinstance(x, bool) for x in player_ids
            ):
                raise ToolValidationError("player_ids must be a list of integers")
            return classic_optimize.evaluate_squad(player_ids, client=client)

        if name == "evaluate_trade":
            league_size = _validate_int(tool_input["league_size"], "league_size", 2, 20)
            max_per_club = (
                tool_input["max_per_club"]
                if "max_per_club" in tool_input
                else draft_constraints.DEFAULT_MAX_PER_CLUB
            )
            max_per_club = _validate_int(max_per_club, "max_per_club", 1, 15)
            for field_name in ("players_out", "players_in", "current_roster"):
                value = tool_input[field_name]
                if not isinstance(value, list) or not all(
                    isinstance(x, int) and not isinstance(x, bool) for x in value
                ):
                    raise ToolValidationError(f"{field_name} must be a list of integers")
            return draft_trade.evaluate_trade(
                tool_input["players_out"],
                tool_input["players_in"],
                tool_input["current_roster"],
                league_size,
                max_per_club=max_per_club,
                client=client,
                draft_client=draft_client,
            )

        raise ToolValidationError(f"Unknown tool: {name}")

    except ToolValidationError as exc:
        return {"error": str(exc)}
    except FPLAPIError as exc:
        return {"error": f"FPL API request failed: {exc}"}
    except DraftAPIError as exc:
        return {"error": f"Draft API request failed: {exc}"}
    except KeyError as exc:
        return {"error": f"Missing required field: {exc}"}
    except ValueError as exc:
        # get_draft_recommendation / simulate_draft / evaluate_trade raise
        # clear ValueErrors for things schema validation can't catch
        # (illegal roster composition, seed_position out of range for the
        # given league_size, trading a player not on current_roster, etc.)
        # -- surface them as-is rather than crashing.
        return {"error": str(exc)}
