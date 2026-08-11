"""Live draft-state tracking, closing the gap ARCHITECTURE.md's Draft API
notes anticipated but left unbuilt: get_draft_recommendation's
current_roster/drafted_players previously had to be typed in by hand.
"Draft team tracking can be pure polling against element-status ... no
manual tracking fallback ... needed" -- this is that polling, wired up.

Deliberately doesn't call the classic-game FPLClient.get_bootstrap_static()
for player names/positions via a second Draft-API bootstrap-static fetch:
verified live that Draft and classic API element IDs and team IDs are
identical for the same player (spot-checked Tarkowski, id 229, matches on
both), so the already-cached classic bootstrap-static is reused instead of
a redundant fetch.

Scope note: this resolves *drafted_players* and *current_roster* (from
element-status's owner field) fully -- everything get_draft_recommendation
needs except seed_position. Your draft slot isn't derivable from
league/{id}/details pre-draft (order_method can be "random" with no seed
assigned until the draft actually starts) and this module doesn't attempt
to infer it from the choices feed either: unlike element-status, this
project has no live in-progress draft to verify that feed's populated
shape against (every league checked during development was still
draft_status "pre", choices always empty) -- inventing an unverified
parse of it would repeat exactly the mistake this whole codebase has
consistently avoided (see e.g. the backtest module's insistence on
verifying candidate signals against live data before trusting them).
seed_position stays a required, human-supplied input.
"""

from fpl_assistant.api.client import FPLClient
from fpl_assistant.api.draft_client import DraftClient
from fpl_assistant.api.tools import POSITIONS


def get_draft_state(
    league_id: int,
    my_entry_id: int | None = None,
    draft_client: DraftClient | None = None,
    client: FPLClient | None = None,
) -> dict:
    """Current state of a Draft league: who's drafted whom so far, ready to
    feed straight into get_draft_recommendation's current_roster/
    drafted_players.

    `my_entry_id` identifies which manager is "you" (see the `managers`
    list in the result for entry_id -> name mapping -- match by name if
    the user doesn't already know their own entry_id). If given, `my_
    roster` is populated; if omitted, it's None and the caller only gets
    drafted_players (e.g. for a first pass before you know your own
    entry_id).

    Raises ValueError if my_entry_id doesn't match any manager in the
    league.
    """
    draft_client = draft_client or DraftClient()
    client = client or FPLClient()

    details = draft_client.get_league_details(league_id)
    league = details["league"]
    managers = [
        {
            "entry_id": entry["entry_id"],
            "name": entry["entry_name"],
            "manager_name": f"{entry['player_first_name']} {entry['player_last_name']}",
        }
        for entry in details["league_entries"]
    ]

    if my_entry_id is not None and not any(m["entry_id"] == my_entry_id for m in managers):
        raise ValueError(f"my_entry_id {my_entry_id} is not a manager in league {league_id}")

    element_status = draft_client.get_element_status(league_id)["element_status"]
    bootstrap = client.get_bootstrap_static()
    elements_by_id = {e["id"]: e for e in bootstrap["elements"]}
    teams_by_id = {t["id"]: t for t in bootstrap["teams"]}

    drafted_players = []
    my_roster = [] if my_entry_id is not None else None
    for status in element_status:
        if status["owner"] is None:
            continue
        drafted_players.append(status["element"])
        if my_entry_id is not None and status["owner"] == my_entry_id:
            element = elements_by_id[status["element"]]
            my_roster.append(
                {
                    "player_id": element["id"],
                    "name": element["web_name"],
                    "team": teams_by_id[element["team"]]["name"],
                    "position": POSITIONS[element["element_type"]],
                }
            )

    return {
        "league_id": league_id,
        "league_name": league["name"],
        "draft_status": league["draft_status"],
        "draft_dt": league["draft_dt"],
        "league_size": len(managers),
        "managers": managers,
        "drafted_players": drafted_players,
        "my_entry_id": my_entry_id,
        "my_roster": my_roster,
    }
