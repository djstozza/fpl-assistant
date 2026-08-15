"""Live draft-state tracking, closing the gap ARCHITECTURE.md's Draft API
notes anticipated but left unbuilt: get_draft_recommendation's
current_roster/drafted_players previously had to be typed in by hand.
"Draft team tracking can be pure polling against element-status ... no
manual tracking fallback ... needed" -- this is that polling, wired up.

Sourced from DraftClient.get_choices, not get_element_status: verified
live against a real 8-team, 120-pick draft that element-status stays
stale for its entire duration (owner always None, league draft_status
stuck at "pre") while choices updates pick-by-pick in real time. An
earlier version of this module used element-status and had this exact
bug -- see get_element_status's docstring for the live evidence.
draft_status here is likewise derived from choices (pick count vs the
full league's SQUAD_SIZE * league_size), not league["draft_status"],
for the same reason.

Deliberately doesn't call the classic-game FPLClient.get_bootstrap_static()
for player names/positions via a second Draft-API bootstrap-static fetch:
uses the already-cached classic bootstrap-static instead.

CORRECTION (was: "verified live that Draft and classic API element IDs
... are identical for the same player, spot-checked Tarkowski, id 229"):
that claim is false in general -- confirmed live (2026-08, league 36593)
a real batch of ~27 recently-transferred players had DIVERGED ids
between the two APIs (e.g. id 580 was a DEF in Draft's data but a
different real person, a MID, in Classic's). Tarkowski's id happening to
match was not evidence of a guarantee. This module's my_roster is built
by resolving choices' (Draft-sourced) element ids against
elements_by_id (Classic-sourced) exactly like the bug that was found and
fixed in draft/valuation.py's get_player_valuations (see that module's
docstring and ARCHITECTURE.md) -- meaning this module likely has the
same live bug for any roster containing one of the affected players,
just not yet fixed here. Flagged, not fixed, in this pass.

Scope note: this resolves *drafted_players* and *current_roster* (from
choices) fully -- everything get_draft_recommendation needs except
seed_position. Your draft slot isn't derivable from league/{id}/details
pre-draft (order_method can be "random" with no seed assigned until the
draft actually starts), and choices only records a pick's round/entry, not
which snake-order slot that entry drew -- seed_position stays a required,
human-supplied input.
"""

from fpl_assistant.api.client import FPLClient
from fpl_assistant.api.draft_client import DraftClient
from fpl_assistant.api.tools import POSITIONS
from fpl_assistant.draft.constraints import SQUAD_SIZE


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
    roster` is populated (in draft order, earliest round first); if
    omitted, it's None and the caller only gets drafted_players (e.g. for
    a first pass before you know your own entry_id).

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

    choices = draft_client.get_choices(league_id)["choices"]
    bootstrap = client.get_bootstrap_static()
    elements_by_id = {e["id"]: e for e in bootstrap["elements"]}
    teams_by_id = {t["id"]: t for t in bootstrap["teams"]}

    drafted_players = [choice["element"] for choice in choices]

    my_roster = None
    if my_entry_id is not None:
        my_choices = sorted(
            (c for c in choices if c["entry"] == my_entry_id),
            key=lambda c: c["round"],
        )
        my_roster = [
            {
                "player_id": elements_by_id[c["element"]]["id"],
                "name": elements_by_id[c["element"]]["web_name"],
                "team": teams_by_id[elements_by_id[c["element"]]["team"]]["name"],
                "position": POSITIONS[elements_by_id[c["element"]]["element_type"]],
            }
            for c in my_choices
        ]

    total_picks = SQUAD_SIZE * len(managers)
    if len(choices) == 0:
        draft_status = "pre"
    elif len(choices) >= total_picks:
        draft_status = "complete"
    else:
        draft_status = "in_progress"

    return {
        "league_id": league_id,
        "league_name": league["name"],
        "draft_status": draft_status,
        "draft_dt": league["draft_dt"],
        "league_size": len(managers),
        "managers": managers,
        "drafted_players": drafted_players,
        "my_entry_id": my_entry_id,
        "my_roster": my_roster,
    }
