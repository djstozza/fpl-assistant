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

my_roster identity (name/team/position) is sourced from DraftClient's own
bootstrap-static, not the classic-game FPLClient's -- NOT an arbitrary
choice: choices' `element` ids are Draft-API-sourced, and confirmed live
(2026-08, league 36593) that Draft and Classic API element ids can
genuinely diverge for the same numeric id (a real batch of ~27
recently-transferred players had the two APIs assign the same id range
to different real people -- e.g. id 580 was a DEF in Draft's data but a
different real person, a MID, in Classic's). An earlier version of this
module used classic's bootstrap-static for identity here (on the
now-corrected assumption the two APIs' ids always agree, "verified"
against one spot-checked player, Tarkowski) and had this exact bug --
see api/identity.py's module docstring for the full story, shared with
the same fix in draft/valuation.py's get_player_valuations. Team names
are the one part still safe to resolve from either API's bootstrap-static
interchangeably -- confirmed live the two APIs' team ids/names are fully
identical (only 20 teams, far more stable than the ~587 players), so
Draft's own teams list (already fetched in the same call) is used here
too, avoiding a second network call rather than because Classic's would
be wrong.

Scope note: this resolves *drafted_players* and *current_roster* (from
choices) fully -- everything get_draft_recommendation needs except
seed_position. Your draft slot isn't derivable from league/{id}/details
pre-draft (order_method can be "random" with no seed assigned until the
draft actually starts), and choices only records a pick's round/entry, not
which snake-order slot that entry drew -- seed_position stays a required,
human-supplied input.
"""

from fpl_assistant.api.draft_client import DraftClient
from fpl_assistant.api.tools import POSITIONS
from fpl_assistant.draft.constraints import SQUAD_SIZE


def get_draft_state(
    league_id: int,
    my_entry_id: int | None = None,
    draft_client: DraftClient | None = None,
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

    No longer takes a `client: FPLClient` param (removed, not just
    unused-but-kept) -- this module never needed anything from the
    classic-game API except as an identity source, and that was the bug
    (see module docstring). There's nothing left for it to do here.
    """
    draft_client = draft_client or DraftClient()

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
    draft_bootstrap = draft_client.get_bootstrap_static()
    elements_by_id = {e["id"]: e for e in draft_bootstrap["elements"]}
    teams_by_id = {t["id"]: t for t in draft_bootstrap["teams"]}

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
