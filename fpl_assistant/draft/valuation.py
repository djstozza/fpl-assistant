"""Player valuation for the draft recommendation engine (ARCHITECTURE.md
section 5, step 1: "start simple, don't over-engineer v1").

v1 signal: each player's prior-season total_points, taken directly from
bootstrap-static. FPL carries the *previous* completed season's final
total_points/minutes in that field right up until the new season's first
gameweek kicks off, then resets it to accumulate the new season instead
(confirmed against the live API ahead of the 2026/27 season -- see
_season_has_started). So this is only a valid "last season" signal
pre-season, which is also when a draft actually happens.

v1 limitation, not a bug: once a season is underway, total_points no
longer means "last season" and this module doesn't attempt to re-derive
it (e.g. via per-player element-summary history_past calls) -- every
player is treated as high-variance/no-signal in that case. Revisit if the
draft engine needs to support in-season/mid-season drafts.

Debutants (new signings, promoted-club players, anyone with no prior PL
season) naturally have total_points == 0 in this same field. Rather than
faking a projection for them, they're flagged high_variance and given the
player's official price as the rough external signal instead (FPL's own
staff price new players using transfer fee/reputation/expected role -- a
genuine judgment call worth surfacing, not stats-derived). See
ARCHITECTURE.md section 5's debutant edge case.
"""

from fpl_assistant.api.client import FPLClient
from fpl_assistant.api.tools import POSITIONS


def _season_has_started(bootstrap: dict) -> bool:
    return any(event["finished"] for event in bootstrap["events"])


def get_player_valuations(client: FPLClient | None = None) -> list[dict]:
    """One valuation entry per player, ranked by projected_points descending
    (high_variance/no-signal players sorted last).

    Each entry: player_id, name, team, position, price, last_season_points
    (raw signal, None if unavailable), projected_points (same as
    last_season_points for now -- a placeholder for a real projection
    formula later), high_variance.
    """
    client = client or FPLClient()
    bootstrap = client.get_bootstrap_static()
    teams_by_id = {team["id"]: team for team in bootstrap["teams"]}

    pre_season = not _season_has_started(bootstrap)

    valuations = []
    for element in bootstrap["elements"]:
        last_season_points = element["total_points"] if pre_season else None
        projected_points = last_season_points or None
        valuations.append(
            {
                "player_id": element["id"],
                "name": element["web_name"],
                "team": teams_by_id[element["team"]]["name"],
                "position": POSITIONS[element["element_type"]],
                "price": element["now_cost"] / 10,
                "last_season_points": last_season_points,
                "projected_points": projected_points,
                "high_variance": projected_points is None,
            }
        )

    valuations.sort(
        key=lambda v: (v["projected_points"] is not None, v["projected_points"] or 0),
        reverse=True,
    )
    return valuations
