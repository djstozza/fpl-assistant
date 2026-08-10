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
season) naturally have total_points == 0 in this same field. Per
ARCHITECTURE.md section 5's debutant edge case, they're flagged
high_variance and given the player's official price as the rough
external signal instead (FPL's own staff price new players using
transfer fee/reputation/expected role -- a genuine judgment call worth
surfacing, not stats-derived).

That price signal is made *usable*, not just surfaced: for each
position, a simple linear regression of projected_points on price is
fit from the established (non-high_variance) players in that position,
then applied to backfill debutants' projected_points from their price.
Verified against live data this is a real, position-varying
relationship, not noise (r=0.49-0.71 per position; a single global fit
across all positions was both less accurate and ignored that GKP/DEF/
MID/FWD have different points-per-price shapes). Debutants stay flagged
high_variance=True throughout -- this makes their number *comparable* to
real projections for ranking purposes, it doesn't claim the same
confidence in it.
"""

from fpl_assistant.api.client import FPLClient
from fpl_assistant.api.tools import POSITIONS


def _season_has_started(bootstrap: dict) -> bool:
    return any(event["finished"] for event in bootstrap["events"])


def _fit_price_to_points(established: list[dict]) -> tuple[float, float]:
    """Linear regression of projected_points on price over `established`
    (players with a real, non-derived projection). Returns (slope,
    intercept); (0.0, mean_points) if there's no price variance to fit
    against, (0.0, 0.0) if there are no established players at all.
    """
    if not established:
        return 0.0, 0.0

    n = len(established)
    mean_price = sum(p["price"] for p in established) / n
    mean_points = sum(p["projected_points"] for p in established) / n
    covariance = sum(
        (p["price"] - mean_price) * (p["projected_points"] - mean_points) for p in established
    )
    variance = sum((p["price"] - mean_price) ** 2 for p in established)
    if variance == 0:
        return 0.0, mean_points

    slope = covariance / variance
    intercept = mean_points - slope * mean_price
    return slope, intercept


def get_player_valuations(client: FPLClient | None = None) -> list[dict]:
    """One valuation entry per player, ranked by projected_points descending.

    Each entry: player_id, name, team, position, price, last_season_points
    (raw signal, None if unavailable -- never backfilled, stays honest
    about what actually happened), projected_points (last_season_points
    if available, else a price-derived estimate for high_variance
    players -- see module docstring), high_variance.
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

    by_position: dict[str, list[dict]] = {}
    for v in valuations:
        by_position.setdefault(v["position"], []).append(v)

    for players in by_position.values():
        established = [p for p in players if p["projected_points"] is not None]
        slope, intercept = _fit_price_to_points(established)
        for p in players:
            if p["projected_points"] is None:
                p["projected_points"] = max(0.0, slope * p["price"] + intercept)

    valuations.sort(key=lambda v: v["projected_points"], reverse=True)
    return valuations
