"""Value-over-replacement (VOR) for the draft engine (ARCHITECTURE.md
section 5, step 2).

A player's draft value = their projected points minus the projected
points of the "replacement level" player at the same position -- the
player who'd still be available at that position after every squad in
the league has filled its required slots there. This is what makes
positional scarcity show up in recommendations (e.g. a mediocre keeper
becomes valuable once the pool of decent keepers runs out).

Replacement rank is derived directly from FPL's fixed squad composition
(2 GKP, 5 DEF, 5 MID, 3 FWD -- confirmed against the live Draft API's
settings.squad) times league_size: that's exactly how many players at
each position get drafted across a full league, so the next-ranked
player at that position is the natural replacement-level baseline.
"""

from fpl_assistant.api.client import FPLClient
from fpl_assistant.api.draft_client import DraftClient
from fpl_assistant.draft.valuation import get_player_valuations

SQUAD_SLOTS = {"GKP": 2, "DEF": 5, "MID": 5, "FWD": 3}


def compute_vor(valuations: list[dict], league_size: int) -> list[dict]:
    """Adds a `vor` field to each valuation entry, sorted by vor descending.

    Players with no usable projection (high_variance, projected_points is
    None) get vor=None and sort last -- there's nothing to subtract from,
    and ranking them against a VOR baseline would imply a confidence the
    valuation step deliberately didn't claim (see valuation.py).
    """
    if league_size <= 0:
        raise ValueError(f"league_size must be positive, got {league_size}")

    by_position: dict[str, list[dict]] = {}
    for v in valuations:
        by_position.setdefault(v["position"], []).append(v)

    replacement_points = {}
    for position, players in by_position.items():
        ranked = sorted(
            (p for p in players if p["projected_points"] is not None),
            key=lambda p: p["projected_points"],
            reverse=True,
        )
        replacement_rank = league_size * SQUAD_SLOTS[position]
        if replacement_rank < len(ranked):
            replacement_points[position] = ranked[replacement_rank]["projected_points"]
        else:
            # Fewer valid-projection players than the full league needs at
            # this position -- treat replacement level as 0 rather than
            # indexing off the end of the list.
            replacement_points[position] = 0

    result = []
    for v in valuations:
        entry = dict(v)
        entry["vor"] = (
            v["projected_points"] - replacement_points[v["position"]]
            if v["projected_points"] is not None
            else None
        )
        result.append(entry)

    # `v["vor"] if ... is not None else float("-inf")`, not `v["vor"] or
    # float("-inf")` -- a real vor of exactly 0 is falsy and must not be
    # treated as "no signal" (same falsy-zero bug this codebase already
    # guards against elsewhere, e.g. agent/tools.py's num_gameweeks check).
    result.sort(
        key=lambda v: (v["vor"] is not None, v["vor"] if v["vor"] is not None else float("-inf")),
        reverse=True,
    )
    return result


def get_valuations_with_vor(
    league_size: int, client: FPLClient | None = None, draft_client: DraftClient | None = None
) -> list[dict]:
    """Convenience wrapper: valuation + VOR in one call."""
    valuations = get_player_valuations(client=client, draft_client=draft_client)
    return compute_vor(valuations, league_size)
