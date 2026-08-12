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


# How much weight draft_rank (FPL's own staff-curated overall pre-draft
# ranking) gets against our own VOR when ranking players, as a straight
# 50/50 blend of each candidate's percentile on both scales. Verified
# live the two signals mostly agree (most players land within a few
# spots of each other on both), but diverge sharply for a specific,
# real pattern our points-only VOR structurally can't see: players
# coming off an injury-disrupted season (Saka, Palmer, Isak, Havertz --
# all confirmed real 2025/26 cases) and big transfers/role upgrades
# (Wirtz, Mbeumo, Doku). A straight 50/50 average, not a small nudge,
# because the divergent cases are exactly the ones worth surfacing
# higher, not smoothing over. Shared by get_draft_recommendation's
# target ordering (recommend.py) and simulate_draft's own pick
# selection (simulate.py) -- see blended_percentile/blended_effective_vor.
DRAFT_RANK_BLEND_WEIGHT = 0.5


def blended_percentile(candidates: list[dict]) -> dict[int, float]:
    """{player_id: score in [0, 1]}, a blend of each candidate's VOR
    percentile and draft_rank percentile *within this candidate set*
    (not globally) -- keeps both signals on the same 0-1 scale
    regardless of how many candidates are being compared, avoiding any
    unit/scale mismatch between VOR (points) and draft_rank (an integer
    1-600ish). 1.0 is best, 0.0 is worst on the blended scale.

    A candidate missing draft_rank (draft_client wasn't passed, or FPL
    hasn't assigned one) gets the worst draft_rank percentile (0)
    rather than crashing -- degrades to weighing VOR alone more heavily
    for that one player specifically, not a hard failure. But if
    *nobody* in `candidates` has a draft_rank (e.g. a synthetic pool in
    a test, or draft_client unavailable), blending is skipped entirely
    and this returns pure VOR percentiles unchanged -- uniformly halving
    every percentile in that case would preserve relative order but
    silently distort any caller (see blended_effective_vor) that treats
    the output as more than just a sort key.
    """
    n = len(candidates)
    if n <= 1:
        return {p["player_id"]: 1.0 for p in candidates}

    by_vor = sorted(candidates, key=lambda p: p["vor"], reverse=True)
    vor_pct = {p["player_id"]: 1 - i / (n - 1) for i, p in enumerate(by_vor)}

    if not any(p.get("draft_rank") is not None for p in candidates):
        return vor_pct

    by_draft_rank = sorted(
        candidates,
        key=lambda p: p["draft_rank"] if p.get("draft_rank") is not None else float("inf"),
    )
    draft_rank_pct = {
        p["player_id"]: (0.0 if p.get("draft_rank") is None else 1 - i / (n - 1))
        for i, p in enumerate(by_draft_rank)
    }

    return {
        p["player_id"]: (1 - DRAFT_RANK_BLEND_WEIGHT) * vor_pct[p["player_id"]]
        + DRAFT_RANK_BLEND_WEIGHT * draft_rank_pct[p["player_id"]]
        for p in candidates
    }


def blended_effective_vor(candidates: list[dict]) -> dict[int, float]:
    """{player_id: VOR-points-scale value}, not a 0-1 percentile -- built
    by taking each candidate's blended_percentile score and remapping it
    onto the actual VOR value sitting at that percentile within this same
    candidate set (a quantile/rank transplant). Keeps the output in
    genuine VOR-points units so a caller with VOR-point-scale calibration
    (simulate.py's softmax temperature and goalkeeper-timing penalty were
    tuned against real VOR point gaps, e.g. Haaland vor=203 vs the next-
    best 145) doesn't need to be recalibrated for a 0-1 percentile scale
    -- draft_rank shifts *where* in that points distribution a player
    lands, without changing the distribution's own units or spread.

    When nobody in `candidates` has a draft_rank, blended_percentile
    degrades to pure vor_pct, which round-trips through this remap back
    to each candidate's own unmodified vor exactly (provably: candidate
    at vor-rank i gets percentile 1-i/(n-1), remaps to index
    round((1-(1-i/(n-1)))*(n-1)) = i, i.e. their own vor) -- so callers
    that pass a pool without draft_rank data see no behavior change.
    """
    n = len(candidates)
    if n <= 1:
        return {p["player_id"]: p["vor"] for p in candidates}

    percentiles = blended_percentile(candidates)
    by_vor_desc = sorted(candidates, key=lambda p: p["vor"], reverse=True)
    vor_values = [p["vor"] for p in by_vor_desc]

    result = {}
    for p in candidates:
        idx = round((1 - percentiles[p["player_id"]]) * (n - 1))
        result[p["player_id"]] = vor_values[idx]
    return result
