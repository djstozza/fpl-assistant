"""Compose valuation + VOR + simulation + constraints into the
recommendation tool ARCHITECTURE.md section 5 specifies:

    get_draft_recommendation(seed_position, league_size, current_roster,
    drafted_players, max_per_club=3) -> ranked target list

Covers both modes from ARCHITECTURE.md's "Two modes" section:
- Pre-draft: current_roster and drafted_players empty -- one full
  simulation from round 1, producing a round-by-round target list.
- Pick-by-pick (live): current_roster/drafted_players reflect real state
  so far -- resumes the simulation from the next round.

v1 approximation, not a bug: your own team's future picks are modeled
accurately (seeded with your real current_roster), but opponents are
simulated anonymously -- every non-seed team starts each simulation run
with an empty roster rather than its real partial squad, since
drafted_players is just a flat set of player IDs with no per-manager
ownership breakdown. ARCHITECTURE.md itself anticipates this ("handling
when opponents deviate from the simulated assumptions"); real per-manager
rosters could be reconstructed later from the confirmed
draft.premierleague.com/api/league/{id}/element-status `owner` field if
this needs to get more precise.
"""

import random

from fpl_assistant.api.client import FPLClient
from fpl_assistant.api.draft_client import DraftClient
from fpl_assistant.draft.constraints import (
    DEFAULT_MAX_PER_CLUB,
    SQUAD_SIZE,
    SQUAD_SLOTS,
    club_counts,
    needed_positions,
    position_counts,
)
from fpl_assistant.draft.simulate import (
    pick_number_for_round,
    players_available_before_pick,
    simulate_draft,
)
from fpl_assistant.draft.vor import get_valuations_with_vor

DEFAULT_TARGETS_PER_ROUND = 3

# How much weight draft_rank (FPL's own staff-curated overall pre-draft
# ranking) gets against our own VOR when ordering targets, as a straight
# 50/50 blend of each candidate's percentile on both scales. Verified
# live the two signals mostly agree (most players land within a few
# spots of each other on both), but diverge sharply for a specific,
# real pattern our points-only VOR structurally can't see: players
# coming off an injury-disrupted season (Saka, Palmer, Isak, Havertz --
# all confirmed real 2025/26 cases) and big transfers/role upgrades
# (Wirtz, Mbeumo, Doku). A straight 50/50 average, not a small nudge,
# because the divergent cases are exactly the ones worth surfacing
# higher, not smoothing over.
DRAFT_RANK_BLEND_WEIGHT = 0.5


def _rank_targets_by_blended_score(candidates: list[dict]) -> list[dict]:
    """Re-orders `candidates` (already VOR-sorted on input) by a blend of
    VOR-percentile and draft_rank-percentile within just this candidate
    set, not global VOR/draft_rank -- keeps both signals on the same 0-1
    scale regardless of how many candidates are being compared, avoiding
    any unit/scale mismatch between VOR (points) and draft_rank (an
    integer 1-600ish).

    A candidate with no draft_rank (draft_client wasn't passed, or FPL
    hasn't assigned one) gets the worst draft_rank percentile (0) rather
    than crashing or being dropped -- degrades to trusting VOR alone for
    that one player, not a hard failure.
    """
    n = len(candidates)
    if n <= 1:
        return list(candidates)

    # Input is already VOR-descending (see players_available_before_pick),
    # so position in the list directly gives the VOR percentile.
    vor_percentile = {
        p["player_id"]: 1 - (i / (n - 1)) for i, p in enumerate(candidates)
    }

    by_draft_rank = sorted(
        candidates,
        key=lambda p: p["draft_rank"] if p.get("draft_rank") is not None else float("inf"),
    )
    draft_rank_percentile = {}
    for i, p in enumerate(by_draft_rank):
        draft_rank_percentile[p["player_id"]] = (
            0.0 if p.get("draft_rank") is None else 1 - (i / (n - 1))
        )

    def blended_score(p: dict) -> float:
        return (
            (1 - DRAFT_RANK_BLEND_WEIGHT) * vor_percentile[p["player_id"]]
            + DRAFT_RANK_BLEND_WEIGHT * draft_rank_percentile[p["player_id"]]
        )

    return sorted(candidates, key=blended_score, reverse=True)


def _resolve_roster(player_ids: list[int], pool_by_id: dict[int, dict]) -> list[dict]:
    roster = []
    for player_id in player_ids:
        if player_id not in pool_by_id:
            raise ValueError(f"current_roster contains unknown player_id: {player_id}")
        roster.append(pool_by_id[player_id])
    return roster


def _validate_roster_legality(roster: list[dict], max_per_club: int) -> None:
    if len(roster) > SQUAD_SIZE:
        raise ValueError(f"current_roster has more than {SQUAD_SIZE} players ({len(roster)})")
    counts = position_counts(roster)
    for position, count in counts.items():
        if count > SQUAD_SLOTS[position]:
            raise ValueError(
                f"current_roster has too many {position} players ({count} > {SQUAD_SLOTS[position]})"
            )
    for club, count in club_counts(roster).items():
        if count > max_per_club:
            raise ValueError(
                f"current_roster has too many players from {club} ({count} > {max_per_club})"
            )


def get_draft_recommendation(
    seed_position: int,
    league_size: int,
    current_roster: list[int] | None = None,
    drafted_players: list[int] | None = None,
    max_per_club: int = DEFAULT_MAX_PER_CLUB,
    targets_per_round: int = DEFAULT_TARGETS_PER_ROUND,
    client: FPLClient | None = None,
    draft_client: DraftClient | None = None,
    rng: random.Random | None = None,
) -> list[dict]:
    """Round-by-round draft targets for `seed_position`.

    `current_roster` and `drafted_players` are player_id lists (not full
    player dicts) -- current_roster is what *you've* drafted so far,
    drafted_players is everyone's picks so far including your own.

    Returns one entry per remaining round: {round, overall_pick, targets},
    where targets is up to `targets_per_round` players among the
    positions your simulated roster still needs at that point, predicted
    to still be available at that pick -- ordered by a blend of our own
    VOR and FPL's own staff-curated draft_rank (see
    _rank_targets_by_blended_score/DRAFT_RANK_BLEND_WEIGHT), not VOR
    alone. Constructs a real DraftClient by default (like `client`) rather
    than requiring the caller to opt in -- verified live this matters, not
    a nicety: our points-only VOR had Saka/Palmer/Isak ranked 34th/117th/
    185th overall after real 2025/26 injury-hit seasons, while FPL's own
    draft_rank (which factors in things a box score can't) had them at
    3/4/5 -- exactly the gap this blend exists to close.
    """
    # Checked before seed_position: with league_size<=0, "seed_position
    # must be between 1 and 0" blames the wrong parameter -- league_size
    # is the actual problem and deserves its own clear message.
    if league_size <= 0:
        raise ValueError(f"league_size must be positive, got {league_size}")
    if not (1 <= seed_position <= league_size):
        # Caught here with a clear message rather than left to surface as
        # simulate_draft's more generic "initial_rosters team_index" error.
        raise ValueError(
            f"seed_position must be between 1 and league_size ({league_size}), got {seed_position}"
        )
    if targets_per_round < 1:
        # Not just a sanity bound: targets[:targets_per_round] with a
        # negative value would silently slice off the *last* N targets
        # instead of erroring (Python list-slice semantics), not "give me
        # -N targets" as a caller might assume.
        raise ValueError(f"targets_per_round must be at least 1, got {targets_per_round}")

    current_roster = current_roster or []
    if len(current_roster) != len(set(current_roster)):
        raise ValueError("current_roster contains duplicate player_id")

    draft_client = draft_client or DraftClient()
    pool = get_valuations_with_vor(league_size, client=client, draft_client=draft_client)
    pool_by_id = {p["player_id"]: p for p in pool}

    current_roster_players = _resolve_roster(current_roster, pool_by_id)
    _validate_roster_legality(current_roster_players, max_per_club)

    drafted_player_ids = set(drafted_players or [])
    drafted_player_ids.update(p["player_id"] for p in current_roster_players)

    start_round = len(current_roster_players) + 1
    if start_round > SQUAD_SIZE:
        return []

    trace = simulate_draft(
        pool,
        league_size,
        max_per_club=max_per_club,
        rounds=SQUAD_SIZE,
        rng=rng,
        initial_rosters={seed_position: current_roster_players},
        drafted_player_ids=drafted_player_ids,
        start_round=start_round,
    )

    my_future_picks = sorted(
        (p for p in trace if p["team_index"] == seed_position),
        key=lambda p: p["round"],
    )

    recommendations = []
    roster_so_far = list(current_roster_players)
    for pick in my_future_picks:
        # players_available_before_pick only knows about picks recorded in
        # `trace` -- players excluded via drafted_players (not on
        # current_roster) never appear there at all, since they were
        # filtered out of candidates before the simulation started. Must
        # be excluded again here or they'd wrongly show up as "available".
        available = players_available_before_pick(pool, trace, pick["overall_pick"])
        available = [p for p in available if p["player_id"] not in drafted_player_ids]
        wanted = needed_positions(roster_so_far)
        wanted_candidates = [p for p in available if p["position"] in wanted]
        targets = _rank_targets_by_blended_score(wanted_candidates)[:targets_per_round]
        recommendations.append(
            {"round": pick["round"], "overall_pick": pick["overall_pick"], "targets": targets}
        )
        roster_so_far.append(pool_by_id[pick["player_id"]])

    return recommendations
