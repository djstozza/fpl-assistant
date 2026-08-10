"""Snake-draft simulation (ARCHITECTURE.md section 5, step 3).

Every team (including "you") is picked for identically here -- among the
top `top_k` VOR-ranked legal candidates for that team's roster so far,
weighted by a softmax over VOR (see _weighted_pick) rather than picked
uniformly at random, modeling "roughly by VOR ranking plus some
randomness to model human unpredictability" per the architecture doc.
Which picks are "yours" is a property of *interpreting* the resulting
trace (see pick_number_for_round / players_available_before_pick), not
something the simulation logic itself needs to special-case.

Requires `player_pool` to already be VOR-sorted descending (as returned by
fpl_assistant.draft.vor.get_valuations_with_vor) -- filtering preserves
input order rather than re-sorting on every pick, since re-sorting a
~570-player pool on every one of ~150 picks would be pure waste.
"""

import math
import random

from fpl_assistant.draft.constraints import DEFAULT_MAX_PER_CLUB, SQUAD_SIZE, filter_available

DEFAULT_TOP_K = 5
DEFAULT_TEMPERATURE = 15.0


def _weighted_pick(rng: random.Random, candidates: list[dict], temperature: float) -> dict:
    """Pick one candidate with probability proportional to
    exp(vor / temperature) (softmax over VOR, numerically stabilized by
    subtracting the max before exponentiating).

    Uniform-random-among-top-K couldn't distinguish "a runaway #1 with a
    huge VOR lead" from "several closely-bunched options" -- verified
    live that it left Haaland (VOR 203, nearest rival 145) still
    available at pick 5 in ~40% of simulated drafts, which isn't
    realistic; a lead that size should make him a near-certain first
    pick. Softmax fixes that: a big VOR gap concentrates probability on
    the leader, while a small gap between candidates stays close to a
    genuine coin flip.

    High-variance candidates (vor=None) get zero weight; if every
    candidate in the slice is high-variance, falls back to a uniform
    choice among them since there's no VOR signal to weight by at all.
    """
    numeric_vors = [c["vor"] for c in candidates if c["vor"] is not None]
    if not numeric_vors:
        return rng.choice(candidates)

    max_vor = max(numeric_vors)
    weights = [
        math.exp((c["vor"] - max_vor) / temperature) if c["vor"] is not None else 0.0
        for c in candidates
    ]
    return rng.choices(candidates, weights=weights, k=1)[0]


def pick_number_for_round(seed_position: int, round_number: int, league_size: int) -> int:
    """1-indexed overall pick number for `seed_position` in `round_number`
    (both 1-indexed), accounting for snake order (direction reverses each
    round: 1..N, N..1, 1..N, ...).
    """
    if not (1 <= seed_position <= league_size):
        raise ValueError(f"seed_position must be between 1 and {league_size}, got {seed_position}")
    if round_number < 1:
        raise ValueError(f"round_number must be positive, got {round_number}")

    if round_number % 2 == 1:
        position_in_round = seed_position
    else:
        position_in_round = league_size - seed_position + 1
    return (round_number - 1) * league_size + position_in_round


def simulate_draft(
    player_pool: list[dict],
    league_size: int,
    max_per_club: int = DEFAULT_MAX_PER_CLUB,
    rounds: int = SQUAD_SIZE,
    top_k: int = DEFAULT_TOP_K,
    temperature: float = DEFAULT_TEMPERATURE,
    rng: random.Random | None = None,
    initial_rosters: dict[int, list[dict]] | None = None,
    drafted_player_ids: set[int] | None = None,
    start_round: int = 1,
) -> list[dict]:
    """Simulate a snake draft from `start_round` through `rounds`. Returns
    one entry per completed pick, in draft order: {overall_pick, round,
    team_index (1-indexed), player_id, name, position, vor}.

    `initial_rosters` ({team_index: [player, ...]}) and `drafted_player_ids`
    let a caller resume mid-draft -- e.g. get_draft_recommendation seeds
    the seed_position team's real roster so far. Rounds before
    `start_round` are assumed already complete and reflected in that
    state; overall_pick numbering accounts for them without re-simulating.
    """
    if league_size <= 0:
        raise ValueError(f"league_size must be positive, got {league_size}")
    if not (1 <= rounds <= SQUAD_SIZE):
        raise ValueError(f"rounds must be between 1 and {SQUAD_SIZE}, got {rounds}")
    if top_k < 1:
        raise ValueError(f"top_k must be at least 1, got {top_k}")
    if temperature <= 0:
        raise ValueError(f"temperature must be positive, got {temperature}")
    if not (1 <= start_round <= rounds):
        raise ValueError(f"start_round must be between 1 and rounds ({rounds}), got {start_round}")
    for team_index in initial_rosters or {}:
        if not (1 <= team_index <= league_size):
            raise ValueError(
                f"initial_rosters team_index must be between 1 and {league_size}, got {team_index}"
            )

    rng = rng or random.Random()
    initial_rosters = initial_rosters or {}
    rosters: list[list[dict]] = [list(initial_rosters.get(i, [])) for i in range(1, league_size + 1)]
    drafted_player_ids = set(drafted_player_ids or set())
    for roster in rosters:
        drafted_player_ids.update(p["player_id"] for p in roster)
    trace: list[dict] = []

    overall_pick = (start_round - 1) * league_size
    for round_number in range(start_round, rounds + 1):
        order = range(1, league_size + 1) if round_number % 2 == 1 else range(league_size, 0, -1)
        for team_index in order:
            overall_pick += 1
            roster = rosters[team_index - 1]
            candidates = filter_available(player_pool, roster, drafted_player_ids, max_per_club)
            if not candidates:
                # Pool exhausted at every position this team still needs --
                # shouldn't happen against the real ~570-player pool within
                # 15 rounds, but a small/adversarial pool shouldn't crash.
                continue
            pick = _weighted_pick(rng, candidates[:top_k], temperature)
            roster.append(pick)
            drafted_player_ids.add(pick["player_id"])
            trace.append(
                {
                    "overall_pick": overall_pick,
                    "round": round_number,
                    "team_index": team_index,
                    "player_id": pick["player_id"],
                    "name": pick["name"],
                    "position": pick["position"],
                    "vor": pick["vor"],
                }
            )
    return trace


def players_available_before_pick(
    player_pool: list[dict], trace: list[dict], overall_pick: int
) -> list[dict]:
    """`player_pool` entries not yet drafted by any pick strictly before
    `overall_pick` in `trace`. Preserves player_pool's order.
    """
    drafted_ids = {p["player_id"] for p in trace if p["overall_pick"] < overall_pick}
    return [p for p in player_pool if p["player_id"] not in drafted_ids]
