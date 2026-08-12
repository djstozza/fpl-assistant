"""Snake-draft simulation (ARCHITECTURE.md section 5, step 3).

Every team (including "you") is picked for identically here -- among the
top `top_k` legal candidates by *effective* VOR (VOR blended with FPL's
own staff-curated draft_rank, plus a position-specific penalty, see
blended_effective_vor and DEFAULT_POSITION_VOR_PENALTY) for that team's
roster so far, weighted by a softmax over effective VOR (see
_weighted_pick) rather than picked uniformly at random, modeling
"roughly by VOR ranking plus some randomness to model human
unpredictability" per the architecture doc -- the draft_rank blend is
part of that "roughly", not a guarantee any specific player lands at
their exact draft_rank; softmax randomness still applies on top of it.
Which picks are "yours" is a property of *interpreting* the resulting
trace (see pick_number_for_round/players_available_before_pick), not
something the simulation logic itself needs to special-case.

Requires `player_pool` to already be VOR-sorted descending (as returned by
fpl_assistant.draft.vor.get_valuations_with_vor) -- not needed by pick
selection itself (_weighted_pick re-sorts candidates by effective VOR
every pick), but players_available_before_pick preserves whatever order
it's given, and get_draft_recommendation relies on that order to already
be VOR-sorted when it slices `[:targets_per_round]`.
"""

import math
import random

from fpl_assistant.draft.constraints import DEFAULT_MAX_PER_CLUB, SQUAD_SIZE, filter_available
from fpl_assistant.draft.vor import blended_effective_vor

DEFAULT_TOP_K = 5
DEFAULT_TEMPERATURE = 15.0

# Real drafters systematically deprioritize goalkeepers regardless of what
# VOR says -- confirmed against real FPL Draft strategy guidance
# (draftfantasy.com's 2026/27 goalkeeper draft guide), not just inferred:
# the earliest sensible pick is round 3, and only for the single best
# keeper if the elite outfield tier is already gone; the "main target
# when waiting" tier goes rounds 7-8. Core stated principle: "a top
# forward lost in Round 2 is much harder to replace than a goalkeeper
# lost in Round 3." This models that real market behavior in *simulated
# pick selection only* -- deliberately not a VOR adjustment, since VOR
# should stay an honest reflection of point-scarcity math for whoever's
# reading target lists; this is a separate fact about how opponents
# actually behave, which is what the simulation specifically exists to
# approximate.
#
# Expressed as a flat VOR-point penalty (subtracted before ranking and
# before the softmax comparison -- see _weighted_pick's top_k-on-effective
# -vor note), not a multiplier: a multiplicative discount got swamped
# whenever a keeper happened to be the locally-highest-*raw*-VOR candidate
# late in a round (goalkeeper VOR clusters high enough that 4 of the live
# global top-10 by raw VOR were goalkeepers when this was calibrated), so
# a small multiplier on an already-dominant option barely moved it.
#
# Re-calibrated (was -60) after valuation.py started deriving GKP/DEF
# projected_points from clean_sheets instead of raw points -- that shift
# raised GKP's underlying VOR enough that -60 stopped working at all:
# it either let keepers leak into round 1, or (once strong enough to stop
# that) shoved 90%+ of all keeper picks into rounds 13-15 with no middle
# ground in between, a sharp cliff rather than the smooth tradeoff this
# constant used to sit on. Found by Monte Carlo against live data (not
# picked to "feel right"), against the constraint that matters: the
# sourced guidance says round 3 is the earliest sensible pick, not round
# 1 -- so rounds 1 AND 2 both need to hit exactly 0/2000 across 100
# full-league trials, not just round 1.
#
# Re-calibrated again (was -38) after valuation.py reverted DEF from
# clean_sheets-derived projections back to raw points (a larger backtest
# sample showed that swap's edge over raw points didn't hold -- see
# valuation.py's module docstring): that lowered DEF's VOR baseline
# enough that -38 started leaking into round 2 again (14/2000). -40 is
# the new minimal penalty where rounds 1-2 both hit 0/2000 and round 3
# becomes the true earliest pick (183/2000) -- checked directly the same
# way as before, not assumed to still hold after an upstream valuation
# change.
DEFAULT_POSITION_VOR_PENALTY = {"GKP": -40.0, "DEF": 0.0, "MID": 0.0, "FWD": 0.0}


def _weighted_pick(
    rng: random.Random,
    candidates: list[dict],
    top_k: int,
    temperature: float,
    position_penalties: dict[str, float],
) -> dict:
    """Pick one candidate with probability proportional to
    exp(effective_vor / temperature) (softmax, numerically stabilized by
    subtracting the max before exponentiating), where effective_vor is
    blended_vor + position_penalties.get(position, 0), among the top_k
    candidates by *effective* blended_vor.

    blended_vor (see fpl_assistant.draft.vor.blended_effective_vor) folds
    FPL's own staff-curated draft_rank into the VOR figure used here, in
    the same VOR-points units as raw vor -- without this, a simulated
    draft (including every "opponent") picked purely by our own
    points-only VOR, which is exactly the model that undervalues players
    coming off an injury-disrupted season. Verified live: a mock 8-team
    board had Saka (VOR ~44, our model's ~23rd-best MID/FWD after his
    injury-shortened season) fall to round 4, pick #30 -- in the real
    draft this project was used for live, Saka went pick 3 overall.
    Degrades to raw vor exactly, unchanged, when draft_rank data isn't
    available for anyone in `candidates` (see blended_effective_vor's
    docstring for why that's an exact identity, not an approximation) --
    so this hasn't required re-deriving the calibration notes below,
    which were tuned against raw VOR-points gaps. Spot-checked against
    live data after adding the blend (200 trials, real ~600-player pool
    with real draft_rank): rounds 1-2 still hit 0/200 goalkeeper picks,
    matching the original calibration target -- not the full 2000-trial
    Monte Carlo re-run the original -40 value itself was tuned with,
    since the penalty wasn't changed, just an orthogonal signal added on
    top of the score it's subtracted from.

    top_k selection has to happen on effective_vor here, not on raw vor
    before this function is called -- a position_penalty only controls
    weighting *within* whatever slice it's given, and goalkeeper VOR
    clusters high enough in the raw pool (4 of the live global top-10 by
    raw VOR were goalkeepers when this was calibrated) that a raw-VOR top
    5 can end up *entirely* goalkeepers late in a round. No penalty
    magnitude fixes that if it's only applied after slicing -- verified
    empirically: increasing the penalty from -60 to -1000 didn't change
    the round-1 goalkeeper-pick count at all, because in those cases
    there was nothing else left in the raw-VOR slice to weight against.

    Uniform-random-among-top-K (the pre-existing bug this whole function
    replaced) couldn't distinguish "a runaway #1 with a huge VOR lead"
    from "several closely-bunched options" -- verified live that it left
    Haaland (VOR 203, nearest rival 145) still available at pick 5 in
    ~40% of simulated drafts. Softmax fixes that: a big gap concentrates
    probability on the leader, a small gap stays close to a coin flip.

    High-variance candidates (vor=None) aren't scored at all; if none of
    the candidates have a usable vor, falls back to a uniform choice
    among all of them since there's no signal to rank by.
    """
    usable = [c for c in candidates if c["vor"] is not None]
    if not usable:
        return rng.choice(candidates)

    blended_vor = blended_effective_vor(usable)
    scored = [
        (blended_vor[c["player_id"]] + position_penalties.get(c["position"], 0.0), c)
        for c in usable
    ]
    scored.sort(key=lambda pair: pair[0], reverse=True)
    top_slice = scored[:top_k]
    max_effective = top_slice[0][0]
    weights = [math.exp((effective - max_effective) / temperature) for effective, _ in top_slice]
    chosen_index = rng.choices(range(len(top_slice)), weights=weights, k=1)[0]
    return top_slice[chosen_index][1]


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
    position_penalties: dict[str, float] | None = None,
    rng: random.Random | None = None,
    initial_rosters: dict[int, list[dict]] | None = None,
    drafted_player_ids: set[int] | None = None,
    start_round: int = 1,
) -> list[dict]:
    """Simulate a snake draft from `start_round` through `rounds`. Returns
    one entry per completed pick, in draft order: {overall_pick, round,
    team_index (1-indexed), player_id, name, position, vor}.

    `position_penalties` shifts pick-selection probability per position
    (see DEFAULT_POSITION_VOR_PENALTY) -- defaults to modeling real
    drafters' goalkeeper aversion. Pass {} to disable and draft purely by
    VOR/temperature.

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
    position_penalties = (
        DEFAULT_POSITION_VOR_PENALTY if position_penalties is None else position_penalties
    )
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
            pick = _weighted_pick(rng, candidates, top_k, temperature, position_penalties)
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
