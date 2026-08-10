import random

import pytest

from fpl_assistant.draft.constraints import SQUAD_SLOTS
from fpl_assistant.draft.simulate import (
    pick_number_for_round,
    players_available_before_pick,
    simulate_draft,
)


def player(player_id, name, position, team, vor):
    return {"player_id": player_id, "name": name, "position": position, "team": team, "vor": vor}


def build_abundant_pool(league_size: int) -> list[dict]:
    """Enough players per position, each on a distinct club, that a full
    `league_size`-team, 15-round draft can complete without ever hitting
    the club cap or running out of legal candidates.
    """
    pool = []
    player_id = 1
    for position, slots in SQUAD_SLOTS.items():
        needed = league_size * slots + 10  # small buffer
        for i in range(needed):
            pool.append(player(player_id, f"{position}{i}", position, f"{position}Club{i}", 100 - i))
            player_id += 1
    return pool


def build_dominant_club_pool(league_size: int, dominant_club: str = "Arsenal") -> list[dict]:
    """Every position has `dominant_club` holding the top-VOR slots, plus
    plenty of distinct-club filler beneath -- stresses the max_per_club
    rule under a full simulation, not just at the unit level.
    """
    pool = []
    player_id = 1
    for position, slots in SQUAD_SLOTS.items():
        for i in range(8):  # more dominant-club players than any cap allows
            pool.append(player(player_id, f"{position}Dom{i}", position, dominant_club, 200 - i))
            player_id += 1
        needed = league_size * slots + 10
        for i in range(needed):
            pool.append(player(player_id, f"{position}Fill{i}", position, f"{position}Club{i}", 100 - i))
            player_id += 1
    return pool


# -- pick_number_for_round ------------------------------------------------


def test_pick_number_for_round_1_matches_seed_position():
    assert pick_number_for_round(seed_position=3, round_number=1, league_size=8) == 3


def test_pick_number_for_round_2_reverses_order():
    # Snake: round 2 goes N..1, so seed 1 picks last (position N) and seed N
    # picks first (position 1).
    assert pick_number_for_round(seed_position=1, round_number=2, league_size=8) == 16
    assert pick_number_for_round(seed_position=8, round_number=2, league_size=8) == 9


def test_pick_number_for_round_3_matches_round_1_pattern():
    assert pick_number_for_round(seed_position=3, round_number=3, league_size=8) == 19


def test_pick_number_for_round_rejects_seed_position_out_of_range():
    with pytest.raises(ValueError, match="seed_position"):
        pick_number_for_round(seed_position=0, round_number=1, league_size=8)
    with pytest.raises(ValueError, match="seed_position"):
        pick_number_for_round(seed_position=9, round_number=1, league_size=8)


def test_pick_number_for_round_rejects_non_positive_round():
    with pytest.raises(ValueError, match="round_number"):
        pick_number_for_round(seed_position=1, round_number=0, league_size=8)


# -- simulate_draft: structural correctness --------------------------------


def test_simulate_draft_produces_league_size_times_rounds_picks():
    pool = build_abundant_pool(league_size=4)

    trace = simulate_draft(pool, league_size=4, rounds=15, rng=random.Random(1))

    assert len(trace) == 4 * 15


def test_simulate_draft_never_drafts_the_same_player_twice():
    pool = build_abundant_pool(league_size=6)

    trace = simulate_draft(pool, league_size=6, rounds=15, rng=random.Random(2))

    player_ids = [p["player_id"] for p in trace]
    assert len(player_ids) == len(set(player_ids))


def test_simulate_draft_respects_positional_slots():
    pool = build_abundant_pool(league_size=4)

    trace = simulate_draft(pool, league_size=4, rounds=15, rng=random.Random(3))

    rosters: dict[int, list[dict]] = {i: [] for i in range(1, 5)}
    for pick in trace:
        rosters[pick["team_index"]].append(pick)

    for roster in rosters.values():
        counts = {"GKP": 0, "DEF": 0, "MID": 0, "FWD": 0}
        for pick in roster:
            counts[pick["position"]] += 1
        assert counts == SQUAD_SLOTS


def test_simulate_draft_respects_max_per_club():
    pool = build_dominant_club_pool(league_size=4)

    trace = simulate_draft(pool, league_size=4, rounds=15, max_per_club=3, rng=random.Random(4))

    club_by_player = {p["player_id"]: p["team"] for p in pool}
    rosters: dict[int, list[str]] = {i: [] for i in range(1, 5)}
    for pick in trace:
        rosters[pick["team_index"]].append(club_by_player[pick["player_id"]])

    for clubs in rosters.values():
        assert clubs.count("Arsenal") <= 3


def test_simulate_draft_respects_configurable_max_per_club():
    pool = build_dominant_club_pool(league_size=4)

    trace = simulate_draft(pool, league_size=4, rounds=15, max_per_club=1, rng=random.Random(5))

    club_by_player = {p["player_id"]: p["team"] for p in pool}
    rosters: dict[int, list[str]] = {i: [] for i in range(1, 5)}
    for pick in trace:
        rosters[pick["team_index"]].append(club_by_player[pick["player_id"]])

    for clubs in rosters.values():
        assert clubs.count("Arsenal") <= 1


# -- simulate_draft: pick-selection behavior -------------------------------


def test_simulate_draft_top_k_1_is_deterministic_greedy_by_vor():
    pool = build_abundant_pool(league_size=2)

    trace_a = simulate_draft(pool, league_size=2, rounds=3, top_k=1)
    trace_b = simulate_draft(pool, league_size=2, rounds=3, top_k=1)

    # No rng seed needed: top_k=1 leaves rng.choice nothing to randomize
    # over, so both runs must be identical.
    assert trace_a == trace_b


def test_simulate_draft_seeded_rng_is_reproducible():
    pool = build_abundant_pool(league_size=3)

    trace_a = simulate_draft(pool, league_size=3, rounds=5, rng=random.Random(42))
    trace_b = simulate_draft(pool, league_size=3, rounds=5, rng=random.Random(42))

    assert trace_a == trace_b


def test_simulate_draft_handles_small_pool_without_crashing():
    # Only 1 GKP available total, but 2 teams each need 2 -- some picks
    # simply can't happen. Must degrade gracefully, not raise.
    pool = [player(1, "OnlyGKP", "GKP", "Arsenal", 100)]

    trace = simulate_draft(pool, league_size=2, rounds=1, top_k=5, rng=random.Random(6))

    assert len(trace) == 1  # only one legal GKP pick was possible at all


def test_simulate_draft_empty_pool_returns_empty_trace():
    assert simulate_draft([], league_size=2, rounds=1) == []


# -- simulate_draft: input validation ---------------------------------------


def test_simulate_draft_rejects_non_positive_league_size():
    with pytest.raises(ValueError, match="league_size"):
        simulate_draft([], league_size=0, rounds=1)


def test_simulate_draft_rejects_rounds_out_of_range():
    with pytest.raises(ValueError, match="rounds"):
        simulate_draft([], league_size=2, rounds=0)
    with pytest.raises(ValueError, match="rounds"):
        simulate_draft([], league_size=2, rounds=16)


def test_simulate_draft_rejects_top_k_less_than_one():
    with pytest.raises(ValueError, match="top_k"):
        simulate_draft([], league_size=2, rounds=1, top_k=0)


# -- players_available_before_pick ------------------------------------------


def test_players_available_before_pick_1_returns_full_pool():
    pool = [player(1, "A", "GKP", "Arsenal", 10), player(2, "B", "GKP", "Chelsea", 5)]

    result = players_available_before_pick(pool, trace=[], overall_pick=1)

    assert result == pool


def test_players_available_before_pick_excludes_earlier_picks_only():
    pool = [
        player(1, "A", "GKP", "Arsenal", 10),
        player(2, "B", "GKP", "Chelsea", 5),
        player(3, "C", "GKP", "Everton", 1),
    ]
    trace = [
        {"overall_pick": 1, "player_id": 1},
        {"overall_pick": 2, "player_id": 2},
        {"overall_pick": 3, "player_id": 3},
    ]

    # Right before pick 3: pick 1 and 2 have happened, pick 3 itself hasn't
    # been "consumed" from the caller's point of view yet.
    result = players_available_before_pick(pool, trace, overall_pick=3)

    assert [p["player_id"] for p in result] == [3]


def test_players_available_before_pick_preserves_pool_order():
    pool = [
        player(3, "C", "GKP", "Everton", 1),
        player(1, "A", "GKP", "Arsenal", 10),
        player(2, "B", "GKP", "Chelsea", 5),
    ]

    result = players_available_before_pick(pool, trace=[], overall_pick=1)

    assert [p["player_id"] for p in result] == [3, 1, 2]
