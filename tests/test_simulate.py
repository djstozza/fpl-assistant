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

    # No rng seed needed: top_k=1 leaves _weighted_pick's candidate slice
    # with a single element, so both runs must be identical regardless of
    # weighting.
    assert trace_a == trace_b


def test_simulate_draft_seeded_rng_is_reproducible():
    pool = build_abundant_pool(league_size=3)

    trace_a = simulate_draft(pool, league_size=3, rounds=5, rng=random.Random(42))
    trace_b = simulate_draft(pool, league_size=3, rounds=5, rng=random.Random(42))

    assert trace_a == trace_b


def test_simulate_draft_runaway_leader_is_picked_almost_every_time():
    # Regression for the uniform-among-top-K bug: a candidate with a huge
    # VOR lead over the rest of the pool should be picked essentially
    # every time it's the first pick of a draft, not ~20% of the time
    # just because it happened to be "one of the top 5" -- verified live
    # this was leaving a real runaway #1 (Haaland, VOR 203 vs a 145
    # runner-up) still available at pick 5 in ~40% of simulated drafts.
    pool = build_abundant_pool(league_size=2)
    runaway = dict(pool[0])
    runaway["vor"] = 1000  # miles ahead of everyone else in the pool
    pool[0] = runaway

    picked_first = 0
    trials = 200
    for seed in range(trials):
        trace = simulate_draft(pool, league_size=2, rounds=1, rng=random.Random(seed))
        if trace[0]["player_id"] == runaway["player_id"]:
            picked_first += 1

    assert picked_first / trials > 0.95


def test_simulate_draft_closely_bunched_candidates_stay_genuinely_mixed():
    # The flip side: candidates within a small VOR margin of each other
    # should still show real variation across trials, not collapse to
    # deterministically picking whichever one is ranked marginally higher.
    pool = build_abundant_pool(league_size=2)
    gkps = [p for p in pool if p["position"] == "GKP"]
    # Make the top 3 GKP candidates nearly tied in VOR (100, 99.5, 99).
    for i, p in enumerate(gkps[:3]):
        p["vor"] = 100 - i * 0.5

    picked_ids = set()
    for seed in range(50):
        # position_penalties={} isolates the softmax tie-breaking behavior
        # this test is actually about -- the default GKP penalty would
        # correctly suppress GKP picks in round 1 entirely now, which is
        # a separate concern (see test_simulate_draft_goalkeepers_are_deprioritized).
        trace = simulate_draft(
            pool, league_size=2, rounds=1, position_penalties={}, rng=random.Random(seed)
        )
        gkp_pick = next((p for p in trace if p["position"] == "GKP"), None)
        if gkp_pick:
            picked_ids.add(gkp_pick["player_id"])

    assert len(picked_ids) > 1


def test_weighted_pick_falls_back_to_uniform_when_all_candidates_are_high_variance():
    from fpl_assistant.draft.simulate import _weighted_pick

    candidates = [player(1, "A", "GKP", "Arsenal", None), player(2, "B", "GKP", "Chelsea", None)]

    picked_ids = {
        _weighted_pick(
            random.Random(seed), candidates, top_k=5, temperature=15.0, position_penalties={}
        )["player_id"]
        for seed in range(30)
    }

    # With no VOR signal at all, both must remain reachable -- confirms
    # this doesn't silently always pick the first one in the list.
    assert picked_ids == {1, 2}


def test_weighted_pick_favors_high_draft_rank_over_slightly_better_raw_vor():
    # Same "hidden gem" pattern as get_draft_recommendation's target-list
    # blend (see test_vor.py's test_blended_percentile_surfaces_hidden_gem)
    # -- verifies the simulation's own pick selection, not just the
    # target list shown to the user, now accounts for draft_rank. Without
    # this, a mock 8-team board had Saka fall to round 4 despite FPL's
    # own draft_rank of 3, since simulate_draft only ever saw raw VOR.
    from fpl_assistant.draft.simulate import _weighted_pick

    candidates = [
        player(1, "A", "MID", "ClubA", 100),
        player(2, "B", "MID", "ClubB", 90),
        player(3, "HiddenGem", "MID", "ClubC", 80),
        player(4, "D", "MID", "ClubD", 70),
        player(5, "E", "MID", "ClubE", 60),
    ]
    candidates[0]["draft_rank"] = 100
    candidates[1]["draft_rank"] = 90
    candidates[2]["draft_rank"] = 1
    candidates[3]["draft_rank"] = 80
    candidates[4]["draft_rank"] = 70

    trials = 500
    picked = [
        _weighted_pick(
            random.Random(seed), candidates, top_k=5, temperature=15.0, position_penalties={}
        )["player_id"]
        for seed in range(trials)
    ]

    # Expected P(HiddenGem) ~= 32.7% (blended_effective_vor gives it 90,
    # everyone else 80, softmax at temperature=15) -- comfortably above
    # both a uniform 20% and any single rival's share.
    from collections import Counter

    counts = Counter(picked)
    assert counts[3] / trials > 0.25
    assert counts[3] == max(counts.values())


def test_simulate_draft_rejects_non_positive_temperature():
    with pytest.raises(ValueError, match="temperature"):
        simulate_draft([], league_size=2, rounds=1, temperature=0)
    with pytest.raises(ValueError, match="temperature"):
        simulate_draft([], league_size=2, rounds=1, temperature=-5)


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


# -- simulate_draft: position_penalties (goalkeeper draft-timing realism) --


def test_position_penalty_is_applied_before_top_k_selection_not_just_within_it():
    # Regression for the real bug found while calibrating this: applying
    # a penalty only to weighting *within* an already-raw-VOR-sliced top_k
    # doesn't help if the slice itself ends up entirely GKP (goalkeeper
    # VOR clusters high enough in the raw pool for that to happen). The
    # penalty must shrink the *candidate slice* itself, computed on
    # effective VOR, not just bias the weighting after slicing by raw VOR.
    pool = [
        player(1, "GK1", "GKP", "Arsenal", 100),
        player(2, "GK2", "GKP", "Chelsea", 99),
        player(3, "GK3", "GKP", "Everton", 98),
        player(4, "GK4", "GKP", "Spurs", 97),
        player(5, "GK5", "GKP", "Wolves", 96),
        # A DEF with lower *raw* VOR than every GKP above, but higher
        # *effective* VOR once a -60 GKP penalty is applied (100-60=40).
        player(6, "DEF1", "DEF", "Brighton", 50),
    ]

    # Explicit penalty here, not DEFAULT_POSITION_VOR_PENALTY -- this test
    # is about the top_k-on-effective-vor mechanism working at all, which
    # shouldn't be coupled to whatever the current calibrated default
    # happens to be (that's covered separately, see
    # test_simulate_draft_goalkeepers_never_picked_in_round_1_with_default_penalty).
    trace = simulate_draft(
        pool,
        league_size=1,
        rounds=1,
        top_k=5,
        position_penalties={"GKP": -60.0, "DEF": 0.0, "MID": 0.0, "FWD": 0.0},
        rng=random.Random(1),
    )

    # With no penalty (position_penalties={}), the raw-VOR top-5 slice
    # would be entirely GK1..GK5 and DEF1 could never be picked at all --
    # confirms the penalty actually widens the slice to include it.
    assert trace[0]["name"] == "DEF1"


def test_position_penalty_none_reproduces_the_original_top_k_by_raw_vor():
    pool = [
        player(1, "GK1", "GKP", "Arsenal", 100),
        player(2, "GK2", "GKP", "Chelsea", 99),
        player(3, "GK3", "GKP", "Everton", 98),
        player(4, "GK4", "GKP", "Spurs", 97),
        player(5, "GK5", "GKP", "Wolves", 96),
        player(6, "DEF1", "DEF", "Brighton", 50),
    ]

    trace = simulate_draft(
        pool, league_size=1, rounds=1, top_k=5, position_penalties={}, rng=random.Random(1)
    )

    # Without a penalty, DEF1's raw VOR (50) is well outside the top-5 by
    # raw VOR (all GKP, 96-100), so it can never be the pick.
    assert trace[0]["name"] != "DEF1"


def test_simulate_draft_goalkeepers_never_picked_before_round_3_with_default_penalty():
    # Regression for a real calibration bug: an earlier pass of this test
    # only checked round 1, and the penalty in place at the time (-30)
    # actually still leaked into round 2 -- missed because the sourced
    # guidance's real constraint is "round 3 is the earliest sensible
    # pick", not "never round 1". Checking both rounds this time.
    pool = build_abundant_pool(league_size=10)
    # Give the top few GKP a raw VOR proportioned like the real live pool
    # relative to build_abundant_pool's outfield max (100): live top GKP
    # VOR (~155) sits at roughly 0.8x live top overall VOR (~194), so 80
    # mirrors that same relative gap here rather than reusing an absolute
    # number tuned to a different valuation formula/penalty than what's
    # under test.
    gkps = [p for p in pool if p["position"] == "GKP"]
    for i, p in enumerate(gkps[:5]):
        p["vor"] = 80 - i * 5

    for seed in range(30):
        trace = simulate_draft(pool, league_size=10, rounds=2, rng=random.Random(seed))
        early_positions = {p["position"] for p in trace if p["round"] <= 2}
        assert "GKP" not in early_positions


def test_simulate_draft_position_penalties_empty_dict_disables_deprioritization():
    pool = build_abundant_pool(league_size=10)
    gkps = [p for p in pool if p["position"] == "GKP"]
    for i, p in enumerate(gkps[:5]):
        p["vor"] = 142 - i * 5

    # With the same realistic-GKP-VOR pool as above but penalties
    # disabled, goalkeepers should show up in round 1 instead of being
    # absent from it entirely.
    found_gkp_round1 = False
    for seed in range(30):
        trace = simulate_draft(
            pool, league_size=10, rounds=1, position_penalties={}, rng=random.Random(seed)
        )
        if any(p["position"] == "GKP" for p in trace):
            found_gkp_round1 = True
            break

    assert found_gkp_round1


# -- simulate_draft: resuming mid-draft (initial_rosters/start_round) ------


def test_simulate_draft_start_round_offsets_overall_pick_numbering():
    pool = build_abundant_pool(league_size=4)

    # Resuming at round 3 in a 4-team league: 2 full rounds (8 picks)
    # already happened, so the first new pick must be overall_pick 9.
    trace = simulate_draft(pool, league_size=4, rounds=15, start_round=3, rng=random.Random(1))

    assert trace[0]["overall_pick"] == 9
    assert trace[0]["round"] == 3
    assert len(trace) == 4 * 13  # rounds 3..15 inclusive


def test_simulate_draft_initial_rosters_seed_is_never_redrafted():
    pool = build_abundant_pool(league_size=2)
    seeded_player = pool[0]

    trace = simulate_draft(
        pool,
        league_size=2,
        rounds=15,
        start_round=2,
        initial_rosters={1: [seeded_player]},
        rng=random.Random(2),
    )

    drafted_ids = {p["player_id"] for p in trace}
    assert seeded_player["player_id"] not in drafted_ids


def test_simulate_draft_initial_rosters_counts_toward_positional_slots():
    # Team 1 already has both GKP slots filled via initial_rosters -- it
    # must never be given a 3rd GKP by the simulation.
    pool = build_abundant_pool(league_size=2)
    gkps = [p for p in pool if p["position"] == "GKP"]

    trace = simulate_draft(
        pool,
        league_size=2,
        rounds=15,
        start_round=2,
        initial_rosters={1: gkps[:2]},
        rng=random.Random(3),
    )

    team1_gkp_picks = [p for p in trace if p["team_index"] == 1 and p["position"] == "GKP"]
    assert team1_gkp_picks == []


def test_simulate_draft_drafted_player_ids_excludes_players_with_no_roster_owner():
    # A player excluded via drafted_player_ids alone (not attached to any
    # initial_rosters entry) must still never be drafted by anyone -- this
    # models "someone else already took this player" without needing to
    # know which team took them.
    pool = build_abundant_pool(league_size=2)
    already_gone = pool[0]

    trace = simulate_draft(
        pool,
        league_size=2,
        rounds=15,
        drafted_player_ids={already_gone["player_id"]},
        rng=random.Random(4),
    )

    drafted_ids = {p["player_id"] for p in trace}
    assert already_gone["player_id"] not in drafted_ids


def test_simulate_draft_rejects_start_round_greater_than_rounds():
    with pytest.raises(ValueError, match="start_round"):
        simulate_draft([], league_size=2, rounds=5, start_round=6)


def test_simulate_draft_rejects_start_round_less_than_one():
    with pytest.raises(ValueError, match="start_round"):
        simulate_draft([], league_size=2, rounds=5, start_round=0)


def test_simulate_draft_rejects_initial_rosters_team_index_out_of_range():
    with pytest.raises(ValueError, match="initial_rosters"):
        simulate_draft([], league_size=4, rounds=1, initial_rosters={5: []})

    with pytest.raises(ValueError, match="initial_rosters"):
        simulate_draft([], league_size=4, rounds=1, initial_rosters={0: []})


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
