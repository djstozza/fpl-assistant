from unittest.mock import MagicMock

import pytest

from fpl_assistant.classic.optimize import (
    DEFAULT_BUDGET,
    DEFAULT_MAX_PER_CLUB,
    STARTING_XI_MAX,
    STARTING_XI_MIN,
    STARTING_XI_SIZE,
    get_classic_squad_recommendation,
)

PRE_SEASON_EVENTS = [
    {"id": 1, "is_current": False, "is_next": True, "finished": False},
]

POSITION_TYPES = {"GKP": 1, "DEF": 2, "MID": 3, "FWD": 4}


def element(id_, name, team, position, price, total_points, clean_sheets=None):
    # clean_sheets defaults to total_points // 10 -- GKP's projected_points
    # is still derived from clean_sheets (see valuation.py; only DEF was
    # reverted to raw points), so GKP test fixtures need a clean_sheets
    # value that varies consistently with total_points, or every GKP
    # candidate collapses to the same projection (no x-variance to fit
    # against) regardless of how different their intended points are.
    if clean_sheets is None:
        clean_sheets = total_points // 10
    return {
        "id": id_,
        "web_name": name,
        "team": team,
        "element_type": POSITION_TYPES[position],
        # now_cost is in tenths of £m in the real API (e.g. £5.0m -> 50);
        # get_player_valuations divides by 10 to get the display price.
        "now_cost": round(price * 10),
        "total_points": total_points,
        "clean_sheets": clean_sheets,
    }


def make_client(elements, teams=None):
    teams = teams or [{"id": i, "name": f"Club{i}"} for i in range(1, 30)]
    client = MagicMock()
    client.get_bootstrap_static.return_value = {
        "events": PRE_SEASON_EVENTS,
        "teams": teams,
        "elements": elements,
    }
    return client


def _forced_outfield(price=5.0, points=50):
    # Exactly the required count at DEF/MID/FWD (5/5/3), each on a unique
    # club/id range -- forces the solver's only real choice to be at GKP,
    # keeping tests focused on one behavior at a time.
    elements = []
    next_id = 1
    next_team = 1
    for position, count in [("DEF", 5), ("MID", 5), ("FWD", 3)]:
        for _ in range(count):
            elements.append(element(next_id, f"{position}{next_id}", next_team, position, price, points))
            next_id += 1
            next_team += 1
    return elements, next_id, next_team


def test_starting_xi_maximized_not_total_squad_bench_gkp_is_cheapest_not_second_best():
    # Regression for a real bug found live: an earlier version maximized
    # total 15-man points and bought two full-price goalkeepers. A bench
    # player's points don't count in real Classic FPL, so the solver
    # should prefer the *cheapest* legal bench GKP over a second good
    # (but non-starting) one, freeing budget rather than "wasting" it on
    # points that can never be scored.
    outfield, next_id, next_team = _forced_outfield()
    gkps = [
        element(next_id, "BestGKP", next_team, "GKP", 10.0, 200),
        element(next_id + 1, "SecondBestGKP", next_team + 1, "GKP", 9.0, 150),
        element(next_id + 2, "FodderGKP", next_team + 2, "GKP", 4.0, 5),
    ]
    client = make_client(outfield + gkps)

    # Forced outfield costs 5*5.0 + 5*5.0 + 3*5.0 = 65.0. Leaves 14.5 for
    # GKP: BestGKP+FodderGKP = 14.0 fits; BestGKP+SecondBestGKP = 19.0
    # does not -- budget is deliberately tight enough that picking the
    # decoy is infeasible, not just suboptimal.
    result = get_classic_squad_recommendation(budget=79.5, client=client)

    gkp_squad = {p["name"]: p for p in result["squad"] if p["position"] == "GKP"}
    assert set(gkp_squad.keys()) == {"BestGKP", "FodderGKP"}
    assert gkp_squad["BestGKP"]["is_starting"] is True
    assert gkp_squad["FodderGKP"]["is_starting"] is False


def test_respects_budget_constraint():
    outfield, next_id, next_team = _forced_outfield()
    gkps = [
        element(next_id, "G1", next_team, "GKP", 6.0, 100),
        element(next_id + 1, "G2", next_team + 1, "GKP", 4.0, 20),
    ]
    client = make_client(outfield + gkps)

    result = get_classic_squad_recommendation(budget=90.0, client=client)

    assert result["total_cost"] <= 90.0


def test_squad_has_exact_position_counts():
    outfield, next_id, next_team = _forced_outfield()
    gkps = [
        element(next_id, "G1", next_team, "GKP", 6.0, 100),
        element(next_id + 1, "G2", next_team + 1, "GKP", 4.0, 20),
    ]
    client = make_client(outfield + gkps)

    result = get_classic_squad_recommendation(client=client)

    counts = {"GKP": 0, "DEF": 0, "MID": 0, "FWD": 0}
    for p in result["squad"]:
        counts[p["position"]] += 1
    assert counts == {"GKP": 2, "DEF": 5, "MID": 5, "FWD": 3}


def test_starting_xi_is_legal_formation():
    outfield, next_id, next_team = _forced_outfield()
    gkps = [
        element(next_id, "G1", next_team, "GKP", 6.0, 100),
        element(next_id + 1, "G2", next_team + 1, "GKP", 4.0, 20),
    ]
    client = make_client(outfield + gkps)

    result = get_classic_squad_recommendation(client=client)

    starters = [p for p in result["squad"] if p["is_starting"]]
    assert len(starters) == STARTING_XI_SIZE
    counts = {"GKP": 0, "DEF": 0, "MID": 0, "FWD": 0}
    for p in starters:
        counts[p["position"]] += 1
    for position, count in counts.items():
        assert STARTING_XI_MIN[position] <= count <= STARTING_XI_MAX[position]


def test_max_per_club_enforced():
    # 4 DEF from the same club, all cheap and high-projection -- without
    # the club cap the solver would happily take all 4; max_per_club=3
    # must keep at least one of them out. Two more from other clubs make
    # a legal 5-DEF squad still reachable within the cap.
    elements = [
        element(1, "DEF_A", 1, "DEF", 4.5, 150),
        element(2, "DEF_B", 1, "DEF", 4.5, 150),
        element(3, "DEF_C", 1, "DEF", 4.5, 150),
        element(4, "DEF_D", 1, "DEF", 4.5, 150),
        element(5, "DEF_E", 2, "DEF", 4.5, 50),
        element(6, "DEF_F", 3, "DEF", 4.5, 50),
    ]
    outfield_rest = []
    next_id = 7
    next_team = 4
    for position, count in [("MID", 5), ("FWD", 3)]:
        for _ in range(count):
            outfield_rest.append(element(next_id, f"{position}{next_id}", next_team, position, 5.0, 50))
            next_id += 1
            next_team += 1
    gkps = [
        element(next_id, "G1", next_team, "GKP", 6.0, 100),
        element(next_id + 1, "G2", next_team + 1, "GKP", 4.0, 20),
    ]
    client = make_client(elements + outfield_rest + gkps)

    result = get_classic_squad_recommendation(max_per_club=3, client=client)

    club_1_count = sum(1 for p in result["squad"] if p["team"] == "Club1")
    assert club_1_count <= 3


def test_debutant_players_are_eligible():
    # Only 4 established DEF -- the 5th required slot can only be filled
    # by a debutant (total_points=0, no PL history), proving high-variance
    # players aren't silently excluded from the optimizer's candidate pool.
    elements = [
        element(1, "DEF_A", 1, "DEF", 5.0, 100),
        element(2, "DEF_B", 2, "DEF", 5.0, 100),
        element(3, "DEF_C", 3, "DEF", 5.0, 100),
        element(4, "DEF_D", 4, "DEF", 5.0, 100),
        element(5, "DebutantDEF", 5, "DEF", 5.0, 0),
    ]
    outfield_rest = []
    next_id = 6
    next_team = 6
    for position, count in [("MID", 5), ("FWD", 3)]:
        for _ in range(count):
            outfield_rest.append(element(next_id, f"{position}{next_id}", next_team, position, 5.0, 50))
            next_id += 1
            next_team += 1
    gkps = [
        element(next_id, "G1", next_team, "GKP", 6.0, 100),
        element(next_id + 1, "G2", next_team + 1, "GKP", 4.0, 20),
    ]
    client = make_client(elements + outfield_rest + gkps)

    result = get_classic_squad_recommendation(client=client)

    by_name = {p["name"]: p for p in result["squad"]}
    assert "DebutantDEF" in by_name
    assert by_name["DebutantDEF"]["high_variance"] is True


def test_infeasible_budget_raises_value_error():
    outfield, next_id, next_team = _forced_outfield()
    gkps = [
        element(next_id, "G1", next_team, "GKP", 6.0, 100),
        element(next_id + 1, "G2", next_team + 1, "GKP", 4.0, 20),
    ]
    client = make_client(outfield + gkps)

    with pytest.raises(ValueError, match="No legal 15-man squad fits"):
        get_classic_squad_recommendation(budget=1.0, client=client)


def test_default_budget_and_max_per_club_used_when_not_specified():
    outfield, next_id, next_team = _forced_outfield()
    gkps = [
        element(next_id, "G1", next_team, "GKP", 6.0, 100),
        element(next_id + 1, "G2", next_team + 1, "GKP", 4.0, 20),
    ]
    client = make_client(outfield + gkps)

    result = get_classic_squad_recommendation(client=client)

    assert result["budget"] == DEFAULT_BUDGET
    assert result["max_per_club"] == DEFAULT_MAX_PER_CLUB


def test_must_include_forces_a_suboptimal_player_into_the_squad():
    # WorstFWD is a clearly worse pick than the other two FWD candidates
    # (lower points, same price) -- without must_include the optimizer
    # would never choose it.
    outfield = []
    next_id = 1
    next_team = 1
    for position, count in [("DEF", 5), ("MID", 5)]:
        for _ in range(count):
            outfield.append(element(next_id, f"{position}{next_id}", next_team, position, 5.0, 50))
            next_id += 1
            next_team += 1
    fwds = [
        element(next_id, "BestFWD", next_team, "FWD", 6.0, 150),
        element(next_id + 1, "SecondFWD", next_team + 1, "FWD", 6.0, 140),
        element(next_id + 2, "WorstFWD", next_team + 2, "FWD", 6.0, 10),
    ]
    gkps = [
        element(next_id + 3, "G1", next_team + 3, "GKP", 6.0, 100),
        element(next_id + 4, "G2", next_team + 4, "GKP", 4.0, 20),
    ]
    client = make_client(outfield + fwds + gkps)
    worst_fwd_id = next_id + 2

    result = get_classic_squad_recommendation(must_include=[worst_fwd_id], client=client)

    names = {p["name"] for p in result["squad"]}
    assert "WorstFWD" in names


def test_must_include_does_not_force_starting_xi():
    # A locked-in player still competes normally for a starting spot --
    # must_include guarantees squad membership, not automatic selection.
    outfield, next_id, next_team = _forced_outfield()
    gkps = [
        element(next_id, "BestGKP", next_team, "GKP", 6.0, 100),
        element(next_id + 1, "WorstGKP", next_team + 1, "GKP", 4.0, 5),
    ]
    client = make_client(outfield + gkps)
    worst_gkp_id = next_id + 1

    result = get_classic_squad_recommendation(must_include=[worst_gkp_id], client=client)

    by_name = {p["name"]: p for p in result["squad"]}
    assert by_name["WorstGKP"]["is_starting"] is False
    assert by_name["BestGKP"]["is_starting"] is True


def test_must_include_accepts_multiple_players():
    outfield, next_id, next_team = _forced_outfield()
    gkps = [
        element(next_id, "G1", next_team, "GKP", 6.0, 100),
        element(next_id + 1, "G2", next_team + 1, "GKP", 4.0, 20),
    ]
    client = make_client(outfield + gkps)

    result = get_classic_squad_recommendation(must_include=[next_id, next_id + 1], client=client)

    names = {p["name"] for p in result["squad"]}
    assert {"G1", "G2"} <= names


def test_must_include_raises_on_unknown_player_id():
    outfield, next_id, next_team = _forced_outfield()
    gkps = [
        element(next_id, "G1", next_team, "GKP", 6.0, 100),
        element(next_id + 1, "G2", next_team + 1, "GKP", 4.0, 20),
    ]
    client = make_client(outfield + gkps)

    with pytest.raises(ValueError, match="unknown or ineligible player_id"):
        get_classic_squad_recommendation(must_include=[999999], client=client)


def test_must_include_raises_when_too_many_players_at_one_position():
    outfield, next_id, next_team = _forced_outfield()
    gkps = [
        element(next_id, "G1", next_team, "GKP", 6.0, 100),
        element(next_id + 1, "G2", next_team + 1, "GKP", 4.0, 20),
        element(next_id + 2, "G3", next_team + 2, "GKP", 4.5, 30),
    ]
    client = make_client(outfield + gkps)

    with pytest.raises(ValueError, match="only has 2 GKP slots"):
        get_classic_squad_recommendation(
            must_include=[next_id, next_id + 1, next_id + 2], client=client
        )


def test_must_include_raises_when_too_many_players_from_one_club():
    outfield, next_id, next_team = _forced_outfield()
    gkps = [
        element(next_id, "G1", next_team, "GKP", 6.0, 100),
        element(next_id + 1, "G2", next_team + 1, "GKP", 4.0, 20),
    ]
    # 4 players from the same club (a team ID not already used above),
    # exceeding the default max_per_club=3.
    same_club_team_id = 20
    same_club_players = [
        element(next_id + 2, "C1", same_club_team_id, "MID", 5.0, 50),
        element(next_id + 3, "C2", same_club_team_id, "MID", 5.0, 50),
        element(next_id + 4, "C3", same_club_team_id, "MID", 5.0, 50),
        element(next_id + 5, "C4", same_club_team_id, "MID", 5.0, 50),
    ]
    client = make_client(outfield + gkps + same_club_players)

    with pytest.raises(ValueError, match="max_per_club=3"):
        get_classic_squad_recommendation(
            must_include=[next_id + 2, next_id + 3, next_id + 4, next_id + 5], client=client
        )


