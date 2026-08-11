"""Classic FPL squad selection (ARCHITECTURE.md section 5b): a budget-
constrained optimization, not a mode switch on the draft engine. Draft has
no budget -- scarcity comes from other managers picking before you, solved
via VOR + snake simulation (see fpl_assistant/draft/). Classic FPL has a
fixed budget and per-player prices -- scarcity comes from money, so this is
a knapsack-style integer program instead: maximize total projected points
subject to a budget cap, exact position counts, and a per-club cap.

Shared with the draft engine: the player valuation step (get_player_
valuations -- last-season points, clean-sheets-derived GKP projection,
debutant price fallback) is reused as-is, per ARCHITECTURE.md 5b ("the
player valuation step is fully reusable between draft and classic modes").
Only the allocation logic is new.

Solved with PuLP's CBC backend (ARCHITECTURE.md's suggested "PuLP or
scipy.optimize.linprog with integer constraints" -- PuLP chosen since it
models this exact binary-selection-with-multiple-constraint-types problem
directly, rather than needing scipy's separate, less ergonomic MILP entry
point). ~600-player pool, single knapsack-style MILP -- solves in well
under a second, not a performance concern.

The objective maximizes the *starting XI's* projected points, not all 15
players' -- verified live this matters, not just a theoretical nicety: an
earlier version maximizing total-squad points bought two full-price
goalkeepers (Raya + Donnarumma, ~£11.5m combined) because it had no notion
that a bench player's points don't count. Only your starting XI scores each
gameweek in real Classic FPL (bench is pure injury/rotation insurance,
rarely needed) -- so the correct optimization target is "best legal
starting XI you can afford while still fielding a legal 15-man squad,"
which naturally pushes the bench toward minimum-viable-price players and
redirects that budget into starters instead. This is the "(Optionally)
starting XI formation validity" consideration from ARCHITECTURE.md section
5b -- turned out not to be optional for getting a realistic answer.
"""

import pulp

from fpl_assistant.api.client import FPLClient
from fpl_assistant.draft.constraints import DEFAULT_MAX_PER_CLUB, SQUAD_SLOTS
from fpl_assistant.draft.valuation import get_player_valuations

DEFAULT_BUDGET = 100.0
POSITION_ORDER = {"GKP": 0, "DEF": 1, "MID": 2, "FWD": 3}
STARTING_XI_SIZE = 11
# Valid Classic FPL formations: exactly 1 GKP, and outfield counts within
# these ranges among the other 10 starting spots (confirmed against FPL's
# own squad-selection rules -- e.g. 3-4-3, 4-4-2, 5-3-2, 3-5-2 etc. all fall
# within these bounds; nothing outside them is a fieldable formation).
STARTING_XI_MIN = {"GKP": 1, "DEF": 3, "MID": 2, "FWD": 1}
STARTING_XI_MAX = {"GKP": 1, "DEF": 5, "MID": 5, "FWD": 3}


def get_classic_squad_recommendation(
    budget: float = DEFAULT_BUDGET,
    max_per_club: int = DEFAULT_MAX_PER_CLUB,
    must_include: list[int] | None = None,
    client: FPLClient | None = None,
) -> dict:
    """A 15-man squad (2 GKP/5 DEF/5 MID/3 FWD, <= max_per_club per club,
    total price <= budget) with a starting XI chosen to maximize projected
    points -- the bench's job is just to be legal and affordable, not to
    compete with the starters for budget (see module docstring).

    `must_include` (player IDs) locks specific players into the 15-man
    squad -- e.g. "build the best squad that still has Haaland in it" --
    without forcing them into the starting XI; the optimizer still decides
    whether a locked player starts or benches, same as any other player,
    since locking a spot doesn't mean overriding the points-maximizing
    starting XI logic that's the whole point of this tool. Raises
    ValueError up front (not a generic infeasible-solve message) if an ID
    isn't a real, eligible player, or if two locked players share a
    position slot with no room (e.g. 3 must_include GKPs), or a club with
    no room under max_per_club -- these are checkable before the solve and
    deserve a clearer error than "solver status: Infeasible".

    Debutants/high-variance players (see valuation.py) are eligible --
    excluding them would silently bias the squad away from every new
    signing regardless of their price-implied value, which is exactly the
    signal ARCHITECTURE.md says to use for them, not discard. Each
    returned player is flagged high_variance and is_starting so the result
    stays honest about which numbers are a real prior-season signal versus
    a price-derived estimate, and which 11 the points total is actually
    counting.

    Raises ValueError if no legal 15-man squad fits the budget/club-cap/
    must_include combination (e.g. budget too low, or max_per_club too
    restrictive given how few clubs have enough affordable players at some
    position).
    """
    must_include = must_include or []
    client = client or FPLClient()
    valuations = get_player_valuations(client=client)
    candidates = [v for v in valuations if v["projected_points"] is not None]
    candidates_by_id = {v["player_id"]: v for v in candidates}

    for player_id in must_include:
        if player_id not in candidates_by_id:
            raise ValueError(f"must_include contains an unknown or ineligible player_id: {player_id}")
    must_include_counts_by_position: dict[str, int] = {}
    must_include_counts_by_club: dict[str, int] = {}
    for player_id in must_include:
        v = candidates_by_id[player_id]
        must_include_counts_by_position[v["position"]] = (
            must_include_counts_by_position.get(v["position"], 0) + 1
        )
        must_include_counts_by_club[v["team"]] = must_include_counts_by_club.get(v["team"], 0) + 1
    for position, count in must_include_counts_by_position.items():
        if count > SQUAD_SLOTS[position]:
            raise ValueError(
                f"must_include has {count} {position} players, but a squad only has "
                f"{SQUAD_SLOTS[position]} {position} slots"
            )
    for club, count in must_include_counts_by_club.items():
        if count > max_per_club:
            raise ValueError(
                f"must_include has {count} players from {club}, but max_per_club={max_per_club}"
            )

    problem = pulp.LpProblem("classic_squad", pulp.LpMaximize)
    pick = {
        v["player_id"]: pulp.LpVariable(f"pick_{v['player_id']}", cat="Binary") for v in candidates
    }
    start = {
        v["player_id"]: pulp.LpVariable(f"start_{v['player_id']}", cat="Binary") for v in candidates
    }

    problem += pulp.lpSum(start[v["player_id"]] * v["projected_points"] for v in candidates)

    problem += pulp.lpSum(pick[v["player_id"]] * v["price"] for v in candidates) <= budget

    for position, slots in SQUAD_SLOTS.items():
        problem += (
            pulp.lpSum(pick[v["player_id"]] for v in candidates if v["position"] == position)
            == slots
        )

    clubs = {v["team"] for v in candidates}
    for club in clubs:
        problem += (
            pulp.lpSum(pick[v["player_id"]] for v in candidates if v["team"] == club)
            <= max_per_club
        )

    for player_id in must_include:
        problem += pick[player_id] == 1

    # A player can only start if they're in the squad, and the starting
    # XI must itself be a legal formation (see STARTING_XI_MIN/MAX).
    for v in candidates:
        problem += start[v["player_id"]] <= pick[v["player_id"]]

    problem += pulp.lpSum(start[v["player_id"]] for v in candidates) == STARTING_XI_SIZE
    for position in SQUAD_SLOTS:
        starters_at_position = pulp.lpSum(
            start[v["player_id"]] for v in candidates if v["position"] == position
        )
        problem += starters_at_position >= STARTING_XI_MIN[position]
        problem += starters_at_position <= STARTING_XI_MAX[position]

    problem.solve(pulp.PULP_CBC_CMD(msg=False))
    status = pulp.LpStatus[problem.status]
    if status != "Optimal":
        must_include_note = f", must_include={must_include}" if must_include else ""
        raise ValueError(
            f"No legal 15-man squad fits budget={budget}, max_per_club={max_per_club}"
            f"{must_include_note} (solver status: {status}). Try a higher budget, a "
            "looser max_per_club, or fewer/cheaper must_include players."
        )

    squad = [v for v in candidates if pick[v["player_id"]].value() == 1]
    for v in squad:
        v["is_starting"] = start[v["player_id"]].value() == 1
    squad.sort(key=lambda p: (POSITION_ORDER[p["position"]], not p["is_starting"], -p["projected_points"]))

    starting_xi = [p for p in squad if p["is_starting"]]

    return {
        "squad": squad,
        "total_cost": sum(p["price"] for p in squad),
        "starting_xi_projected_points": sum(p["projected_points"] for p in starting_xi),
        "budget": budget,
        "max_per_club": max_per_club,
    }
