"""Roster-legality constraint filtering for the draft engine (ARCHITECTURE.md
section 5, step 4). Used by the snake-draft simulation (step 3) at every
simulated pick, since a simulation that let teams draft e.g. six forwards
wouldn't predict anything realistic.

Starting XI validity (>=1 GKP, >=3 DEF, >=1 FWD among 10 outfield players)
isn't checked separately: FPL's fixed squad composition (2 GKP/5 DEF/5
MID/3 FWD) guarantees any legally-completed squad can field a valid
starting XI, so it's implied by positional slot filling rather than a
distinct rule to enforce mid-draft.
"""

SQUAD_SLOTS = {"GKP": 2, "DEF": 5, "MID": 5, "FWD": 3}
SQUAD_SIZE = sum(SQUAD_SLOTS.values())  # 15
DEFAULT_MAX_PER_CLUB = 3


def position_counts(roster: list[dict]) -> dict[str, int]:
    counts = {pos: 0 for pos in SQUAD_SLOTS}
    for player in roster:
        counts[player["position"]] += 1
    return counts


def club_counts(roster: list[dict]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for player in roster:
        counts[player["team"]] = counts.get(player["team"], 0) + 1
    return counts


def needed_positions(roster: list[dict]) -> set[str]:
    """Positions the roster still has an open slot for."""
    counts = position_counts(roster)
    return {pos for pos, slots in SQUAD_SLOTS.items() if counts[pos] < slots}


def is_legal_pick(
    candidate: dict, roster: list[dict], max_per_club: int = DEFAULT_MAX_PER_CLUB
) -> bool:
    """Would adding `candidate` to `roster` keep the roster legal?"""
    if len(roster) >= SQUAD_SIZE:
        return False
    if position_counts(roster)[candidate["position"]] >= SQUAD_SLOTS[candidate["position"]]:
        return False
    if club_counts(roster).get(candidate["team"], 0) >= max_per_club:
        return False
    return True


def filter_available(
    candidates: list[dict],
    roster: list[dict],
    drafted_player_ids: set[int],
    max_per_club: int = DEFAULT_MAX_PER_CLUB,
) -> list[dict]:
    """`candidates` that are undrafted and would keep `roster` legal if
    picked. Preserves the input order (callers pass VOR-sorted pools so
    the result stays VOR-sorted).
    """
    return [
        c
        for c in candidates
        if c["player_id"] not in drafted_player_ids and is_legal_pick(c, roster, max_per_club)
    ]
