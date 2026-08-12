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

# Unlike Classic FPL's genuine, documented 3-per-club cap (see
# fpl_assistant/classic/optimize.py's own DEFAULT_MAX_PER_CLUB, which is
# correctly 3), the official Draft game enforces no per-club limit at
# all: confirmed live two ways -- a real completed 8-team draft (league
# 29028) legally rostered 5 Arsenal players onto one squad, and the
# Draft API's own bootstrap-static `settings.squad` section (which does
# list every real squad-composition rule: 2 GKP/5 DEF/5 MID/3 FWD, XI
# formation min/max per position) has no club-limit field whatsoever.
# Set to SQUAD_SIZE, i.e. "unconstrained" -- a club cap this high can
# never actually bind, since no squad can hold more than SQUAD_SIZE
# players total regardless of club. Still fully overridable per call
# (max_per_club stays a real parameter throughout this module) for the
# private leagues that do impose their own house-rule cap.
DEFAULT_MAX_PER_CLUB = SQUAD_SIZE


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


def resolve_roster(player_ids: list[int], pool_by_id: dict[int, dict]) -> list[dict]:
    """Resolves a flat list of player_ids against `pool_by_id` (as returned
    by e.g. fpl_assistant.draft.vor.get_valuations_with_vor, keyed on
    player_id) into full player dicts. Raises ValueError on an unknown id.
    """
    roster = []
    for player_id in player_ids:
        if player_id not in pool_by_id:
            raise ValueError(f"unknown player_id: {player_id}")
        roster.append(pool_by_id[player_id])
    return roster


def validate_roster_legality(roster: list[dict], max_per_club: int = DEFAULT_MAX_PER_CLUB) -> None:
    """Raises ValueError if `roster` violates squad size, per-position
    slot, or per-club constraints.
    """
    if len(roster) > SQUAD_SIZE:
        raise ValueError(f"roster has more than {SQUAD_SIZE} players ({len(roster)})")
    counts = position_counts(roster)
    for position, count in counts.items():
        if count > SQUAD_SLOTS[position]:
            raise ValueError(
                f"roster has too many {position} players ({count} > {SQUAD_SLOTS[position]})"
            )
    for club, count in club_counts(roster).items():
        if count > max_per_club:
            raise ValueError(f"roster has too many players from {club} ({count} > {max_per_club})")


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
