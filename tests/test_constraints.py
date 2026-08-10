from fpl_assistant.draft.constraints import (
    SQUAD_SLOTS,
    club_counts,
    filter_available,
    is_legal_pick,
    needed_positions,
    position_counts,
)


def player(player_id, name, position, team):
    return {"player_id": player_id, "name": name, "position": position, "team": team}


def test_position_counts_counts_every_position_including_zero():
    roster = [player(1, "A", "GKP", "Arsenal"), player(2, "B", "GKP", "Chelsea")]

    counts = position_counts(roster)

    assert counts == {"GKP": 2, "DEF": 0, "MID": 0, "FWD": 0}


def test_position_counts_empty_roster_is_all_zero():
    assert position_counts([]) == {"GKP": 0, "DEF": 0, "MID": 0, "FWD": 0}


def test_club_counts_only_includes_clubs_present():
    roster = [player(1, "A", "GKP", "Arsenal"), player(2, "B", "DEF", "Arsenal")]

    assert club_counts(roster) == {"Arsenal": 2}


def test_needed_positions_excludes_full_positions():
    roster = [player(1, "A", "GKP", "Arsenal"), player(2, "B", "GKP", "Chelsea")]

    assert needed_positions(roster) == {"DEF", "MID", "FWD"}


def test_needed_positions_empty_when_squad_is_full():
    roster = []
    for position, slots in SQUAD_SLOTS.items():
        for i in range(slots):
            roster.append(player(len(roster) + 1, f"{position}{i}", position, f"Club{i}"))

    assert needed_positions(roster) == set()


def test_is_legal_pick_rejects_when_position_is_full():
    roster = [player(1, "A", "GKP", "Arsenal"), player(2, "B", "GKP", "Chelsea")]
    candidate = player(3, "C", "GKP", "Everton")

    assert is_legal_pick(candidate, roster) is False


def test_is_legal_pick_accepts_when_position_has_room():
    roster = [player(1, "A", "GKP", "Arsenal")]
    candidate = player(2, "B", "GKP", "Chelsea")

    assert is_legal_pick(candidate, roster) is True


def test_is_legal_pick_rejects_at_max_per_club():
    roster = [
        player(1, "A", "DEF", "Arsenal"),
        player(2, "B", "MID", "Arsenal"),
        player(3, "C", "FWD", "Arsenal"),
    ]
    candidate = player(4, "D", "GKP", "Arsenal")

    assert is_legal_pick(candidate, roster, max_per_club=3) is False


def test_is_legal_pick_accepts_just_under_max_per_club():
    roster = [player(1, "A", "DEF", "Arsenal"), player(2, "B", "MID", "Arsenal")]
    candidate = player(3, "C", "GKP", "Arsenal")

    assert is_legal_pick(candidate, roster, max_per_club=3) is True


def test_is_legal_pick_respects_configurable_max_per_club():
    roster = [player(1, "A", "DEF", "Arsenal")]
    candidate = player(2, "B", "GKP", "Arsenal")

    assert is_legal_pick(candidate, roster, max_per_club=1) is False
    assert is_legal_pick(candidate, roster, max_per_club=2) is True


def test_is_legal_pick_rejects_when_squad_is_already_full():
    roster = []
    for position, slots in SQUAD_SLOTS.items():
        for i in range(slots):
            roster.append(player(len(roster) + 1, f"{position}{i}", position, f"Club{i}"))
    # roster is now a full, legal 15-man squad -- club cap never triggered
    # since every club above is distinct.
    candidate = player(999, "Extra", "GKP", "NewClub")

    assert is_legal_pick(candidate, roster) is False


def test_filter_available_excludes_already_drafted_players():
    candidates = [player(1, "A", "GKP", "Arsenal"), player(2, "B", "GKP", "Chelsea")]

    result = filter_available(candidates, roster=[], drafted_player_ids={1})

    assert [c["player_id"] for c in result] == [2]


def test_filter_available_excludes_illegal_positions_and_clubs():
    roster = [player(1, "A", "GKP", "Arsenal"), player(2, "B", "GKP", "Chelsea")]
    candidates = [
        player(3, "C", "GKP", "Everton"),  # position full
        player(4, "D", "DEF", "Everton"),  # legal
    ]

    result = filter_available(candidates, roster, drafted_player_ids=set())

    assert [c["player_id"] for c in result] == [4]


def test_filter_available_preserves_input_order():
    # Callers pass VOR-sorted pools -- filtering must not reorder them.
    candidates = [
        player(3, "Third", "DEF", "A"),
        player(1, "First", "DEF", "B"),
        player(2, "Second", "DEF", "C"),
    ]

    result = filter_available(candidates, roster=[], drafted_player_ids=set())

    assert [c["player_id"] for c in result] == [3, 1, 2]


def test_filter_available_empty_candidates_returns_empty():
    assert filter_available([], roster=[], drafted_player_ids=set()) == []
