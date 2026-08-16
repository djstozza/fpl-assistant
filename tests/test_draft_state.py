from unittest.mock import MagicMock

import pytest

from fpl_assistant.draft.state import get_draft_state

TEAMS = [{"id": 1, "name": "Arsenal"}, {"id": 2, "name": "Chelsea"}]

ELEMENTS = [
    {"id": 100, "web_name": "Saka", "team": 1, "element_type": 3},
    {"id": 200, "web_name": "Palmer", "team": 2, "element_type": 3},
    {"id": 300, "web_name": "Raya", "team": 1, "element_type": 1},
]


def make_draft_client(league_details, choices, elements=ELEMENTS, teams=TEAMS):
    draft_client = MagicMock()
    draft_client.get_league_details.return_value = league_details
    draft_client.get_choices.return_value = choices
    draft_client.get_bootstrap_static.return_value = {"teams": teams, "elements": elements}
    return draft_client


def league_details():
    return {
        "league": {
            "name": "Test League",
            "draft_status": "pre",
            "draft_dt": "2026-08-16T18:45:00Z",
        },
        "league_entries": [
            {
                "entry_id": 1,
                "entry_name": "Team One",
                "player_first_name": "Jake",
                "player_last_name": "Thomas",
            },
            {
                "entry_id": 2,
                "entry_name": "Team Two",
                "player_first_name": "Leo",
                "player_last_name": "Hill",
            },
        ],
    }


def choices(*picks):
    return {"choices": list(picks)}


def pick(element, entry, round, was_auto=False):
    return {"element": element, "entry": entry, "round": round, "was_auto": was_auto}


def test_get_draft_state_returns_league_metadata():
    draft_client = make_draft_client(league_details(), choices())

    result = get_draft_state(league_id=1, draft_client=draft_client)

    assert result["league_name"] == "Test League"
    assert result["draft_dt"] == "2026-08-16T18:45:00Z"
    assert result["league_size"] == 2


def test_get_draft_state_lists_managers():
    draft_client = make_draft_client(league_details(), choices())

    result = get_draft_state(league_id=1, draft_client=draft_client)

    assert result["managers"] == [
        {"entry_id": 1, "name": "Team One", "manager_name": "Jake Thomas"},
        {"entry_id": 2, "name": "Team Two", "manager_name": "Leo Hill"},
    ]


def test_get_draft_state_empty_drafted_players_pre_draft():
    draft_client = make_draft_client(league_details(), choices())

    result = get_draft_state(league_id=1, draft_client=draft_client)

    assert result["drafted_players"] == []
    assert result["my_roster"] is None
    assert result["draft_status"] == "pre"


def test_get_draft_state_lists_all_drafted_players_regardless_of_owner():
    draft_client = make_draft_client(
        league_details(),
        choices(pick(100, entry=1, round=1), pick(200, entry=2, round=1)),
    )

    result = get_draft_state(league_id=1, draft_client=draft_client)

    assert set(result["drafted_players"]) == {100, 200}
    assert result["draft_status"] == "in_progress"


def test_get_draft_state_populates_my_roster_when_my_entry_id_given():
    draft_client = make_draft_client(
        league_details(),
        choices(pick(100, entry=1, round=1), pick(200, entry=2, round=1)),
    )

    result = get_draft_state(league_id=1, my_entry_id=1, draft_client=draft_client)

    assert result["my_roster"] == [
        {"player_id": 100, "name": "Saka", "team": "Arsenal", "position": "MID"}
    ]


def test_get_draft_state_my_roster_is_ordered_by_round_not_choices_order():
    # Regression: choices can arrive in any order relative to this
    # manager's own picks -- my_roster must reflect actual draft order
    # (round ascending), not whatever order the feed happened to list them.
    draft_client = make_draft_client(
        league_details(),
        choices(pick(300, entry=1, round=3), pick(100, entry=1, round=1)),
    )

    result = get_draft_state(league_id=1, my_entry_id=1, draft_client=draft_client)

    assert [p["name"] for p in result["my_roster"]] == ["Saka", "Raya"]


def test_get_draft_state_my_roster_empty_list_not_none_when_entry_id_given_but_no_picks_yet():
    draft_client = make_draft_client(league_details(), choices())

    result = get_draft_state(league_id=1, my_entry_id=1, draft_client=draft_client)

    assert result["my_roster"] == []


def test_get_draft_state_raises_on_unknown_my_entry_id():
    draft_client = make_draft_client(league_details(), choices())

    with pytest.raises(ValueError, match="not a manager in league"):
        get_draft_state(league_id=1, my_entry_id=999, draft_client=draft_client)


def test_get_draft_state_draft_status_complete_when_every_slot_filled():
    # SQUAD_SIZE (15) * league_size (2) = 30 total picks for a full draft.
    draft_client = make_draft_client(
        league_details(),
        choices(*[pick(100, entry=1, round=r) for r in range(1, 31)]),
    )

    result = get_draft_state(league_id=1, draft_client=draft_client)

    assert result["draft_status"] == "complete"


def test_get_draft_state_uses_draft_bootstrap_identity_not_classic_regression():
    # Regression: my_roster's identity (name/team/position) must come
    # from DraftClient's own bootstrap-static, not a separate classic
    # FPLClient -- this module no longer accepts a `client` param at all,
    # confirmed here by using element ids/positions that would resolve
    # to a *different* real player if (incorrectly) looked up against
    # some other identity source. If this test can even construct a
    # get_draft_state call without a classic client and get the right
    # answer, the fix is doing its job.
    elements = [{"id": 580, "web_name": "Araujo", "team": 1, "element_type": 2}]
    draft_client = make_draft_client(
        league_details(),
        choices(pick(580, entry=1, round=1)),
        elements=elements,
    )

    result = get_draft_state(league_id=1, my_entry_id=1, draft_client=draft_client)

    assert result["my_roster"] == [
        {"player_id": 580, "name": "Araujo", "team": "Arsenal", "position": "DEF"}
    ]
