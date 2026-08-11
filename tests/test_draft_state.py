from unittest.mock import MagicMock

import pytest

from fpl_assistant.draft.state import get_draft_state

TEAMS = [{"id": 1, "name": "Arsenal"}, {"id": 2, "name": "Chelsea"}]

ELEMENTS = [
    {"id": 100, "web_name": "Saka", "team": 1, "element_type": 3},
    {"id": 200, "web_name": "Palmer", "team": 2, "element_type": 3},
    {"id": 300, "web_name": "Raya", "team": 1, "element_type": 1},
]


def make_draft_client(league_details, element_status):
    draft_client = MagicMock()
    draft_client.get_league_details.return_value = league_details
    draft_client.get_element_status.return_value = element_status
    return draft_client


def make_client():
    client = MagicMock()
    client.get_bootstrap_static.return_value = {"teams": TEAMS, "elements": ELEMENTS}
    return client


def league_details(draft_status="pre"):
    return {
        "league": {
            "name": "Test League",
            "draft_status": draft_status,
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


def element_status(*statuses):
    return {"element_status": list(statuses)}


def status(element, owner=None):
    return {"element": element, "owner": owner, "status": "u" if owner else "a", "in_accepted_trade": False}


def test_get_draft_state_returns_league_metadata():
    draft_client = make_draft_client(league_details(), element_status())
    client = make_client()

    result = get_draft_state(league_id=1, draft_client=draft_client, client=client)

    assert result["league_name"] == "Test League"
    assert result["draft_status"] == "pre"
    assert result["draft_dt"] == "2026-08-16T18:45:00Z"
    assert result["league_size"] == 2


def test_get_draft_state_lists_managers():
    draft_client = make_draft_client(league_details(), element_status())
    client = make_client()

    result = get_draft_state(league_id=1, draft_client=draft_client, client=client)

    assert result["managers"] == [
        {"entry_id": 1, "name": "Team One", "manager_name": "Jake Thomas"},
        {"entry_id": 2, "name": "Team Two", "manager_name": "Leo Hill"},
    ]


def test_get_draft_state_empty_drafted_players_pre_draft():
    draft_client = make_draft_client(
        league_details(),
        element_status(status(100), status(200), status(300)),
    )
    client = make_client()

    result = get_draft_state(league_id=1, draft_client=draft_client, client=client)

    assert result["drafted_players"] == []
    assert result["my_roster"] is None


def test_get_draft_state_lists_all_drafted_players_regardless_of_owner():
    draft_client = make_draft_client(
        league_details(),
        element_status(status(100, owner=1), status(200, owner=2), status(300)),
    )
    client = make_client()

    result = get_draft_state(league_id=1, draft_client=draft_client, client=client)

    assert set(result["drafted_players"]) == {100, 200}


def test_get_draft_state_populates_my_roster_when_my_entry_id_given():
    draft_client = make_draft_client(
        league_details(),
        element_status(status(100, owner=1), status(200, owner=2), status(300)),
    )
    client = make_client()

    result = get_draft_state(league_id=1, my_entry_id=1, draft_client=draft_client, client=client)

    assert result["my_roster"] == [
        {"player_id": 100, "name": "Saka", "team": "Arsenal", "position": "MID"}
    ]


def test_get_draft_state_my_roster_empty_list_not_none_when_entry_id_given_but_no_picks_yet():
    draft_client = make_draft_client(league_details(), element_status())
    client = make_client()

    result = get_draft_state(league_id=1, my_entry_id=1, draft_client=draft_client, client=client)

    assert result["my_roster"] == []


def test_get_draft_state_raises_on_unknown_my_entry_id():
    draft_client = make_draft_client(league_details(), element_status())
    client = make_client()

    with pytest.raises(ValueError, match="not a manager in league"):
        get_draft_state(league_id=1, my_entry_id=999, draft_client=draft_client, client=client)
