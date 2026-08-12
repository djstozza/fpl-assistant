from unittest.mock import MagicMock

from fpl_assistant.api import tools
from fpl_assistant.api.client import FPLAPIError


def make_mock_client(bootstrap_static, entry=None, picks=None, fixtures=None, element_summary=None):
    client = MagicMock()
    client.get_bootstrap_static.return_value = bootstrap_static
    client.get_entry.return_value = entry or {"name": "Test Team", "current_event": 2}
    client.get_entry_picks.return_value = picks or {
        "picks": [
            {"element": 100, "is_captain": True, "is_vice_captain": False, "multiplier": 2},
            {"element": 200, "is_captain": False, "is_vice_captain": True, "multiplier": 1},
        ],
        "entry_history": {"bank": 5, "value": 1005, "event_transfers": 1, "event_transfers_cost": 0},
    }
    client.get_fixtures.return_value = fixtures or []
    client.get_element_summary.return_value = element_summary or {"history": []}
    return client


def test_get_my_team_shapes_squad_and_bank(bootstrap_static):
    client = make_mock_client(bootstrap_static)

    result = tools.get_my_team(12345, client=client)

    assert result["team_name"] == "Test Team"
    assert result["event"] == 2
    assert result["bank"] == 0.5
    assert result["squad_value"] == 100.5
    assert len(result["squad"]) == 2
    saka = next(p for p in result["squad"] if p["name"] == "Saka")
    assert saka["team"] == "Arsenal"
    assert saka["position"] == "MID"
    assert saka["is_captain"] is True


def test_get_my_team_falls_back_to_bootstrap_when_entry_has_no_current_event(bootstrap_static):
    entry = {"name": "Test Team"}  # no "current_event" key, e.g. a stale/partial payload
    client = make_mock_client(bootstrap_static, entry=entry)

    result = tools.get_my_team(12345, client=client)

    # bootstrap_static fixture has event id=2 marked is_current
    assert result["event"] == 2


def test_get_my_team_handles_no_picks_yet_for_gameweek_gracefully(bootstrap_static):
    # Real scenario: pre-season, before the manager has set a squad for
    # the new season -- the FPL API 404s on picks for a valid team. Used
    # to surface as a raw "FPL API request failed" tool error.
    client = make_mock_client(bootstrap_static)
    client.get_entry_picks.side_effect = FPLAPIError("not found", status_code=404)

    result = tools.get_my_team(12345, client=client)

    assert "error" not in result
    assert result["team_name"] == "Test Team"
    assert result["squad"] == []
    assert result["bank"] is None
    assert result["squad_value"] is None
    assert "No squad set" in result["note"]


def test_get_my_team_reraises_non_404_fplapierror(bootstrap_static):
    # A 500, a network failure, etc. is a real problem, not "no squad set
    # yet" -- must not be swallowed the same way.
    client = make_mock_client(bootstrap_static)
    client.get_entry_picks.side_effect = FPLAPIError("server error", status_code=500)

    try:
        tools.get_my_team(12345, client=client)
        assert False, "expected FPLAPIError to propagate"
    except FPLAPIError as exc:
        assert exc.status_code == 500


def test_get_my_team_reraises_fplapierror_with_no_status_code(bootstrap_static):
    # A connection failure (status_code=None) is also a real problem, not
    # the "no picks yet" case, which is specifically status_code == 404.
    client = make_mock_client(bootstrap_static)
    client.get_entry_picks.side_effect = FPLAPIError("connection refused")

    try:
        tools.get_my_team(12345, client=client)
        assert False, "expected FPLAPIError to propagate"
    except FPLAPIError as exc:
        assert exc.status_code is None


def test_get_fixtures_filters_to_owned_clubs_and_window(bootstrap_static):
    fixtures = [
        {"event": 2, "finished": False, "team_h": 1, "team_a": 2, "team_h_difficulty": 3, "team_a_difficulty": 4},
        {"event": 6, "finished": False, "team_h": 1, "team_a": 2, "team_h_difficulty": 2, "team_a_difficulty": 2},
        {"event": None, "finished": False, "team_h": 1, "team_a": 2, "team_h_difficulty": 1, "team_a_difficulty": 1},
    ]
    client = make_mock_client(bootstrap_static, fixtures=fixtures)

    result = tools.get_fixtures(12345, num_gameweeks=3, client=client)

    assert set(result["fixtures_by_club"].keys()) == {"Arsenal", "Chelsea"}
    assert len(result["fixtures_by_club"]["Arsenal"]) == 1
    assert result["fixtures_by_club"]["Arsenal"][0]["opponent"] == "Chelsea"
    assert result["fixtures_by_club"]["Arsenal"][0]["difficulty"] == 3


def test_get_fixtures_handles_double_and_blank_gameweeks(bootstrap_static):
    three_team_bootstrap = {
        **bootstrap_static,
        "teams": bootstrap_static["teams"] + [{"id": 3, "name": "Everton"}],
    }
    fixtures = [
        # Arsenal double gameweek: two fixtures in the same event, vs different opponents.
        {"event": 2, "finished": False, "team_h": 1, "team_a": 2, "team_h_difficulty": 3, "team_a_difficulty": 4},
        {"event": 2, "finished": False, "team_h": 3, "team_a": 1, "team_h_difficulty": 2, "team_a_difficulty": 3},
        # Chelsea has no fixture at all in event 3 -- a blank gameweek for them.
        {"event": 3, "finished": False, "team_h": 3, "team_a": 1, "team_h_difficulty": 2, "team_a_difficulty": 2},
    ]
    client = make_mock_client(three_team_bootstrap, fixtures=fixtures)

    result = tools.get_fixtures(12345, num_gameweeks=2, client=client)

    arsenal_events = [f["event"] for f in result["fixtures_by_club"]["Arsenal"]]
    chelsea_events = [f["event"] for f in result["fixtures_by_club"]["Chelsea"]]

    assert arsenal_events.count(2) == 2  # double gameweek
    assert chelsea_events.count(3) == 0  # blank gameweek

    # Explicit detection, not left for the caller to notice by counting
    # fixtures_by_club entries themselves.
    assert result["double_gameweeks"] == {"Arsenal": [2]}
    assert result["blank_gameweeks"] == {"Chelsea": [3]}


def test_get_fixtures_no_blanks_or_doubles_when_every_club_plays_once_per_gameweek(bootstrap_static):
    fixtures = [
        {"event": 2, "finished": False, "team_h": 1, "team_a": 2, "team_h_difficulty": 3, "team_a_difficulty": 4},
        {"event": 3, "finished": False, "team_h": 2, "team_a": 1, "team_h_difficulty": 2, "team_a_difficulty": 2},
    ]
    client = make_mock_client(bootstrap_static, fixtures=fixtures)

    result = tools.get_fixtures(12345, num_gameweeks=2, client=client)

    assert result["blank_gameweeks"] == {}
    assert result["double_gameweeks"] == {}


def test_get_player_stats_includes_recent_history(bootstrap_static):
    element_summary = {
        "history": [
            {
                "round": 1,
                "opponent_team": 2,
                "minutes": 90,
                "goals_scored": 1,
                "assists": 0,
                "expected_goals": "0.8",
                "expected_assists": "0.1",
                "total_points": 8,
            }
        ]
    }
    client = make_mock_client(bootstrap_static, element_summary=element_summary)

    result = tools.get_player_stats(100, client=client)

    assert result["name"] == "Saka"
    assert result["price"] == 10.0
    assert result["price_change_event"] == 0.1
    assert len(result["recent_history"]) == 1
    assert result["recent_history"][0]["goals"] == 1


def test_get_player_stats_handles_debutant_with_no_history_or_xg(bootstrap_static):
    debutant = dict(bootstrap_static["elements"][0])
    debutant.update(id=300, web_name="NewSigning", expected_goals=None, expected_assists=None)
    bootstrap = {
        **bootstrap_static,
        "elements": bootstrap_static["elements"] + [debutant],
    }
    client = make_mock_client(bootstrap, element_summary={"history": []})

    result = tools.get_player_stats(300, client=client)

    assert result["name"] == "NewSigning"
    assert result["expected_goals_season"] is None
    assert result["recent_history"] == []


def test_get_player_stats_availability_note_none_when_available(bootstrap_static):
    client = make_mock_client(bootstrap_static, element_summary={"history": []})

    result = tools.get_player_stats(100, client=client)

    assert result["availability_note"] is None


def test_get_player_stats_availability_note_set_when_injured():
    injured = {
        "id": 100,
        "web_name": "Injured",
        "team": 1,
        "element_type": 3,
        "now_cost": 100,
        "form": "0.0",
        "total_points": 50,
        "minutes": 900,
        "selected_by_percent": "35.2",
        "expected_goals": "5.5",
        "expected_assists": "4.2",
        "cost_change_event": 0,
        "cost_change_start": 0,
        "status": "i",
        "news": "Hamstring injury - Unknown return date",
        "penalties_order": None,
        "direct_freekicks_order": None,
        "corners_and_indirect_freekicks_order": None,
    }
    bootstrap = {"teams": [{"id": 1, "name": "Arsenal"}], "elements": [injured]}
    client = make_mock_client(bootstrap, element_summary={"history": []})

    result = tools.get_player_stats(100, client=client)

    assert result["availability_note"] == "Hamstring injury - Unknown return date"


def test_get_player_stats_set_piece_duties(bootstrap_static):
    client = make_mock_client(bootstrap_static, element_summary={"history": []})

    result = tools.get_player_stats(200, client=client)

    assert result["set_piece_duties"] == ["penalties"]


def test_get_price_changes_returns_empty_lists_when_nothing_has_moved(bootstrap_static):
    unchanged = {
        **bootstrap_static,
        "elements": [
            {**e, "cost_change_event": 0} for e in bootstrap_static["elements"]
        ],
    }
    client = make_mock_client(unchanged)

    result = tools.get_price_changes(client=client)

    assert result == {"risers": [], "fallers": []}


def test_get_price_changes_splits_risers_and_fallers(bootstrap_static):
    client = make_mock_client(bootstrap_static)

    result = tools.get_price_changes(client=client)

    assert len(result["risers"]) == 1
    assert result["risers"][0]["name"] == "Saka"
    assert len(result["fallers"]) == 1
    assert result["fallers"][0]["name"] == "Palmer"


def test_search_players_matches_web_name_case_insensitively(bootstrap_static):
    client = make_mock_client(bootstrap_static)

    result = tools.search_players("saka", client=client)

    assert [m["name"] for m in result["matches"]] == ["Saka"]
    assert result["matches"][0]["player_id"] == 100
    assert result["matches"][0]["team"] == "Arsenal"
    assert result["matches"][0]["position"] == "MID"


def test_search_players_matches_first_name():
    # web_name alone ("Saka") wouldn't match a first-name query -- this
    # pins down that first_name/second_name are searched too.
    bootstrap = {
        "teams": [{"id": 1, "name": "Arsenal"}],
        "elements": [
            {
                "id": 100,
                "web_name": "Saka",
                "first_name": "Bukayo",
                "second_name": "Saka",
                "team": 1,
                "element_type": 3,
                "now_cost": 100,
            }
        ],
    }
    client = make_mock_client(bootstrap)

    result = tools.search_players("bukayo", client=client)

    assert [m["name"] for m in result["matches"]] == ["Saka"]


def test_search_players_matches_full_name():
    bootstrap = {
        "teams": [{"id": 1, "name": "Man City"}],
        "elements": [
            {
                "id": 411,
                "web_name": "Haaland",
                "first_name": "Erling",
                "second_name": "Haaland",
                "team": 1,
                "element_type": 4,
                "now_cost": 155,
            }
        ],
    }
    client = make_mock_client(bootstrap)

    result = tools.search_players("erling haaland", client=client)

    assert [m["name"] for m in result["matches"]] == ["Haaland"]


def test_search_players_matches_accented_name_from_plain_query():
    # A query typed on a plain keyboard ("guehi") must still match a
    # player whose real name has an accent ("Guéhi") -- most of the
    # pool's names have one.
    bootstrap = {
        "teams": [{"id": 1, "name": "Man City"}],
        "elements": [
            {
                "id": 388,
                "web_name": "Guéhi",
                "first_name": "Marc",
                "second_name": "Guéhi",
                "team": 1,
                "element_type": 2,
                "now_cost": 60,
            }
        ],
    }
    client = make_mock_client(bootstrap)

    result = tools.search_players("guehi", client=client)

    assert [m["name"] for m in result["matches"]] == ["Guéhi"]


def test_search_players_matches_turkish_dotless_i_from_plain_query():
    # NFKD alone doesn't handle this one: i/I are distinct base letters
    # from Turkish ı/İ, not accented variants, so they need an explicit
    # substitution before the accent-stripping pass -- confirmed as a
    # real, separate gap while fixing the accent-insensitivity issue.
    bootstrap = {
        "teams": [{"id": 1, "name": "Fulham"}],
        "elements": [
            {
                "id": 500,
                "web_name": "Kadıoğlu",
                "first_name": "Ferdi",
                "second_name": "Kadıoğlu",
                "team": 1,
                "element_type": 2,
                "now_cost": 45,
            }
        ],
    }
    client = make_mock_client(bootstrap)

    result = tools.search_players("kadioglu", client=client)

    assert [m["name"] for m in result["matches"]] == ["Kadıoğlu"]


def test_search_players_returns_no_matches_for_unknown_query(bootstrap_static):
    client = make_mock_client(bootstrap_static)

    result = tools.search_players("nobody-with-this-name", client=client)

    assert result["matches"] == []


def test_search_players_respects_limit():
    bootstrap = {
        "teams": [{"id": 1, "name": "Arsenal"}],
        "elements": [
            {
                "id": i,
                "web_name": f"Player{i}",
                "first_name": "A",
                "second_name": f"Player{i}",
                "team": 1,
                "element_type": 3,
                "now_cost": 50,
            }
            for i in range(5)
        ],
    }
    client = make_mock_client(bootstrap)

    result = tools.search_players("player", client=client, limit=2)

    assert len(result["matches"]) == 2


# -- promoted-club fixture-confidence flagging -------------------------------

PROMOTION_PRE_SEASON_EVENTS = [{"id": 1, "is_current": False, "is_next": True, "finished": False}]
PROMOTION_IN_SEASON_EVENTS = [
    {"id": 1, "is_current": False, "is_next": False, "finished": True},
    {"id": 2, "is_current": True, "is_next": False, "finished": False},
]


def _squad_element(id_, team, total_points):
    return {
        "id": id_,
        "web_name": f"Player{id_}",
        "team": team,
        "element_type": 3,
        "now_cost": 50,
        "form": "0.0",
        "total_points": total_points,
        "minutes": 0,
        "selected_by_percent": "0.0",
        "expected_goals": "0.0",
        "expected_assists": "0.0",
        "cost_change_event": 0,
        "cost_change_start": 0,
    }


def _promotion_bootstrap():
    """3 teams, pre-season: Arsenal/Chelsea established (mostly players
    with real prior-season points), Hull City newly promoted (none do).
    """
    teams = [
        {"id": 1, "name": "Arsenal"},
        {"id": 2, "name": "Chelsea"},
        {"id": 3, "name": "Hull City"},
    ]
    elements = []
    eid = 1
    for i in range(10):  # Arsenal: 8/10 returning
        elements.append(_squad_element(eid, 1, 50 if i < 8 else 0))
        eid += 1
    for i in range(10):  # Chelsea: 9/10 returning
        elements.append(_squad_element(eid, 2, 40 if i < 9 else 0))
        eid += 1
    for _ in range(10):  # Hull City: 0/10 returning -- promoted
        elements.append(_squad_element(eid, 3, 0))
        eid += 1
    return {"events": PROMOTION_PRE_SEASON_EVENTS, "teams": teams, "elements": elements}


def test_promoted_club_names_identifies_low_returning_fraction_clubs():
    promoted = tools._promoted_club_names(_promotion_bootstrap())

    assert promoted == {"Hull City"}


def test_promoted_club_names_empty_once_season_has_started():
    bootstrap = _promotion_bootstrap()
    bootstrap["events"] = PROMOTION_IN_SEASON_EVENTS

    assert tools._promoted_club_names(bootstrap) == set()


def test_promoted_club_names_does_not_crash_on_team_with_no_players():
    bootstrap = _promotion_bootstrap()
    bootstrap["teams"].append({"id": 4, "name": "Empty FC"})

    promoted = tools._promoted_club_names(bootstrap)

    assert "Empty FC" not in promoted


def test_get_fixtures_flags_low_confidence_for_promoted_club_fixtures():
    bootstrap = _promotion_bootstrap()
    fixtures = [
        # Arsenal (owned) at home to Hull City (promoted).
        {"event": 1, "finished": False, "team_h": 1, "team_a": 3, "team_h_difficulty": 2, "team_a_difficulty": 4},
        # Chelsea (owned) at home to Arsenal (owned, established).
        {"event": 1, "finished": False, "team_h": 2, "team_a": 1, "team_h_difficulty": 3, "team_a_difficulty": 3},
    ]
    picks = {
        "picks": [
            {"element": 1, "is_captain": False, "is_vice_captain": False, "multiplier": 1},  # Arsenal
            {"element": 11, "is_captain": False, "is_vice_captain": False, "multiplier": 1},  # Chelsea
        ],
        "entry_history": {"bank": 0, "value": 1000, "event_transfers": 0, "event_transfers_cost": 0},
    }
    # current_event must match the pre-season bootstrap's only event (id=1)
    # -- make_mock_client's default entry has current_event=2, which would
    # filter these event=1 fixtures out of the target window entirely.
    entry = {"name": "Test Team", "current_event": 1}
    client = make_mock_client(bootstrap, entry=entry, picks=picks, fixtures=fixtures)

    result = tools.get_fixtures(12345, num_gameweeks=1, client=client)

    assert result["promoted_clubs"] == ["Hull City"]
    assert result["fixtures_by_club"]["Arsenal"][0]["low_confidence"] is True
    assert result["fixtures_by_club"]["Chelsea"][0]["low_confidence"] is False
    assert "note" in result
    assert "low_confidence" in result["note"]


def test_get_fixtures_no_note_or_flags_when_no_promoted_clubs(bootstrap_static):
    # Shared conftest fixture is mid-season (event 1 finished) -- promoted-
    # club detection is inactive there by design.
    fixtures = [
        {"event": 2, "finished": False, "team_h": 1, "team_a": 2, "team_h_difficulty": 3, "team_a_difficulty": 4},
    ]
    client = make_mock_client(bootstrap_static, fixtures=fixtures)

    result = tools.get_fixtures(12345, num_gameweeks=1, client=client)

    assert result["promoted_clubs"] == []
    assert result["fixtures_by_club"]["Arsenal"][0]["low_confidence"] is False
    assert "note" not in result
