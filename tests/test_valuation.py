from unittest.mock import MagicMock

from fpl_assistant.draft.valuation import get_player_valuations

PRE_SEASON_EVENTS = [
    {"id": 1, "is_current": False, "is_next": True, "finished": False},
    {"id": 2, "is_current": False, "is_next": False, "finished": False},
]

IN_SEASON_EVENTS = [
    {"id": 1, "is_current": False, "is_next": False, "finished": True},
    {"id": 2, "is_current": True, "is_next": False, "finished": False},
]

TEAMS = [{"id": 1, "name": "Arsenal"}, {"id": 2, "name": "Chelsea"}]


def make_client(events, elements):
    client = MagicMock()
    client.get_bootstrap_static.return_value = {
        "events": events,
        "teams": TEAMS,
        "elements": elements,
    }
    return client


def element(id_, name, team, element_type, now_cost, total_points):
    return {
        "id": id_,
        "web_name": name,
        "team": team,
        "element_type": element_type,
        "now_cost": now_cost,
        "total_points": total_points,
    }


def test_pre_season_uses_total_points_as_last_season_signal():
    client = make_client(
        PRE_SEASON_EVENTS,
        [element(1, "Raya", 1, 1, 60, 162)],
    )

    result = get_player_valuations(client=client)

    assert result[0]["last_season_points"] == 162
    assert result[0]["projected_points"] == 162
    assert result[0]["high_variance"] is False
    assert result[0]["name"] == "Raya"
    assert result[0]["team"] == "Arsenal"
    assert result[0]["position"] == "GKP"
    assert result[0]["price"] == 6.0


def test_pre_season_zero_points_flagged_high_variance_debutant():
    client = make_client(
        PRE_SEASON_EVENTS,
        [element(2, "NewSigning", 2, 4, 55, 0)],
    )

    result = get_player_valuations(client=client)

    # last_season_points keeps the raw signal (0 is a real prior value);
    # projected_points collapses it to None since 0 isn't a usable projection.
    assert result[0]["last_season_points"] == 0
    assert result[0]["projected_points"] is None
    assert result[0]["high_variance"] is True
    # Price is still surfaced as the fallback signal per ARCHITECTURE.md.
    assert result[0]["price"] == 5.5


def test_in_season_treats_everyone_as_high_variance_regardless_of_points():
    # v1 limitation: total_points means "this season so far" once any
    # gameweek has finished, not "last season" -- not a usable signal yet.
    client = make_client(
        IN_SEASON_EVENTS,
        [element(1, "Raya", 1, 1, 60, 45)],
    )

    result = get_player_valuations(client=client)

    assert result[0]["last_season_points"] is None
    assert result[0]["projected_points"] is None
    assert result[0]["high_variance"] is True


def test_sorts_by_projected_points_descending_with_high_variance_last():
    client = make_client(
        PRE_SEASON_EVENTS,
        [
            element(1, "LowScorer", 1, 3, 45, 20),
            element(2, "Debutant", 1, 3, 50, 0),
            element(3, "TopScorer", 2, 4, 120, 200),
        ],
    )

    result = get_player_valuations(client=client)

    assert [v["name"] for v in result] == ["TopScorer", "LowScorer", "Debutant"]


def test_default_client_constructed_when_none_passed(monkeypatch):
    fake_client = make_client(PRE_SEASON_EVENTS, [element(1, "Raya", 1, 1, 60, 162)])
    monkeypatch.setattr(
        "fpl_assistant.draft.valuation.FPLClient", lambda: fake_client
    )

    result = get_player_valuations()

    assert result[0]["name"] == "Raya"
