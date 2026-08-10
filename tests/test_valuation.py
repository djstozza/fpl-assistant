from unittest.mock import MagicMock

import pytest

from fpl_assistant.draft.valuation import _fit_price_to_points, get_player_valuations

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

    # last_season_points keeps the raw signal (0 is a real prior value).
    # projected_points falls back to a price-derived estimate -- here 0.0,
    # since there are no established peers at this position to fit a
    # price->points relationship from (see test_price_fallback_* below
    # for the case where peers do exist).
    assert result[0]["last_season_points"] == 0
    assert result[0]["projected_points"] == 0.0
    assert result[0]["high_variance"] is True
    # Price is still surfaced as the underlying signal per ARCHITECTURE.md.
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
    # No established players exist anywhere in-season (every player lacks
    # the primary signal), so there's nothing to fit a price regression
    # from either -- degrades to the same 0.0 fallback as an isolated
    # debutant, rather than crashing.
    assert result[0]["projected_points"] == 0.0
    assert result[0]["high_variance"] is True


def test_sorts_by_projected_points_descending():
    client = make_client(
        PRE_SEASON_EVENTS,
        [
            element(1, "LowScorer", 1, 3, 45, 20),
            element(2, "Debutant", 1, 3, 50, 0),
            element(3, "TopScorer", 2, 4, 120, 200),
        ],
    )

    result = get_player_valuations(client=client)

    points = [v["projected_points"] for v in result]
    assert points == sorted(points, reverse=True)


def test_debutant_can_outrank_an_established_player_given_a_high_enough_price():
    # Confirms debutants genuinely compete in the ranking now (via their
    # price-derived estimate), not unconditionally sorted last regardless
    # of price -- a big, expensive signing should be able to outrank a
    # cheap, low-scoring established player.
    client = make_client(
        PRE_SEASON_EVENTS,
        [
            element(1, "CheapVeteran", 1, 3, 40, 5),  # established, low price, low points
            element(2, "AnchorVeteran", 1, 3, 100, 150),  # established, sets the price->points slope
            element(3, "BigSigning", 1, 3, 95, 0),  # debutant, priced almost like the anchor
        ],
    )

    result = get_player_valuations(client=client)
    by_name = {v["name"]: v for v in result}

    assert by_name["BigSigning"]["projected_points"] > by_name["CheapVeteran"]["projected_points"]
    assert by_name["BigSigning"]["high_variance"] is True  # still flagged, just not zeroed out


def test_price_fallback_is_computed_independently_per_position():
    client = make_client(
        PRE_SEASON_EVENTS,
        [
            # GKP: established peer projects a low points-per-price rate.
            element(1, "EstablishedGKP", 1, 1, 50, 20),
            element(2, "DebutantGKP", 1, 1, 50, 0),
            # FWD: established peer projects a much higher rate at the same price.
            element(3, "EstablishedFWD", 1, 4, 50, 150),
            element(4, "DebutantFWD", 1, 4, 50, 0),
        ],
    )

    result = get_player_valuations(client=client)
    by_name = {v["name"]: v for v in result}

    # Same price (50), but each debutant should track its own position's
    # price->points relationship, not a relationship blended across positions.
    assert by_name["DebutantGKP"]["projected_points"] == pytest.approx(20.0)
    assert by_name["DebutantFWD"]["projected_points"] == pytest.approx(150.0)


def test_price_fallback_handles_zero_price_variance_among_established_peers():
    # All established peers at the same price -- can't fit a slope (would
    # divide by zero), must fall back to their mean points instead of crashing.
    client = make_client(
        PRE_SEASON_EVENTS,
        [
            element(1, "Peer1", 1, 3, 60, 40),
            element(2, "Peer2", 1, 3, 60, 60),
            element(3, "Debutant", 1, 3, 60, 0),
        ],
    )

    result = get_player_valuations(client=client)
    debutant = next(v for v in result if v["name"] == "Debutant")

    assert debutant["projected_points"] == pytest.approx(50.0)  # mean of 40 and 60


def test_fit_price_to_points_empty_established_returns_zero_zero():
    assert _fit_price_to_points([]) == (0.0, 0.0)


def test_fit_price_to_points_single_established_returns_flat_fit():
    established = [{"price": 5.0, "projected_points": 42.0}]
    slope, intercept = _fit_price_to_points(established)
    assert slope == 0.0
    assert intercept == 42.0


def test_fit_price_to_points_computes_correct_linear_fit():
    # Perfectly linear: points = 10 * price + 0.
    established = [
        {"price": 4.0, "projected_points": 40.0},
        {"price": 6.0, "projected_points": 60.0},
        {"price": 8.0, "projected_points": 80.0},
    ]
    slope, intercept = _fit_price_to_points(established)
    assert slope == pytest.approx(10.0)
    assert intercept == pytest.approx(0.0)


def test_default_client_constructed_when_none_passed(monkeypatch):
    fake_client = make_client(PRE_SEASON_EVENTS, [element(1, "Raya", 1, 1, 60, 162)])
    monkeypatch.setattr(
        "fpl_assistant.draft.valuation.FPLClient", lambda: fake_client
    )

    result = get_player_valuations()

    assert result[0]["name"] == "Raya"
