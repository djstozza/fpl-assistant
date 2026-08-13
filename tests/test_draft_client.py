import json
from unittest.mock import MagicMock

import pytest
import requests
import responses

from fpl_assistant.api.draft_client import BASE_URL, DraftAPIError, DraftClient


@pytest.fixture
def client():
    return DraftClient()


@pytest.fixture
def authed_client():
    fake_auth = MagicMock()
    fake_auth.auth_headers.return_value = {
        "X-API-Authorization": "Bearer fake-token",
        "User-Agent": "test-agent",
    }
    return DraftClient(auth=fake_auth)


@responses.activate
def test_get_league_details_is_not_cached(client):
    responses.add(
        responses.GET, f"{BASE_URL}/league/1/details", json={"league": {}}, status=200
    )
    responses.add(
        responses.GET, f"{BASE_URL}/league/1/details", json={"league": {}}, status=200
    )

    client.get_league_details(1)
    client.get_league_details(1)

    # Deliberately not cached -- element-status/league details change
    # mid-draft, sometimes seconds apart (see module docstring).
    assert len(responses.calls) == 2


@responses.activate
def test_get_element_status_builds_correct_url(client):
    responses.add(
        responses.GET,
        f"{BASE_URL}/league/1/element-status",
        json={"element_status": []},
        status=200,
    )

    result = client.get_element_status(1)

    assert result == {"element_status": []}


@responses.activate
def test_get_raises_on_non_200(client):
    responses.add(
        responses.GET, f"{BASE_URL}/league/999/details", json={"detail": "Not found"}, status=404
    )

    with pytest.raises(DraftAPIError) as exc_info:
        client.get_league_details(999)

    assert exc_info.value.status_code == 404


@responses.activate
def test_get_raises_draftapierror_on_connection_failure(client):
    responses.add(
        responses.GET,
        f"{BASE_URL}/league/1/details",
        body=requests.exceptions.ConnectionError("connection refused"),
    )

    with pytest.raises(DraftAPIError) as exc_info:
        client.get_league_details(1)

    assert exc_info.value.status_code is None


# -- authenticated write actions ---------------------------------------


def test_get_editable_team_raises_without_auth(client):
    with pytest.raises(DraftAPIError, match="requires auth"):
        client.get_editable_team(154730)


def test_set_lineup_and_captain_raises_without_auth(client):
    with pytest.raises(DraftAPIError, match="requires auth"):
        client.set_lineup_and_captain(154730, picks=[])


@responses.activate
def test_get_editable_team_builds_correct_url_no_trailing_slash(authed_client):
    # Regression: Draft's my-team URL has no trailing slash, unlike
    # Classic's -- confirmed live via a real captured browser request.
    responses.add(
        responses.GET,
        f"{BASE_URL}/entry/154730/my-team",
        json={"picks": [{"element": 226, "position": 1}]},
        status=200,
    )

    result = authed_client.get_editable_team(154730)

    assert result["picks"][0]["element"] == 226


@responses.activate
def test_set_lineup_and_captain_sends_picks_only_no_chip_key(authed_client):
    # Regression: Draft's real captured request body was {"picks": [...]}
    # only -- no "chip" key at all, unlike Classic's
    # {"chip": ..., "picks": [...]}. Draft doesn't have Classic-style chips.
    responses.add(
        responses.POST, f"{BASE_URL}/entry/154730/my-team", json={"picks": []}, status=200
    )
    picks = [{"element": 226, "position": 1, "is_captain": False, "is_vice_captain": False}]

    authed_client.set_lineup_and_captain(154730, picks=picks)

    sent_body = json.loads(responses.calls[0].request.body)
    assert sent_body == {"picks": picks}
    assert "chip" not in sent_body


@responses.activate
def test_set_lineup_and_captain_sends_expected_headers(authed_client):
    responses.add(
        responses.POST, f"{BASE_URL}/entry/154730/my-team", json={"picks": []}, status=200
    )

    authed_client.set_lineup_and_captain(154730, picks=[])

    sent_headers = responses.calls[0].request.headers
    assert sent_headers["X-API-Authorization"] == "Bearer fake-token"
    assert sent_headers["X-API-Language"] == "en"
    assert sent_headers["Content-Type"] == "application/json"
    assert sent_headers["x-csrftoken"] == ""


@responses.activate
def test_set_lineup_and_captain_treats_202_as_success(authed_client):
    responses.add(
        responses.POST, f"{BASE_URL}/entry/154730/my-team", json={"picks": []}, status=202
    )

    result = authed_client.set_lineup_and_captain(154730, picks=[])

    assert result == {"picks": []}


@responses.activate
def test_set_lineup_and_captain_raises_draftapierror_on_rejection(authed_client):
    responses.add(
        responses.POST,
        f"{BASE_URL}/entry/154730/my-team",
        json={"detail": "Bad request"},
        status=400,
    )

    with pytest.raises(DraftAPIError) as exc_info:
        authed_client.set_lineup_and_captain(154730, picks=[])

    assert exc_info.value.status_code == 400
