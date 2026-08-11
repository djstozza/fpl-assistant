import pytest
import requests
import responses

from fpl_assistant.api.draft_client import BASE_URL, DraftAPIError, DraftClient


@pytest.fixture
def client():
    return DraftClient()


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
