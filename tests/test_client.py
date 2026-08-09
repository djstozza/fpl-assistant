import pytest
import requests
import responses

from fpl_assistant.api.client import BASE_URL, FPLAPIError, FPLClient
from fpl_assistant.cache import FileCache


@pytest.fixture
def client(tmp_path):
    return FPLClient(cache=FileCache(tmp_path / "cache"))


@responses.activate
def test_get_bootstrap_static_caches_result(client):
    responses.add(
        responses.GET, f"{BASE_URL}/bootstrap-static/", json={"elements": []}, status=200
    )

    first = client.get_bootstrap_static()
    second = client.get_bootstrap_static()

    assert first == {"elements": []}
    assert second == {"elements": []}
    assert len(responses.calls) == 1


@responses.activate
def test_get_entry_is_not_cached(client):
    responses.add(responses.GET, f"{BASE_URL}/entry/12345/", json={"name": "Team A"}, status=200)
    responses.add(responses.GET, f"{BASE_URL}/entry/12345/", json={"name": "Team A"}, status=200)

    client.get_entry(12345)
    client.get_entry(12345)

    assert len(responses.calls) == 2


@responses.activate
def test_get_raises_on_non_200(client):
    responses.add(responses.GET, f"{BASE_URL}/entry/999/", json={"detail": "Not found"}, status=404)

    with pytest.raises(FPLAPIError):
        client.get_entry(999)


@responses.activate
def test_get_raises_fplapierror_on_connection_failure(client):
    responses.add(
        responses.GET,
        f"{BASE_URL}/entry/12345/",
        body=requests.exceptions.ConnectionError("connection refused"),
    )

    with pytest.raises(FPLAPIError):
        client.get_entry(12345)


@responses.activate
def test_get_entry_picks_builds_correct_url(client):
    responses.add(
        responses.GET,
        f"{BASE_URL}/entry/12345/event/5/picks/",
        json={"picks": []},
        status=200,
    )

    result = client.get_entry_picks(12345, 5)

    assert result == {"picks": []}
