import json
from unittest.mock import MagicMock

import pytest
import requests
import responses

from fpl_assistant.api.client import BASE_URL, FPLAPIError, FPLClient
from fpl_assistant.cache import FileCache


@pytest.fixture
def client(tmp_path):
    return FPLClient(cache=FileCache(tmp_path / "cache"))


@pytest.fixture
def authed_client(tmp_path):
    fake_auth = MagicMock()
    fake_auth.auth_headers.return_value = {
        "X-API-Authorization": "Bearer fake-token",
        "User-Agent": "test-agent",
    }
    return FPLClient(cache=FileCache(tmp_path / "cache"), auth=fake_auth)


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
def test_get_raises_fplapierror_with_status_code_for_http_errors(client):
    responses.add(responses.GET, f"{BASE_URL}/entry/999/", json={"detail": "Not found"}, status=404)

    with pytest.raises(FPLAPIError) as exc_info:
        client.get_entry(999)

    assert exc_info.value.status_code == 404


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
def test_get_raises_fplapierror_with_no_status_code_for_connection_failure(client):
    # Distinguishes "no response at all" (network/DNS/timeout) from an
    # actual HTTP error status -- callers use this to tell "the server
    # said no" apart from "we couldn't even reach the server".
    responses.add(
        responses.GET,
        f"{BASE_URL}/entry/12345/",
        body=requests.exceptions.ConnectionError("connection refused"),
    )

    with pytest.raises(FPLAPIError) as exc_info:
        client.get_entry(12345)

    assert exc_info.value.status_code is None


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


# -- authenticated write actions ---------------------------------------


def test_get_editable_team_raises_without_auth(client):
    with pytest.raises(FPLAPIError, match="requires auth"):
        client.get_editable_team(3781891)


def test_set_lineup_and_captain_raises_without_auth(client):
    with pytest.raises(FPLAPIError, match="requires auth"):
        client.set_lineup_and_captain(3781891, picks=[])


@responses.activate
def test_get_editable_team_sends_auth_headers_and_returns_response(authed_client):
    responses.add(
        responses.GET,
        f"{BASE_URL}/my-team/3781891/",
        json={"picks": [{"element": 1, "position": 1, "is_captain": False, "is_vice_captain": True}]},
        status=200,
    )

    result = authed_client.get_editable_team(3781891)

    assert result["picks"][0]["element"] == 1
    sent_headers = responses.calls[0].request.headers
    assert sent_headers["X-API-Authorization"] == "Bearer fake-token"
    assert sent_headers["X-API-Language"] == "en"


@responses.activate
def test_set_lineup_and_captain_sends_correct_body_shape(authed_client):
    responses.add(responses.POST, f"{BASE_URL}/my-team/3781891/", json={"picks": []}, status=200)
    picks = [
        {"element": 1, "position": 1, "is_captain": False, "is_vice_captain": True},
        {"element": 426, "position": 6, "is_captain": True, "is_vice_captain": False},
    ]

    authed_client.set_lineup_and_captain(3781891, picks=picks)

    sent_body = json.loads(responses.calls[0].request.body)
    assert sent_body == {"chip": None, "picks": picks}


@responses.activate
def test_set_lineup_and_captain_passes_chip_through(authed_client):
    responses.add(responses.POST, f"{BASE_URL}/my-team/3781891/", json={"picks": []}, status=200)

    authed_client.set_lineup_and_captain(3781891, picks=[], chip="wildcard")

    sent_body = json.loads(responses.calls[0].request.body)
    assert sent_body["chip"] == "wildcard"


@responses.activate
def test_set_lineup_and_captain_sends_expected_headers(authed_client):
    responses.add(responses.POST, f"{BASE_URL}/my-team/3781891/", json={"picks": []}, status=200)

    authed_client.set_lineup_and_captain(3781891, picks=[])

    sent_headers = responses.calls[0].request.headers
    assert sent_headers["X-API-Authorization"] == "Bearer fake-token"
    assert sent_headers["X-API-Language"] == "en"
    assert sent_headers["Content-Type"] == "application/json"
    assert sent_headers["x-csrftoken"] == ""


@responses.activate
def test_set_lineup_and_captain_raises_fplapierror_on_rejection(authed_client):
    responses.add(
        responses.POST,
        f"{BASE_URL}/my-team/3781891/",
        json={"detail": "Bad request"},
        status=400,
    )

    with pytest.raises(FPLAPIError) as exc_info:
        authed_client.set_lineup_and_captain(3781891, picks=[])

    assert exc_info.value.status_code == 400


@responses.activate
def test_set_lineup_and_captain_treats_202_as_success(authed_client):
    # Regression: verified live against a real account that a successful
    # save can come back as 202, not just 200 -- a real captured browser
    # write returned 200, but a script-driven one returned 202 with the
    # same saved-squad response body. Must not be treated as a failure.
    responses.add(responses.POST, f"{BASE_URL}/my-team/3781891/", json={"picks": []}, status=202)

    result = authed_client.set_lineup_and_captain(3781891, picks=[])

    assert result == {"picks": []}


def test_make_transfers_raises_without_auth(client):
    with pytest.raises(FPLAPIError, match="requires auth"):
        client.make_transfers(3781891, event=1, transfers=[])


@responses.activate
def test_make_transfers_sends_entry_and_event_in_body_not_url(authed_client):
    # Regression: unlike my-team/set_lineup_and_captain, entry_id and
    # event go in the request body -- confirmed live via a real captured
    # request -- not as URL path segments.
    responses.add(responses.POST, f"{BASE_URL}/transfers/", json={}, status=200)
    transfers = [
        {"element_in": 528, "element_out": 272, "purchase_price": 45, "selling_price": 45}
    ]

    authed_client.make_transfers(3781891, event=1, transfers=transfers)

    sent_body = json.loads(responses.calls[0].request.body)
    assert sent_body == {"chip": None, "entry": 3781891, "event": 1, "transfers": transfers}


@responses.activate
def test_make_transfers_passes_chip_through(authed_client):
    responses.add(responses.POST, f"{BASE_URL}/transfers/", json={}, status=200)

    authed_client.make_transfers(3781891, event=1, transfers=[], chip="wildcard")

    sent_body = json.loads(responses.calls[0].request.body)
    assert sent_body["chip"] == "wildcard"


@responses.activate
def test_make_transfers_treats_202_as_success(authed_client):
    responses.add(responses.POST, f"{BASE_URL}/transfers/", json={"id": 1}, status=202)

    result = authed_client.make_transfers(3781891, event=1, transfers=[])

    assert result == {"id": 1}


@responses.activate
def test_make_transfers_raises_fplapierror_on_rejection(authed_client):
    responses.add(
        responses.POST,
        f"{BASE_URL}/transfers/",
        json={"non_field_errors": ["Bank balance is not enough"]},
        status=400,
    )

    with pytest.raises(FPLAPIError) as exc_info:
        authed_client.make_transfers(3781891, event=1, transfers=[])

    assert exc_info.value.status_code == 400
