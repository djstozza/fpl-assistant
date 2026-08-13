import json
import time
from unittest.mock import MagicMock

import pytest

from fpl_assistant.api.auth import FPLAuthError, FPLAuthManager


def make_session(status_code=200, body=None):
    session = MagicMock()
    response = MagicMock()
    response.status_code = status_code
    response.json.return_value = body or {}
    response.text = json.dumps(body or {})
    session.post.return_value = response
    return session


def test_get_access_token_bootstraps_from_constructor_values(tmp_path):
    cache_path = tmp_path / "token_cache.json"
    session = make_session(
        body={"access_token": "at-1", "refresh_token": "rt-2", "expires_in": 3600}
    )
    auth = FPLAuthManager(
        client_id="client-abc",
        bootstrap_refresh_token="rt-1",
        token_cache_path=cache_path,
        session=session,
    )

    token = auth.get_access_token()

    assert token == "at-1"
    session.post.assert_called_once()
    _, kwargs = session.post.call_args
    assert kwargs["data"] == {
        "grant_type": "refresh_token",
        "client_id": "client-abc",
        "refresh_token": "rt-1",
    }


def test_get_access_token_persists_rotated_refresh_token(tmp_path):
    cache_path = tmp_path / "token_cache.json"
    session = make_session(
        body={"access_token": "at-1", "refresh_token": "rt-rotated", "expires_in": 3600}
    )
    auth = FPLAuthManager(
        client_id="client-abc",
        bootstrap_refresh_token="rt-1",
        token_cache_path=cache_path,
        session=session,
    )

    auth.get_access_token()

    saved = json.loads(cache_path.read_text())
    assert saved == {"client_id": "client-abc", "refresh_token": "rt-rotated"}


def test_get_access_token_uses_cache_over_constructor_bootstrap_values(tmp_path):
    cache_path = tmp_path / "token_cache.json"
    cache_path.write_text(json.dumps({"client_id": "client-cached", "refresh_token": "rt-cached"}))
    session = make_session(
        body={"access_token": "at-1", "refresh_token": "rt-2", "expires_in": 3600}
    )
    auth = FPLAuthManager(
        client_id="client-bootstrap",
        bootstrap_refresh_token="rt-bootstrap",
        token_cache_path=cache_path,
        session=session,
    )

    auth.get_access_token()

    _, kwargs = session.post.call_args
    assert kwargs["data"]["client_id"] == "client-cached"
    assert kwargs["data"]["refresh_token"] == "rt-cached"


def test_get_access_token_reuses_still_valid_token_without_a_second_request(tmp_path):
    cache_path = tmp_path / "token_cache.json"
    session = make_session(
        body={"access_token": "at-1", "refresh_token": "rt-2", "expires_in": 3600}
    )
    auth = FPLAuthManager(
        client_id="client-abc",
        bootstrap_refresh_token="rt-1",
        token_cache_path=cache_path,
        session=session,
    )

    first = auth.get_access_token()
    second = auth.get_access_token()

    assert first == second == "at-1"
    session.post.assert_called_once()


def test_get_access_token_refreshes_again_once_expired(tmp_path):
    cache_path = tmp_path / "token_cache.json"
    session = MagicMock()
    response_1 = MagicMock()
    response_1.status_code = 200
    response_1.json.return_value = {"access_token": "at-1", "refresh_token": "rt-2", "expires_in": 0}
    response_2 = MagicMock()
    response_2.status_code = 200
    response_2.json.return_value = {"access_token": "at-2", "refresh_token": "rt-3", "expires_in": 3600}
    session.post.side_effect = [response_1, response_2]

    auth = FPLAuthManager(
        client_id="client-abc",
        bootstrap_refresh_token="rt-1",
        token_cache_path=cache_path,
        session=session,
    )

    first = auth.get_access_token()
    # expires_in=0 minus the safety margin is already in the past.
    second = auth.get_access_token()

    assert first == "at-1"
    assert second == "at-2"
    assert session.post.call_count == 2


def test_get_access_token_raises_clear_error_with_no_bootstrap_or_cache(tmp_path):
    cache_path = tmp_path / "token_cache.json"
    auth = FPLAuthManager(token_cache_path=cache_path, session=MagicMock())

    with pytest.raises(FPLAuthError, match="No FPL auth available"):
        auth.get_access_token()


def test_get_access_token_raises_on_non_200_response(tmp_path):
    cache_path = tmp_path / "token_cache.json"
    session = make_session(status_code=401, body={"error": "invalid_grant"})
    auth = FPLAuthManager(
        client_id="client-abc",
        bootstrap_refresh_token="rt-1",
        token_cache_path=cache_path,
        session=session,
    )

    with pytest.raises(FPLAuthError, match="Token refresh failed: 401"):
        auth.get_access_token()

    # Must not create a cache file from a failed exchange.
    assert not cache_path.exists()


def test_get_access_token_raises_and_does_not_cache_when_response_has_no_refresh_token(tmp_path):
    cache_path = tmp_path / "token_cache.json"
    session = make_session(body={"access_token": "at-1", "expires_in": 3600})
    auth = FPLAuthManager(
        client_id="client-abc",
        bootstrap_refresh_token="rt-1",
        token_cache_path=cache_path,
        session=session,
    )

    with pytest.raises(FPLAuthError, match="no refresh_token"):
        auth.get_access_token()

    assert not cache_path.exists()


def test_auth_headers_uses_custom_x_api_authorization_header(tmp_path):
    cache_path = tmp_path / "token_cache.json"
    session = make_session(
        body={"access_token": "at-1", "refresh_token": "rt-2", "expires_in": 3600}
    )
    auth = FPLAuthManager(
        client_id="client-abc",
        bootstrap_refresh_token="rt-1",
        token_cache_path=cache_path,
        session=session,
    )

    headers = auth.auth_headers()

    assert headers["X-API-Authorization"] == "Bearer at-1"
    assert "User-Agent" in headers


def test_verify_returns_player_dict_on_success(tmp_path):
    cache_path = tmp_path / "token_cache.json"
    session = MagicMock()
    token_response = MagicMock()
    token_response.status_code = 200
    token_response.json.return_value = {
        "access_token": "at-1",
        "refresh_token": "rt-2",
        "expires_in": 3600,
    }
    me_response = MagicMock()
    me_response.status_code = 200
    me_response.json.return_value = {
        "player": {"first_name": "Daniel", "last_name": "S", "entry": 3781891}
    }
    session.post.return_value = token_response
    session.get.return_value = me_response

    auth = FPLAuthManager(
        client_id="client-abc",
        bootstrap_refresh_token="rt-1",
        token_cache_path=cache_path,
        session=session,
    )

    player = auth.verify()

    assert player == {"first_name": "Daniel", "last_name": "S", "entry": 3781891}
    _, kwargs = session.get.call_args
    assert kwargs["headers"]["X-API-Authorization"] == "Bearer at-1"


def test_verify_raises_when_api_rejects_an_obtained_token(tmp_path):
    cache_path = tmp_path / "token_cache.json"
    session = MagicMock()
    token_response = MagicMock()
    token_response.status_code = 200
    token_response.json.return_value = {
        "access_token": "at-1",
        "refresh_token": "rt-2",
        "expires_in": 3600,
    }
    me_response = MagicMock()
    me_response.status_code = 403
    me_response.text = "Forbidden"
    session.post.return_value = token_response
    session.get.return_value = me_response

    auth = FPLAuthManager(
        client_id="client-abc",
        bootstrap_refresh_token="rt-1",
        token_cache_path=cache_path,
        session=session,
    )

    with pytest.raises(FPLAuthError, match="API rejected it: 403"):
        auth.verify()


def test_verify_propagates_token_refresh_failure(tmp_path):
    cache_path = tmp_path / "token_cache.json"
    session = make_session(status_code=401, body={"error": "invalid_grant"})
    auth = FPLAuthManager(
        client_id="client-abc",
        bootstrap_refresh_token="rt-1",
        token_cache_path=cache_path,
        session=session,
    )

    with pytest.raises(FPLAuthError, match="Token refresh failed"):
        auth.verify()

    session.get.assert_not_called()


def test_corrupt_cache_file_falls_back_to_bootstrap_values(tmp_path):
    cache_path = tmp_path / "token_cache.json"
    cache_path.write_text("not valid json{{{")
    session = make_session(
        body={"access_token": "at-1", "refresh_token": "rt-2", "expires_in": 3600}
    )
    auth = FPLAuthManager(
        client_id="client-abc",
        bootstrap_refresh_token="rt-1",
        token_cache_path=cache_path,
        session=session,
    )

    token = auth.get_access_token()

    assert token == "at-1"
    _, kwargs = session.post.call_args
    assert kwargs["data"]["client_id"] == "client-abc"
