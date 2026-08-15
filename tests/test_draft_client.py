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


def test_submit_waiver_claims_raises_without_auth(client):
    with pytest.raises(DraftAPIError, match="requires auth"):
        client.submit_waiver_claims(154730, claims=[])


@responses.activate
def test_submit_waiver_claims_sends_bare_array_body(authed_client):
    # Regression: the real captured request body was a top-level JSON
    # array, not an object wrapping one (unlike my-team's {"picks": [...]}).
    responses.add(
        responses.POST, f"{BASE_URL}/draft/entry/154730/waivers", json=[], status=201
    )
    claims = [
        {"element_in": 335, "element_out": 238, "priority": 1},
        {"element_in": 94, "element_out": 238, "priority": 2},
    ]

    authed_client.submit_waiver_claims(154730, claims=claims)

    sent_body = json.loads(responses.calls[0].request.body)
    assert sent_body == claims


@responses.activate
def test_submit_waiver_claims_treats_201_as_success(authed_client):
    responses.add(
        responses.POST, f"{BASE_URL}/draft/entry/154730/waivers", json=[{"id": 1}], status=201
    )

    result = authed_client.submit_waiver_claims(154730, claims=[])

    assert result == [{"id": 1}]


@responses.activate
def test_submit_waiver_claims_rejects_200_unlike_my_team(authed_client):
    # Regression: waivers/ and my-team/ have different success-status
    # contracts (201 vs 200/202) -- confirmed live, not assumed uniform.
    # A 200 here would be unexpected enough to be worth surfacing as an
    # error rather than silently accepted.
    responses.add(
        responses.POST, f"{BASE_URL}/draft/entry/154730/waivers", json=[], status=200
    )

    with pytest.raises(DraftAPIError):
        authed_client.submit_waiver_claims(154730, claims=[])


@responses.activate
def test_submit_waiver_claims_raises_draftapierror_on_rejection(authed_client):
    responses.add(
        responses.POST,
        f"{BASE_URL}/draft/entry/154730/waivers",
        json={"detail": "Bad request"},
        status=400,
    )

    with pytest.raises(DraftAPIError) as exc_info:
        authed_client.submit_waiver_claims(154730, claims=[])

    assert exc_info.value.status_code == 400


@responses.activate
def test_submit_waiver_claims_returns_created_claim_objects(authed_client):
    # Confirmed live: the response is a richer list of created claim
    # objects (id, added, entry, event, kind, result), not just an echo
    # of the input.
    responses.add(
        responses.POST,
        f"{BASE_URL}/draft/entry/154730/waivers",
        json=[
            {
                "added": "2026-08-14T03:03:55.248010Z",
                "element_in": 335,
                "element_out": 238,
                "entry": 154730,
                "event": 1,
                "id": 73134,
                "index": None,
                "kind": "w",
                "priority": 1,
                "result": "p",
            }
        ],
        status=201,
    )

    result = authed_client.submit_waiver_claims(
        154730, claims=[{"element_in": 335, "element_out": 238, "priority": 1}]
    )

    assert result[0]["id"] == 73134
    assert result[0]["kind"] == "w"
    assert result[0]["result"] == "p"


@responses.activate
def test_submit_waiver_claims_priority_must_be_scoped_to_this_call_regression(authed_client):
    # Regression: found live that priority is scoped to the claims list
    # in *this* call, not a global position across the whole existing
    # pending queue -- a single-entry submission with priority=2 was
    # rejected by the real API with exactly this message.
    responses.add(
        responses.POST,
        f"{BASE_URL}/draft/entry/154730/waivers",
        json={"non_field_errors": ["Priorities must be from 1 to 1"]},
        status=400,
    )

    with pytest.raises(DraftAPIError, match="Priorities must be from 1 to 1"):
        authed_client.submit_waiver_claims(
            154730, claims=[{"element_in": 94, "element_out": 238, "priority": 2}]
        )


def test_propose_trade_raises_without_auth(client):
    with pytest.raises(DraftAPIError, match="requires auth"):
        client.propose_trade(189379, receiver_entry_id=189968, trades=[])


@responses.activate
def test_propose_trade_sends_object_body_with_receiver_and_trades(authed_client):
    # Regression: unlike waivers (bare array) and my-team (no chip key for
    # Draft), this endpoint's body is an object wrapping both a receiver
    # entry_id and a trades array -- confirmed live via a real captured
    # request.
    responses.add(
        responses.POST, f"{BASE_URL}/draft/entry/189379/trades/", json={}, status=201
    )
    trades = [
        {"element_in": 61, "element_out": 9},
        {"element_in": 18, "element_out": 238},
    ]

    authed_client.propose_trade(189379, receiver_entry_id=189968, trades=trades)

    sent_body = json.loads(responses.calls[0].request.body)
    assert sent_body == {"receiver": 189968, "trades": trades}


@responses.activate
def test_propose_trade_url_has_trailing_slash_unlike_my_team_and_waivers(authed_client):
    # Regression: confirmed live this endpoint has a trailing slash,
    # unlike entry/{id}/my-team and draft/entry/{id}/waivers (neither of
    # which do) -- must not be assumed consistent across this API.
    responses.add(
        responses.POST, f"{BASE_URL}/draft/entry/189379/trades/", json={}, status=201
    )

    authed_client.propose_trade(189379, receiver_entry_id=189968, trades=[])

    assert responses.calls[0].request.url.startswith(
        f"{BASE_URL}/draft/entry/189379/trades/"
    )


@responses.activate
def test_propose_trade_treats_201_as_success(authed_client):
    responses.add(
        responses.POST,
        f"{BASE_URL}/draft/entry/189379/trades/",
        json=[{"id": 42, "state": "o"}],
        status=201,
    )

    result = authed_client.propose_trade(189379, receiver_entry_id=189968, trades=[])

    assert result == [{"id": 42, "state": "o"}]


@responses.activate
def test_propose_trade_response_includes_prior_trades_between_same_pair_regression(authed_client):
    # Regression: confirmed live that the response is a list of *every*
    # trade between this entry_id/receiver_entry_id pair, not just the
    # newly-created one -- proposing a trade after a previous one had
    # been withdrawn returned both (old with state "w", new with "o").
    responses.add(
        responses.POST,
        f"{BASE_URL}/draft/entry/189379/trades/",
        json=[
            {"id": 22233, "state": "w"},
            {"id": 22251, "state": "o"},
        ],
        status=201,
    )

    result = authed_client.propose_trade(189379, receiver_entry_id=189968, trades=[])

    assert len(result) == 2
    assert result[0]["state"] == "w"
    assert result[1]["state"] == "o"


@responses.activate
def test_propose_trade_raises_draftapierror_on_rejection(authed_client):
    responses.add(
        responses.POST,
        f"{BASE_URL}/draft/entry/189379/trades/",
        json={"detail": "Bad request"},
        status=400,
    )

    with pytest.raises(DraftAPIError) as exc_info:
        authed_client.propose_trade(189379, receiver_entry_id=189968, trades=[])

    assert exc_info.value.status_code == 400


def test_withdraw_trade_raises_without_auth(client):
    with pytest.raises(DraftAPIError, match="requires auth"):
        client.withdraw_trade(189379, trade_id=22233)


@responses.activate
def test_withdraw_trade_builds_correct_url_singular_trade_not_plural(authed_client):
    # Regression: propose_trade uses plural "trades/", withdraw uses
    # singular "trade" (and no trailing slash) -- confirmed live, not
    # assumed to match the proposal endpoint's naming.
    responses.add(
        responses.DELETE,
        f"{BASE_URL}/draft/entry/189379/trade/22233/withdraw",
        json=[{"id": 22233, "state": "w"}],
        status=200,
    )

    result = authed_client.withdraw_trade(189379, trade_id=22233)

    assert result == [{"id": 22233, "state": "w"}]


@responses.activate
def test_withdraw_trade_returns_updated_trade_with_withdrawn_state(authed_client):
    # Confirmed live: response is a list containing the trade object with
    # state flipped to "w" and response_time now set, legs under
    # tradeitem_set (not "trades").
    responses.add(
        responses.DELETE,
        f"{BASE_URL}/draft/entry/189379/trade/22233/withdraw",
        json=[
            {
                "id": 22233,
                "state": "w",
                "offered_entry": 189379,
                "received_entry": 189968,
                "response_time": "2026-08-15T14:22:37.378963Z",
                "tradeitem_set": [
                    {"element_in": 61, "element_out": 9},
                    {"element_in": 18, "element_out": 238},
                ],
            }
        ],
        status=200,
    )

    result = authed_client.withdraw_trade(189379, trade_id=22233)

    assert result[0]["state"] == "w"
    assert result[0]["tradeitem_set"][0]["element_in"] == 61


@responses.activate
def test_withdraw_trade_raises_draftapierror_on_rejection(authed_client):
    responses.add(
        responses.DELETE,
        f"{BASE_URL}/draft/entry/189379/trade/22233/withdraw",
        json={"detail": "Not found"},
        status=404,
    )

    with pytest.raises(DraftAPIError) as exc_info:
        authed_client.withdraw_trade(189379, trade_id=22233)

    assert exc_info.value.status_code == 404
