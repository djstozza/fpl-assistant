"""Thin wrapper around the FPL Draft API (draft.premierleague.com/api/) --
a separate backend from the classic game's fantasy.premierleague.com/api/
(see fpl_assistant/api/client.py), confirmed live against a real league
(ARCHITECTURE.md's "Draft API" auth notes): public, no login required for
any of these read methods.

Deliberately not cached (unlike FPLClient's bootstrap-static/fixtures):
during an active draft, element-status changes every pick, sometimes
seconds apart -- serving a stale cached snapshot would be actively wrong
for the "who's still available" use case this exists for, not just
suboptimal.

The write methods at the bottom (get_editable_team, set_lineup_and_captain)
need an FPLAuthManager (see api/auth.py) -- a genuinely different
endpoint shape from Classic FPL's equivalent (fantasy.premierleague.com's
my-team/{id}/, see api/client.py), not just a different host: confirmed
live (captured via browser DevTools against a real Draft league) that
this is entry/{id}/my-team (no trailing slash, unlike Classic's), and the
POST body is just {"picks": [...]} -- no "chip" key at all, unlike
Classic's {"chip": ..., "picks": [...]}. Draft leagues don't have
Classic-style chips, so this isn't a mistake in the capture, it's a real
difference between the two games.
"""

import requests

from fpl_assistant.api.auth import FPLAuthManager

BASE_URL = "https://draft.premierleague.com/api"


class DraftAPIError(RuntimeError):
    def __init__(self, message: str, status_code: int | None = None):
        super().__init__(message)
        self.status_code = status_code


class DraftClient:
    def __init__(self, session: requests.Session | None = None, auth: FPLAuthManager | None = None):
        self.session = session or requests.Session()
        # Opt-in, like FPLClient's -- every existing caller/test that
        # doesn't pass one sees zero behavior change.
        self.auth = auth

    def _get(self, path: str) -> dict:
        url = f"{BASE_URL}/{path}"
        try:
            response = self.session.get(url, timeout=10)
        except requests.exceptions.RequestException as exc:
            raise DraftAPIError(f"GET {url} failed: {exc}") from exc
        if response.status_code != 200:
            raise DraftAPIError(
                f"GET {url} failed: {response.status_code} {response.text[:200]}",
                status_code=response.status_code,
            )
        return response.json()

    def _authed_get(self, path: str) -> dict:
        if self.auth is None:
            raise DraftAPIError(f"GET {path} requires auth, but no FPLAuthManager was given")
        url = f"{BASE_URL}/{path}"
        headers = {**self.auth.auth_headers(), "X-API-Language": "en"}
        try:
            response = self.session.get(url, headers=headers, timeout=10)
        except requests.exceptions.RequestException as exc:
            raise DraftAPIError(f"GET {url} failed: {exc}") from exc
        if response.status_code != 200:
            raise DraftAPIError(
                f"GET {url} failed: {response.status_code} {response.text[:200]}",
                status_code=response.status_code,
            )
        return response.json()

    def _authed_post(
        self, path: str, body: dict | list, expected_statuses: tuple[int, ...] = (200, 202)
    ) -> dict:
        """`expected_statuses` varies by endpoint, confirmed live rather
        than assumed uniform: my-team/ (an immediate save) accepts 200 or
        202 (see api/client.py's _authed_post for why both), while
        waivers/ (creating a pending, async-processed claim) returns 201
        Created -- a real, different-but-still-successful status, not an
        error to reject.
        """
        if self.auth is None:
            raise DraftAPIError(f"POST {path} requires auth, but no FPLAuthManager was given")
        url = f"{BASE_URL}/{path}"
        headers = {
            **self.auth.auth_headers(),
            "X-API-Language": "en",
            "Content-Type": "application/json",
            "x-csrftoken": "",
        }
        try:
            response = self.session.post(url, json=body, headers=headers, timeout=10)
        except requests.exceptions.RequestException as exc:
            raise DraftAPIError(f"POST {url} failed: {exc}") from exc
        if response.status_code not in expected_statuses:
            raise DraftAPIError(
                f"POST {url} failed: {response.status_code} {response.text[:200]}",
                status_code=response.status_code,
            )
        return response.json()

    def _authed_delete(self, path: str, expected_statuses: tuple[int, ...] = (200,)) -> dict:
        if self.auth is None:
            raise DraftAPIError(f"DELETE {path} requires auth, but no FPLAuthManager was given")
        url = f"{BASE_URL}/{path}"
        headers = {**self.auth.auth_headers(), "X-API-Language": "en"}
        try:
            response = self.session.delete(url, headers=headers, timeout=10)
        except requests.exceptions.RequestException as exc:
            raise DraftAPIError(f"DELETE {url} failed: {exc}") from exc
        if response.status_code not in expected_statuses:
            raise DraftAPIError(
                f"DELETE {url} failed: {response.status_code} {response.text[:200]}",
                status_code=response.status_code,
            )
        return response.json()

    def get_bootstrap_static(self) -> dict:
        """Draft-specific player data -- notably `draft_rank`, FPL's own
        staff-curated overall pre-draft ranking (distinct from the classic
        API's bootstrap-static, which has no such field). Not player-
        specific/league-specific, so safe to call once per draft session
        rather than per-league.
        """
        return self._get("bootstrap-static")

    def get_league_details(self, league_id: int) -> dict:
        """League metadata (name, draft_status, draft_dt) and league_entries
        (manager names mapped to entry IDs).
        """
        return self._get(f"league/{league_id}/details")

    def get_element_status(self, league_id: int) -> dict:
        """Per-player status for the whole pool: status ("a" = available)
        and owner (entry ID if drafted, None if not).

        Verified live against a real in-progress draft that this endpoint
        is NOT reliable during an active draft: it stayed showing every
        player as undrafted (owner None) for the entire duration of a real
        120-pick draft. Kept around for the "a"/"u" pool-wide availability
        view it still gives pre-draft, but get_draft_state uses
        get_choices instead for who's-drafted-whom -- see that method.
        """
        return self._get(f"league/{league_id}/element-status")

    def get_choices(self, league_id: int) -> dict:
        """Every pick made so far in `league_id`'s draft, in draft order --
        {choices: [{element, entry, round, pick, was_auto, ...}, ...]}.

        The reliable, real-time source of truth for who's drafted whom:
        verified live against a real draft that this updates pick-by-pick
        as it happens, unlike get_element_status (see its docstring).
        Empty before the draft starts.
        """
        return self._get(f"draft/{league_id}/choices")

    # -- authenticated write actions (needs `auth`) --------------------

    def get_editable_team(self, entry_id: int) -> dict:
        """The live, still-editable lineup state for `entry_id` -- the GET
        counterpart to set_lineup_and_captain's POST, same URL. Requires
        `auth`.

        Unlike Classic FPL's get_editable_team (api/client.py), this GET
        side is inferred from standard REST convention (the same URL a
        POST saves to is the one a page would GET to load current state),
        not itself captured from a real browser request -- only the POST
        was. Verify its actual response shape live before relying on
        specific fields from it.
        """
        return self._authed_get(f"entry/{entry_id}/my-team")

    def set_lineup_and_captain(self, entry_id: int, picks: list[dict]) -> dict:
        """Saves a full lineup/captain state for `entry_id`. Requires `auth`.

        `picks` must be the *complete* 15-player list, each entry
        {"element": player_id, "position": 1-15, "is_captain": bool,
        "is_vice_captain": bool} -- confirmed live (captured via browser
        DevTools against a real Draft league) that Draft's
        entry/{id}/my-team POST takes the whole squad at once, same as
        Classic's equivalent. No `chip` parameter here, unlike Classic --
        Draft doesn't have Classic-style chips, and the real captured
        request's body was just {"picks": [...]}, nothing else.
        is_captain/is_vice_captain are moot for a league where the
        Draft API's own settings report captains_disabled=true (see
        ARCHITECTURE.md's Classic-vs-Draft write notes) -- still part of
        the write shape, just without scoring effect in that case.
        """
        return self._authed_post(f"entry/{entry_id}/my-team", {"picks": picks})

    def submit_waiver_claims(self, entry_id: int, claims: list[dict]) -> list[dict]:
        """Submits a prioritized list of waiver claims for `entry_id`.
        Requires `auth`.

        `claims` is a list of {"element_in": player_id, "element_out":
        player_id, "priority": int} -- confirmed live (captured via
        browser DevTools against a real Draft league) that the request
        body is a bare JSON *array*, not an object wrapping one (unlike
        get/set_lineup_and_captain above). Multiple entries can share the
        same element_out with different element_in/priority -- that's a
        fallback-ranked list for one drop ("try player A first, if
        unavailable try player B"), not simultaneous independent claims.
        POST is to draft/entry/{id}/waivers -- note the extra "draft/"
        path segment, different from the plain entry/{id}/my-team lineup
        URL. There's no GET on this same path to read current pending
        claims -- confirmed live it returns 405; the app UI is the only
        way to see/manage the current queue.

        `priority` is scoped to *this call's own claims list*, not a
        global position across your whole existing pending queue --
        confirmed live: submitting a single new claim with priority=2
        was rejected ("Priorities must be from 1 to 1"), i.e. it must be
        1..len(claims) for whatever's in this specific request. Separately
        confirmed live that repeated calls accumulate rather than replace
        each other -- multiple submissions over time all end up as
        distinct pending entries in the real queue (verified by
        inspecting the app's own waiver-claims screen, since there's no
        API read for it) -- so calling this multiple times for the same
        drop can produce duplicate/redundant entries a caller needs to
        manage explicitly (e.g. via the app's cancel action), not
        something this method reconciles for you.

        Returns 201 Created on success, not 200/202 like the lineup
        save -- confirmed live, and it makes sense structurally: this
        creates new *pending* waiver-claim resources for later async/
        batch processing (FPL's own league settings expose
        waivers_before_deadline_hours etc.), not an instant roster swap.
        The response body is a list of the created claim objects, richer
        than just an echo of the input -- confirmed live it includes
        `id`, `added` (timestamp), `entry`, `event`, `kind` ("w"), and
        `result` ("p" for pending) alongside element_in/element_out/
        priority.
        """
        return self._authed_post(f"draft/entry/{entry_id}/waivers", claims, expected_statuses=(201,))

    def propose_trade(
        self, entry_id: int, receiver_entry_id: int, trades: list[dict]
    ) -> list[dict]:
        """Proposes a multi-player trade from `entry_id` to
        `receiver_entry_id`. Requires `auth`.

        `trades` is a list of {"element_in": player_id, "element_out":
        player_id} -- confirmed live (captured via browser DevTools
        against a real Draft league) that this is `element_in`/
        `element_out` from the *proposer's* (`entry_id`'s) perspective in
        every pair, not per-side -- i.e. for a 2-for-2 trade there are 2
        entries here, not 4, each one leg of the swap. No `priority` field
        here, unlike submit_waiver_claims -- a trade isn't a fallback-
        ranked list, every leg happens together or the whole trade doesn't.

        Body shape is genuinely different from every other write method in
        this class: a JSON *object* ({"receiver": ..., "trades": [...]}),
        not a bare array like waivers or set_lineup_and_captain's
        {"picks": [...]}. POST is to draft/entry/{id}/trades/ -- note the
        trailing slash, unlike my-team/waivers (neither of which has one)
        -- confirmed live, not assumed consistent across this API's
        endpoints.

        Returns 201 Created, matching waivers -- makes sense the same way:
        this creates a *pending* trade proposal for the receiver to
        accept/reject/let expire (see league settings' trade_veto_hours
        etc.), not an instant swap. The response body is a *list* of
        every trade object between this entry_id/receiver_entry_id pair
        (confirmed live: proposing a trade after a previous one between
        the same two managers had been withdrawn returned both, the old
        one with state "w" and the new one with state "o" for offered) --
        not just the newly-created one, so a caller shouldn't assume the
        last element or a length-1 list.
        """
        body = {"receiver": receiver_entry_id, "trades": trades}
        return self._authed_post(f"draft/entry/{entry_id}/trades/", body, expected_statuses=(201,))

    def withdraw_trade(self, entry_id: int, trade_id: int) -> list[dict]:
        """Withdraws (cancels) a previously-proposed trade. Requires `auth`.

        `trade_id` is the real trade id returned in propose_trade's
        response (`result["id"]`). DELETE to
        draft/entry/{entry_id}/trade/{trade_id}/withdraw -- note singular
        "trade" here, unlike propose_trade's plural "trades/" -- confirmed
        live via a real captured browser request, not assumed consistent
        with the proposal endpoint's naming.

        Confirmed live this returns 200 (not 204, despite being a DELETE
        with no request body) with a real response body: a list
        containing the now-withdrawn trade object, `state` flipped to
        "w" (withdrawn) and `response_time` now set. That object's legs
        are under a `tradeitem_set` key, not `trades` -- a different key
        name from propose_trade's request body, confirmed live rather
        than assumed to match.
        """
        return self._authed_delete(f"draft/entry/{entry_id}/trade/{trade_id}/withdraw")
