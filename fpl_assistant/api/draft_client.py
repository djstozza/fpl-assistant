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

    def _authed_post(self, path: str, body: dict) -> dict:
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
        # See api/client.py's _authed_post for why both 200 and 202 are
        # accepted -- confirmed live on Classic's equivalent endpoint that
        # a genuinely successful save can come back as either.
        if response.status_code not in (200, 202):
            raise DraftAPIError(
                f"POST {url} failed: {response.status_code} {response.text[:200]}",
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
