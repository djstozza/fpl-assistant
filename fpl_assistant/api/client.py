"""Thin wrapper around the classic FPL API (fantasy.premierleague.com/api/).

Most of this is the public, no-auth surface (read-only squad viewing,
fixture analysis, transfer suggestions). The write methods at the bottom
(get_editable_team, set_lineup_and_captain) need an FPLAuthManager (see
api/auth.py) -- the my-team/{id}/ endpoint they use is confirmed live
against a real account (captured via browser DevTools, not guessed): GET
returns the current pre-deadline editable squad state, POST with a full
15-pick list ({element, position, is_captain, is_vice_captain} each)
saves it. Distinct from get_entry_picks, which returns *locked* picks
for a specific already-played gameweek -- my-team/ is the live,
still-editable state before that gameweek's deadline.
"""

import requests

from fpl_assistant.api.auth import FPLAuthManager
from fpl_assistant.cache import DEFAULT_CACHE_DIR, FileCache

BASE_URL = "https://fantasy.premierleague.com/api"

# bootstrap-static and fixtures change infrequently (roughly once per
# gameweek, plus intraday price changes); an hour is a reasonable default.
STATIC_TTL_SECONDS = 60 * 60


class FPLAPIError(RuntimeError):
    def __init__(self, message: str, status_code: int | None = None):
        super().__init__(message)
        # None for connection-level failures (no response at all) --
        # distinguishes "this specific team/gameweek combo doesn't exist
        # yet" (404) from a network/DNS/timeout failure, which callers may
        # want to handle differently (see api/tools.py's preseason
        # picks-not-set-yet handling).
        self.status_code = status_code


class FPLClient:
    def __init__(
        self,
        cache: FileCache | None = None,
        session: requests.Session | None = None,
        auth: FPLAuthManager | None = None,
    ):
        self.cache = cache or FileCache(DEFAULT_CACHE_DIR)
        self.session = session or requests.Session()
        # Opt-in, not constructed automatically like FPLAuthManager's own
        # dependencies -- every existing caller/test that doesn't pass one
        # sees zero behavior change (write methods just aren't callable)
        # rather than a surprise auth/network dependency for a client
        # that's otherwise fully public/read-only.
        self.auth = auth

    def _get(self, path: str) -> dict:
        url = f"{BASE_URL}/{path}"
        try:
            response = self.session.get(url, timeout=10)
        except requests.exceptions.RequestException as exc:
            raise FPLAPIError(f"GET {url} failed: {exc}") from exc
        if response.status_code != 200:
            raise FPLAPIError(
                f"GET {url} failed: {response.status_code} {response.text[:200]}",
                status_code=response.status_code,
            )
        return response.json()

    def _authed_get(self, path: str) -> dict:
        if self.auth is None:
            raise FPLAPIError(f"GET {path} requires auth, but no FPLAuthManager was given")
        url = f"{BASE_URL}/{path}"
        headers = {**self.auth.auth_headers(), "X-API-Language": "en"}
        try:
            response = self.session.get(url, headers=headers, timeout=10)
        except requests.exceptions.RequestException as exc:
            raise FPLAPIError(f"GET {url} failed: {exc}") from exc
        if response.status_code != 200:
            raise FPLAPIError(
                f"GET {url} failed: {response.status_code} {response.text[:200]}",
                status_code=response.status_code,
            )
        return response.json()

    def _authed_post(self, path: str, body: dict) -> dict:
        if self.auth is None:
            raise FPLAPIError(f"POST {path} requires auth, but no FPLAuthManager was given")
        url = f"{BASE_URL}/{path}"
        # Header set matches a real captured browser request exactly
        # (see module docstring) -- x-csrftoken sent as an empty string
        # there too, not omitted; deviating from a confirmed-working real
        # request adds risk for no known benefit.
        headers = {
            **self.auth.auth_headers(),
            "X-API-Language": "en",
            "Content-Type": "application/json",
            "x-csrftoken": "",
        }
        try:
            response = self.session.post(url, json=body, headers=headers, timeout=10)
        except requests.exceptions.RequestException as exc:
            raise FPLAPIError(f"POST {url} failed: {exc}") from exc
        # Confirmed live against a real account that a successful save can
        # come back as either 200 or 202 -- a genuine, captured-request
        # discrepancy (a real captured browser write returned 200; a
        # script-driven one returned 202 with the same saved-squad body),
        # not something this project could explain from the response
        # alone. Treat both as success rather than assume one is "the"
        # correct code and reject the other.
        if response.status_code not in (200, 202):
            raise FPLAPIError(
                f"POST {url} failed: {response.status_code} {response.text[:200]}",
                status_code=response.status_code,
            )
        return response.json()

    # -- cached, slow-changing data -----------------------------------

    def get_bootstrap_static(self) -> dict:
        """All players, teams, gameweeks (events), and price data."""
        return self.cache.get_or_fetch(
            "bootstrap_static", lambda: self._get("bootstrap-static/"), STATIC_TTL_SECONDS
        )

    def get_fixtures(self) -> list[dict]:
        """All fixtures for the season, including difficulty ratings."""
        return self.cache.get_or_fetch(
            "fixtures", lambda: self._get("fixtures/"), STATIC_TTL_SECONDS
        )

    # -- per-entity data, fetched live ---------------------------------

    def get_element_summary(self, player_id: int) -> dict:
        """Per-gameweek history and upcoming fixtures for one player."""
        return self._get(f"element-summary/{player_id}/")

    def get_entry(self, team_id: int) -> dict:
        """General team info: name, overall rank, bank, total points."""
        return self._get(f"entry/{team_id}/")

    def get_entry_picks(self, team_id: int, event: int) -> dict:
        """Squad picks for a specific gameweek."""
        return self._get(f"entry/{team_id}/event/{event}/picks/")

    def get_entry_history(self, team_id: int) -> dict:
        """Season-by-season and gameweek-by-gameweek history."""
        return self._get(f"entry/{team_id}/history/")

    def get_entry_transfers(self, team_id: int) -> list[dict]:
        """Full transfer history for the entry."""
        return self._get(f"entry/{team_id}/transfers/")

    # -- authenticated write actions (needs `auth`) --------------------

    def get_editable_team(self, team_id: int) -> dict:
        """The live, still-editable squad state for `team_id` -- picks,
        chip status, transfer state, whatever FPL currently returns from
        my-team/{id}/. Requires `auth`. Distinct from get_entry_picks,
        which is locked history for an already-played gameweek.

        Returned as-is, not normalized/reshaped: unlike this client's
        read methods, the exact response shape here hasn't been fully
        mapped out yet (only the write side was captured live so far) --
        reshaping it now risks baking in an assumption about fields that
        turns out wrong. Callers needing something specific out of it
        (e.g. the current `picks` list, to build a set_lineup_and_captain
        payload) should read `result["picks"]` directly for now.
        """
        return self._authed_get(f"my-team/{team_id}/")

    def set_lineup_and_captain(
        self, team_id: int, picks: list[dict], chip: str | None = None
    ) -> dict:
        """Saves a full lineup/captain state for `team_id`. Requires `auth`.

        `picks` must be the *complete* 15-player list, each entry
        {"element": player_id, "position": 1-15, "is_captain": bool,
        "is_vice_captain": bool} -- confirmed live (captured via browser
        DevTools against a real account) that FPL's my-team/{id}/ POST
        takes the whole squad at once, not a single-player delta. Get the
        current list from get_editable_team(team_id)["picks"] and mutate
        it (e.g. flip is_captain) rather than constructing one from
        scratch, so untouched fields/ordering stay exactly as FPL had
        them -- but strip each entry down to just those 4 keys first:
        get_editable_team's picks carry extra read-only fields
        (multiplier, element_type, selling_price, purchase_price) that
        aren't part of the write shape a real captured request sent, and
        this hasn't been tested with them left in. `chip` is the chip
        code to play this gameweek (e.g. "wildcard", "3xc"), or None to
        play none -- confirmed live that None serializes correctly as
        JSON null, matching what a real no-chip save sends.

        A successful save has been observed returning both 200 and 202
        (both treated as success here, see _authed_post) -- confirmed
        live, twice, with a true no-op payload (current captain/
        vice-captain/chip state echoed back unchanged) verified by
        re-reading get_editable_team afterward and seeing the same state.
        """
        return self._authed_post(f"my-team/{team_id}/", {"chip": chip, "picks": picks})

    def make_transfers(
        self, entry_id: int, event: int, transfers: list[dict], chip: str | None = None
    ) -> dict:
        """Submits Classic FPL transfers for `entry_id` at gameweek
        `event`. Requires `auth`.

        `transfers` is a list of {"element_in": player_id, "element_out":
        player_id, "purchase_price": int, "selling_price": int} --
        confirmed live (captured via browser DevTools against a real
        account) both prices must be supplied explicitly by the caller,
        not computed server-side: Classic FPL's selling price can differ
        from purchase price under real profit-taking rules when a
        player's price has risen since you bought them, so get the real
        current selling_price for whoever's being transferred out from
        get_editable_team(entry_id)["picks"] -- don't assume it equals
        their current now_cost. Prices are in the same *10 integer units
        used everywhere else in this API (45 = £4.5m), not pre-divided
        floats.

        Unlike get_editable_team/set_lineup_and_captain, `entry_id` and
        `event` go in the request *body*, not the URL -- POST is to a
        plain `transfers/` path, no per-entry path segment at all. `chip`
        is the chip code to play alongside this transfer (e.g.
        "wildcard"), or None -- confirmed live None serializes as JSON
        null, matching a real no-chip transfer.
        """
        body = {"chip": chip, "entry": entry_id, "event": event, "transfers": transfers}
        return self._authed_post("transfers/", body)
