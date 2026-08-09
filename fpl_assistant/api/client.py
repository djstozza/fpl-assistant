"""Thin wrapper around the classic FPL API (fantasy.premierleague.com/api/).

Covers only the public, no-auth endpoints needed for v1 (read-only squad
viewing, fixture analysis, transfer suggestions). See ARCHITECTURE.md for
the auth-required endpoints that are out of scope until the login-based
stretch goal.
"""

import requests

from fpl_assistant.cache import DEFAULT_CACHE_DIR, FileCache

BASE_URL = "https://fantasy.premierleague.com/api"

# bootstrap-static and fixtures change infrequently (roughly once per
# gameweek, plus intraday price changes); an hour is a reasonable default.
STATIC_TTL_SECONDS = 60 * 60


class FPLAPIError(RuntimeError):
    pass


class FPLClient:
    def __init__(self, cache: FileCache | None = None, session: requests.Session | None = None):
        self.cache = cache or FileCache(DEFAULT_CACHE_DIR)
        self.session = session or requests.Session()

    def _get(self, path: str) -> dict:
        url = f"{BASE_URL}/{path}"
        try:
            response = self.session.get(url, timeout=10)
        except requests.exceptions.RequestException as exc:
            raise FPLAPIError(f"GET {url} failed: {exc}") from exc
        if response.status_code != 200:
            raise FPLAPIError(f"GET {url} failed: {response.status_code} {response.text[:200]}")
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
