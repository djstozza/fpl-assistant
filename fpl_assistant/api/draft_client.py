"""Thin wrapper around the FPL Draft API (draft.premierleague.com/api/) --
a separate backend from the classic game's fantasy.premierleague.com/api/
(see fpl_assistant/api/client.py), confirmed live against a real league
(ARCHITECTURE.md's "Draft API" auth notes): public, no login required for
any of these endpoints.

Deliberately not cached (unlike FPLClient's bootstrap-static/fixtures):
during an active draft, element-status changes every pick, sometimes
seconds apart -- serving a stale cached snapshot would be actively wrong
for the "who's still available" use case this exists for, not just
suboptimal.
"""

import requests

BASE_URL = "https://draft.premierleague.com/api"


class DraftAPIError(RuntimeError):
    def __init__(self, message: str, status_code: int | None = None):
        super().__init__(message)
        self.status_code = status_code


class DraftClient:
    def __init__(self, session: requests.Session | None = None):
        self.session = session or requests.Session()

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
