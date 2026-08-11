import pytest

from fpl_assistant.api.client import FPLClient
from fpl_assistant.cache import FileCache


@pytest.fixture
def client(tmp_path):
    """FPLClient with a disposable per-test cache dir."""
    return FPLClient(cache=FileCache(tmp_path / "cache"))


@pytest.fixture
def bootstrap_static():
    return {
        "events": [
            {"id": 1, "is_current": False, "is_next": False, "finished": True},
            {"id": 2, "is_current": True, "is_next": False, "finished": False},
            {"id": 3, "is_current": False, "is_next": True, "finished": False},
        ],
        "teams": [
            {"id": 1, "name": "Arsenal"},
            {"id": 2, "name": "Chelsea"},
        ],
        "elements": [
            {
                "id": 100,
                "web_name": "Saka",
                "first_name": "Bukayo",
                "second_name": "Saka",
                "team": 1,
                "element_type": 3,
                "now_cost": 100,
                "form": "6.5",
                "total_points": 50,
                "minutes": 900,
                "selected_by_percent": "35.2",
                "expected_goals": "5.5",
                "expected_assists": "4.2",
                "cost_change_event": 1,
                "cost_change_start": 2,
                "status": "a",
                "news": "",
                "penalties_order": None,
                "direct_freekicks_order": None,
                "corners_and_indirect_freekicks_order": None,
            },
            {
                "id": 200,
                "web_name": "Palmer",
                "first_name": "Cole",
                "second_name": "Palmer",
                "team": 2,
                "element_type": 3,
                "now_cost": 105,
                "form": "7.0",
                "total_points": 60,
                "minutes": 850,
                "selected_by_percent": "40.1",
                "expected_goals": "6.0",
                "expected_assists": "5.0",
                "cost_change_event": -1,
                "cost_change_start": 0,
                "status": "a",
                "news": "",
                "penalties_order": 1,
                "direct_freekicks_order": None,
                "corners_and_indirect_freekicks_order": None,
            },
        ],
    }
