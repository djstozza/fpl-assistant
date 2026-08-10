from unittest.mock import MagicMock

from fpl_assistant.agent.tools import execute_tool
from fpl_assistant.api.client import FPLAPIError


def test_execute_tool_rejects_negative_team_id():
    result = execute_tool("get_my_team", {"team_id": -1}, MagicMock())
    assert "error" in result
    assert "team_id" in result["error"]


def test_execute_tool_rejects_non_integer_id():
    result = execute_tool("get_player_stats", {"player_id": "not-a-number"}, MagicMock())
    assert "error" in result
    assert "must be an integer" in result["error"]


def test_execute_tool_rejects_absurdly_large_id():
    result = execute_tool("get_my_team", {"team_id": 10**12}, MagicMock())
    assert "error" in result


def test_execute_tool_rejects_bool_as_id():
    # bool is a subclass of int in Python -- must not sneak past the integer check.
    result = execute_tool("get_player_stats", {"player_id": True}, MagicMock())
    assert "error" in result


def test_execute_tool_rejects_out_of_range_num_gameweeks():
    result = execute_tool(
        "get_fixtures", {"team_id": 1, "num_gameweeks": 100}, MagicMock()
    )
    assert "error" in result
    assert "num_gameweeks" in result["error"]


def test_execute_tool_rejects_unknown_tool():
    result = execute_tool("delete_everything", {}, MagicMock())
    assert "error" in result
    assert "Unknown tool" in result["error"]


def test_execute_tool_rejects_zero_team_id():
    # 0 is the boundary just below the valid range -- must not be treated
    # as "missing" and silently pass through.
    result = execute_tool("get_my_team", {"team_id": 0}, MagicMock())
    assert "error" in result


def test_execute_tool_rejects_explicit_zero_num_gameweeks(monkeypatch):
    # Regression: `tool_input.get("num_gameweeks") or 5` used to treat an
    # explicit 0 as "not provided" and silently substitute the default of 5,
    # instead of rejecting it as out of range.
    monkeypatch.setattr(
        "fpl_assistant.agent.tools.fpl_tools.get_fixtures",
        lambda team_id, num_gameweeks, client: {"num_gameweeks": num_gameweeks},
    )

    result = execute_tool(
        "get_fixtures", {"team_id": 1, "num_gameweeks": 0}, MagicMock()
    )

    assert "error" in result
    assert "num_gameweeks" in result["error"]


def test_execute_tool_rejects_explicit_zero_limit(monkeypatch):
    # Same falsy-zero regression, for get_price_changes.
    monkeypatch.setattr(
        "fpl_assistant.agent.tools.fpl_tools.get_price_changes",
        lambda client, limit: {"limit": limit},
    )

    result = execute_tool("get_price_changes", {"limit": 0}, MagicMock())

    assert "error" in result
    assert "limit" in result["error"]


def test_execute_tool_accepts_boundary_num_gameweeks(monkeypatch):
    monkeypatch.setattr(
        "fpl_assistant.agent.tools.fpl_tools.get_fixtures",
        lambda team_id, num_gameweeks, client: {"num_gameweeks": num_gameweeks},
    )

    low = execute_tool("get_fixtures", {"team_id": 1, "num_gameweeks": 1}, MagicMock())
    high = execute_tool("get_fixtures", {"team_id": 1, "num_gameweeks": 38}, MagicMock())

    assert low == {"num_gameweeks": 1}
    assert high == {"num_gameweeks": 38}


def test_execute_tool_accepts_boundary_limit(monkeypatch):
    monkeypatch.setattr(
        "fpl_assistant.agent.tools.fpl_tools.get_price_changes",
        lambda client, limit: {"limit": limit},
    )

    low = execute_tool("get_price_changes", {"limit": 1}, MagicMock())
    high = execute_tool("get_price_changes", {"limit": 100}, MagicMock())

    assert low == {"limit": 1}
    assert high == {"limit": 100}


def test_execute_tool_missing_required_field_returns_error_not_crash():
    # Strict schemas should stop this from happening via the model, but the
    # dispatcher must degrade to a tool error rather than raising KeyError
    # and crashing the whole tool-calling loop.
    result = execute_tool("get_my_team", {}, MagicMock())

    assert "error" in result
    assert "team_id" in result["error"]


def test_execute_tool_missing_required_field_for_player_stats():
    result = execute_tool("get_player_stats", {}, MagicMock())

    assert "error" in result
    assert "player_id" in result["error"]


def test_execute_tool_wraps_fpl_api_error(bootstrap_static):
    client = MagicMock()
    client.get_bootstrap_static.side_effect = FPLAPIError("GET failed: 500")

    result = execute_tool("get_price_changes", {"limit": 5}, client)

    assert "error" in result
    assert "FPL API request failed" in result["error"]


def test_execute_tool_get_price_changes_success(bootstrap_static):
    client = MagicMock()
    client.get_bootstrap_static.return_value = bootstrap_static

    result = execute_tool("get_price_changes", {"limit": 5}, client)

    assert "error" not in result
    assert "risers" in result and "fallers" in result


def test_execute_tool_search_strategy_corpus_rejects_empty_query():
    result = execute_tool("search_strategy_corpus", {"query": "   "}, MagicMock(), MagicMock())
    assert "error" in result
    assert "query" in result["error"]


def test_execute_tool_search_strategy_corpus_rejects_missing_query():
    result = execute_tool("search_strategy_corpus", {}, MagicMock(), MagicMock())
    assert "error" in result
    assert "Missing required field" in result["error"]


def test_execute_tool_search_strategy_corpus_reports_unavailable_when_no_retriever():
    result = execute_tool(
        "search_strategy_corpus", {"query": "differentials"}, MagicMock(), None
    )
    assert "error" in result
    assert "not configured" in result["error"]


def test_execute_tool_search_strategy_corpus_wraps_retriever_exceptions():
    retriever = MagicMock()
    retriever.search.side_effect = RuntimeError("connection refused")

    result = execute_tool(
        "search_strategy_corpus", {"query": "differentials"}, MagicMock(), retriever
    )

    assert "error" in result
    assert "connection refused" in result["error"]


def test_execute_tool_search_strategy_corpus_success():
    retriever = MagicMock()
    retriever.search.return_value = [{"source": "a.md", "content": "some strategy text"}]

    result = execute_tool(
        "search_strategy_corpus", {"query": "differentials"}, MagicMock(), retriever
    )

    assert "error" not in result
    assert result["results"] == [{"source": "a.md", "content": "some strategy text"}]
    retriever.search.assert_called_once_with("differentials", limit=5)
