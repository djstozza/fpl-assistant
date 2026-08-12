from unittest.mock import MagicMock

from fpl_assistant.agent.tools import execute_tool
from fpl_assistant.api.client import FPLAPIError
from fpl_assistant.api.draft_client import DraftAPIError
from fpl_assistant.classic import optimize as classic_optimize
from fpl_assistant.draft import recommend as draft_recommend
from fpl_assistant.draft import state as draft_state
from fpl_assistant.draft import trade as draft_trade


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


def test_execute_tool_get_draft_recommendation_success(monkeypatch):
    captured = {}

    def fake_recommend(
        seed_position, league_size, current_roster, drafted_players, max_per_club, client, draft_client
    ):
        captured.update(
            seed_position=seed_position,
            league_size=league_size,
            current_roster=current_roster,
            drafted_players=drafted_players,
            max_per_club=max_per_club,
        )
        return [{"round": 1, "overall_pick": 1, "targets": []}]

    monkeypatch.setattr(draft_recommend, "get_draft_recommendation", fake_recommend)

    result = execute_tool(
        "get_draft_recommendation",
        {"seed_position": 3, "league_size": 10, "current_roster": [], "drafted_players": [], "max_per_club": 3},
        MagicMock(),
    )

    assert "error" not in result
    assert result["recommendations"] == [{"round": 1, "overall_pick": 1, "targets": []}]
    assert captured == {
        "seed_position": 3,
        "league_size": 10,
        "current_roster": [],
        "drafted_players": [],
        "max_per_club": 3,
    }


def test_execute_tool_get_draft_recommendation_defaults_optional_fields(monkeypatch):
    captured = {}

    def fake_recommend(
        seed_position, league_size, current_roster, drafted_players, max_per_club, client, draft_client
    ):
        captured.update(current_roster=current_roster, drafted_players=drafted_players, max_per_club=max_per_club)
        return []

    monkeypatch.setattr(draft_recommend, "get_draft_recommendation", fake_recommend)

    result = execute_tool(
        "get_draft_recommendation", {"seed_position": 1, "league_size": 8}, MagicMock()
    )

    assert "error" not in result
    # Draft's real default is "unconstrained" (SQUAD_SIZE=15), not Classic
    # FPL's 3-per-club rule -- see draft/constraints.py's DEFAULT_MAX_PER_CLUB.
    assert captured == {"current_roster": [], "drafted_players": [], "max_per_club": 15}


def test_execute_tool_get_draft_recommendation_rejects_missing_required_fields():
    result = execute_tool("get_draft_recommendation", {"league_size": 10}, MagicMock())
    assert "error" in result
    assert "seed_position" in result["error"]


def test_execute_tool_get_draft_recommendation_rejects_non_list_current_roster():
    result = execute_tool(
        "get_draft_recommendation",
        {"seed_position": 1, "league_size": 10, "current_roster": "not-a-list"},
        MagicMock(),
    )
    assert "error" in result
    assert "current_roster" in result["error"]


def test_execute_tool_get_draft_recommendation_rejects_current_roster_with_non_integer_items():
    result = execute_tool(
        "get_draft_recommendation",
        {"seed_position": 1, "league_size": 10, "current_roster": [1, "two", 3]},
        MagicMock(),
    )
    assert "error" in result
    assert "current_roster" in result["error"]


def test_execute_tool_get_draft_recommendation_rejects_bool_in_current_roster():
    # bool is a subclass of int -- must not sneak past the integer check.
    result = execute_tool(
        "get_draft_recommendation",
        {"seed_position": 1, "league_size": 10, "current_roster": [1, True]},
        MagicMock(),
    )
    assert "error" in result
    assert "current_roster" in result["error"]


def test_execute_tool_get_draft_recommendation_rejects_non_list_drafted_players():
    result = execute_tool(
        "get_draft_recommendation",
        {"seed_position": 1, "league_size": 10, "drafted_players": {"not": "a list"}},
        MagicMock(),
    )
    assert "error" in result
    assert "drafted_players" in result["error"]


def test_execute_tool_get_draft_recommendation_rejects_league_size_out_of_range():
    result = execute_tool(
        "get_draft_recommendation", {"seed_position": 1, "league_size": 1}, MagicMock()
    )
    assert "error" in result
    assert "league_size" in result["error"]


def test_execute_tool_get_draft_recommendation_wraps_domain_value_error(monkeypatch):
    def fake_recommend(*args, **kwargs):
        raise ValueError("seed_position must be between 1 and league_size (10), got 15")

    monkeypatch.setattr(draft_recommend, "get_draft_recommendation", fake_recommend)

    result = execute_tool(
        "get_draft_recommendation", {"seed_position": 15, "league_size": 10}, MagicMock()
    )

    assert "error" in result
    assert "seed_position must be between 1 and league_size" in result["error"]


def test_execute_tool_search_strategy_corpus_success():
    retriever = MagicMock()
    retriever.search.return_value = [{"source": "a.md", "content": "some strategy text"}]

    result = execute_tool(
        "search_strategy_corpus", {"query": "differentials"}, MagicMock(), retriever
    )

    assert "error" not in result
    assert result["results"] == [{"source": "a.md", "content": "some strategy text"}]
    retriever.search.assert_called_once_with("differentials", limit=5)


def test_execute_tool_get_classic_squad_recommendation_success(monkeypatch):
    captured = {}

    def fake_optimize(budget, max_per_club, must_include, client):
        captured.update(budget=budget, max_per_club=max_per_club, must_include=must_include)
        return {"squad": [], "total_cost": 0.0, "starting_xi_projected_points": 0.0, "budget": budget, "max_per_club": max_per_club}

    monkeypatch.setattr(classic_optimize, "get_classic_squad_recommendation", fake_optimize)

    result = execute_tool(
        "get_classic_squad_recommendation",
        {"budget": 95.0, "max_per_club": 2, "must_include": [411]},
        MagicMock(),
    )

    assert "error" not in result
    assert captured == {"budget": 95.0, "max_per_club": 2, "must_include": [411]}


def test_execute_tool_get_classic_squad_recommendation_defaults_optional_fields(monkeypatch):
    captured = {}

    def fake_optimize(budget, max_per_club, must_include, client):
        captured.update(budget=budget, max_per_club=max_per_club, must_include=must_include)
        return {"squad": []}

    monkeypatch.setattr(classic_optimize, "get_classic_squad_recommendation", fake_optimize)

    result = execute_tool("get_classic_squad_recommendation", {}, MagicMock())

    assert "error" not in result
    assert captured == {
        "budget": classic_optimize.DEFAULT_BUDGET,
        "max_per_club": 3,
        "must_include": [],
    }


def test_execute_tool_get_classic_squad_recommendation_rejects_non_list_must_include():
    result = execute_tool(
        "get_classic_squad_recommendation", {"must_include": "not-a-list"}, MagicMock()
    )
    assert "error" in result
    assert "must_include" in result["error"]


def test_execute_tool_get_classic_squad_recommendation_rejects_non_integer_must_include_items():
    result = execute_tool(
        "get_classic_squad_recommendation", {"must_include": [411, "haaland"]}, MagicMock()
    )
    assert "error" in result
    assert "must_include" in result["error"]


def test_execute_tool_get_classic_squad_recommendation_rejects_bool_in_must_include():
    result = execute_tool(
        "get_classic_squad_recommendation", {"must_include": [411, True]}, MagicMock()
    )
    assert "error" in result
    assert "must_include" in result["error"]


def test_execute_tool_get_classic_squad_recommendation_rejects_non_numeric_budget():
    result = execute_tool(
        "get_classic_squad_recommendation", {"budget": "a lot"}, MagicMock()
    )
    assert "error" in result
    assert "budget" in result["error"]


def test_execute_tool_get_classic_squad_recommendation_rejects_budget_out_of_range():
    result = execute_tool(
        "get_classic_squad_recommendation", {"budget": 0.0}, MagicMock()
    )
    assert "error" in result
    assert "budget" in result["error"]


def test_execute_tool_get_classic_squad_recommendation_rejects_bool_as_budget():
    # bool is a subclass of int -- must not sneak past the numeric check.
    result = execute_tool(
        "get_classic_squad_recommendation", {"budget": True}, MagicMock()
    )
    assert "error" in result
    assert "budget" in result["error"]


def test_execute_tool_get_classic_squad_recommendation_rejects_max_per_club_out_of_range():
    result = execute_tool(
        "get_classic_squad_recommendation", {"max_per_club": 0}, MagicMock()
    )
    assert "error" in result
    assert "max_per_club" in result["error"]


def test_execute_tool_get_classic_squad_recommendation_wraps_domain_value_error(monkeypatch):
    def fake_optimize(*args, **kwargs):
        raise ValueError("No legal 15-man squad fits budget=1.0, max_per_club=3")

    monkeypatch.setattr(classic_optimize, "get_classic_squad_recommendation", fake_optimize)

    result = execute_tool(
        "get_classic_squad_recommendation", {"budget": 1.0}, MagicMock()
    )

    assert "error" in result
    assert "No legal 15-man squad fits" in result["error"]


def test_execute_tool_search_players_success(monkeypatch):
    monkeypatch.setattr(
        "fpl_assistant.agent.tools.fpl_tools.search_players",
        lambda query, client, limit: {"query": query, "matches": [{"player_id": 411, "name": "Haaland"}]},
    )

    result = execute_tool("search_players", {"query": "haaland", "limit": 10}, MagicMock())

    assert "error" not in result
    assert result["matches"] == [{"player_id": 411, "name": "Haaland"}]


def test_execute_tool_search_players_rejects_empty_query():
    result = execute_tool("search_players", {"query": "   "}, MagicMock())
    assert "error" in result
    assert "query" in result["error"]


def test_execute_tool_search_players_rejects_missing_query():
    result = execute_tool("search_players", {}, MagicMock())
    assert "error" in result
    assert "Missing required field" in result["error"]


def test_execute_tool_search_players_defaults_limit(monkeypatch):
    captured = {}

    def fake_search(query, client, limit):
        captured.update(query=query, limit=limit)
        return {"query": query, "matches": []}

    monkeypatch.setattr("fpl_assistant.agent.tools.fpl_tools.search_players", fake_search)

    result = execute_tool("search_players", {"query": "haaland"}, MagicMock())

    assert "error" not in result
    assert captured == {"query": "haaland", "limit": 10}


def test_execute_tool_search_players_rejects_limit_out_of_range():
    result = execute_tool("search_players", {"query": "haaland", "limit": 0}, MagicMock())
    assert "error" in result
    assert "limit" in result["error"]


def test_execute_tool_evaluate_squad_success(monkeypatch):
    captured = {}

    def fake_evaluate(player_ids, client):
        captured["player_ids"] = player_ids
        return {"squad": [], "total_cost": 100.0, "starting_xi_projected_points": 2000.0}

    monkeypatch.setattr(classic_optimize, "evaluate_squad", fake_evaluate)

    result = execute_tool(
        "evaluate_squad", {"player_ids": list(range(1, 16))}, MagicMock()
    )

    assert "error" not in result
    assert captured["player_ids"] == list(range(1, 16))


def test_execute_tool_evaluate_squad_rejects_non_list_player_ids():
    result = execute_tool("evaluate_squad", {"player_ids": "not-a-list"}, MagicMock())
    assert "error" in result
    assert "player_ids" in result["error"]


def test_execute_tool_evaluate_squad_rejects_non_integer_player_ids():
    result = execute_tool(
        "evaluate_squad", {"player_ids": [1, 2, "three"]}, MagicMock()
    )
    assert "error" in result
    assert "player_ids" in result["error"]


def test_execute_tool_evaluate_squad_rejects_bool_in_player_ids():
    result = execute_tool("evaluate_squad", {"player_ids": [1, True]}, MagicMock())
    assert "error" in result
    assert "player_ids" in result["error"]


def test_execute_tool_evaluate_squad_missing_required_field():
    result = execute_tool("evaluate_squad", {}, MagicMock())
    assert "error" in result
    assert "Missing required field" in result["error"]


def test_execute_tool_evaluate_squad_wraps_domain_value_error(monkeypatch):
    def fake_evaluate(*args, **kwargs):
        raise ValueError("player_ids must have exactly 15 players, got 14")

    monkeypatch.setattr(classic_optimize, "evaluate_squad", fake_evaluate)

    result = execute_tool("evaluate_squad", {"player_ids": list(range(1, 15))}, MagicMock())

    assert "error" in result
    assert "must have exactly 15 players" in result["error"]


def test_execute_tool_get_draft_state_success(monkeypatch):
    captured = {}

    def fake_get_draft_state(league_id, my_entry_id, draft_client, client):
        captured.update(league_id=league_id, my_entry_id=my_entry_id)
        return {"league_id": league_id, "drafted_players": [], "managers": []}

    monkeypatch.setattr(draft_state, "get_draft_state", fake_get_draft_state)

    result = execute_tool("get_draft_state", {"league_id": 1, "my_entry_id": None}, MagicMock())

    assert "error" not in result
    assert captured == {"league_id": 1, "my_entry_id": None}


def test_execute_tool_get_draft_state_passes_my_entry_id_through(monkeypatch):
    captured = {}

    def fake_get_draft_state(league_id, my_entry_id, draft_client, client):
        captured.update(league_id=league_id, my_entry_id=my_entry_id)
        return {"league_id": league_id}

    monkeypatch.setattr(draft_state, "get_draft_state", fake_get_draft_state)

    result = execute_tool("get_draft_state", {"league_id": 1, "my_entry_id": 42}, MagicMock())

    assert "error" not in result
    assert captured == {"league_id": 1, "my_entry_id": 42}


def test_execute_tool_get_draft_state_rejects_invalid_league_id():
    result = execute_tool("get_draft_state", {"league_id": -1, "my_entry_id": None}, MagicMock())
    assert "error" in result
    assert "league_id" in result["error"]


def test_execute_tool_get_draft_state_rejects_invalid_my_entry_id():
    result = execute_tool("get_draft_state", {"league_id": 1, "my_entry_id": -1}, MagicMock())
    assert "error" in result
    assert "my_entry_id" in result["error"]


def test_execute_tool_get_draft_state_missing_required_field():
    result = execute_tool("get_draft_state", {"my_entry_id": None}, MagicMock())
    assert "error" in result
    assert "Missing required field" in result["error"]


def test_execute_tool_get_draft_state_wraps_domain_value_error(monkeypatch):
    def fake_get_draft_state(*args, **kwargs):
        raise ValueError("my_entry_id 999 is not a manager in league 1")

    monkeypatch.setattr(draft_state, "get_draft_state", fake_get_draft_state)

    result = execute_tool("get_draft_state", {"league_id": 1, "my_entry_id": 999}, MagicMock())

    assert "error" in result
    assert "is not a manager in league" in result["error"]


def test_execute_tool_get_draft_state_wraps_draft_api_error(monkeypatch):
    def fake_get_draft_state(*args, **kwargs):
        raise DraftAPIError("GET failed: 404", status_code=404)

    monkeypatch.setattr(draft_state, "get_draft_state", fake_get_draft_state)

    result = execute_tool("get_draft_state", {"league_id": 1, "my_entry_id": None}, MagicMock())

    assert "error" in result
    assert "Draft API request failed" in result["error"]


def test_execute_tool_get_draft_state_passes_draft_client_through(monkeypatch):
    captured = {}
    sentinel_draft_client = object()

    def fake_get_draft_state(league_id, my_entry_id, draft_client, client):
        captured["draft_client"] = draft_client
        return {}

    monkeypatch.setattr(draft_state, "get_draft_state", fake_get_draft_state)

    execute_tool(
        "get_draft_state",
        {"league_id": 1, "my_entry_id": None},
        MagicMock(),
        draft_client=sentinel_draft_client,
    )

    assert captured["draft_client"] is sentinel_draft_client


def test_execute_tool_get_draft_recommendation_passes_draft_client_through(monkeypatch):
    captured = {}
    sentinel_draft_client = object()

    def fake_recommend(
        seed_position, league_size, current_roster, drafted_players, max_per_club, client, draft_client
    ):
        captured["draft_client"] = draft_client
        return []

    monkeypatch.setattr(draft_recommend, "get_draft_recommendation", fake_recommend)

    execute_tool(
        "get_draft_recommendation",
        {"seed_position": 1, "league_size": 8},
        MagicMock(),
        draft_client=sentinel_draft_client,
    )

    assert captured["draft_client"] is sentinel_draft_client


def test_execute_tool_evaluate_trade_success(monkeypatch):
    captured = {}

    def fake_evaluate_trade(
        players_out, players_in, current_roster, league_size, max_per_club, client, draft_client
    ):
        captured.update(
            players_out=players_out,
            players_in=players_in,
            current_roster=current_roster,
            league_size=league_size,
            max_per_club=max_per_club,
        )
        return {"vor_delta": 12.5}

    monkeypatch.setattr(draft_trade, "evaluate_trade", fake_evaluate_trade)

    result = execute_tool(
        "evaluate_trade",
        {
            "players_out": [1],
            "players_in": [2],
            "current_roster": [1, 3, 4],
            "league_size": 8,
            "max_per_club": 15,
        },
        MagicMock(),
    )

    assert "error" not in result
    assert result == {"vor_delta": 12.5}
    assert captured == {
        "players_out": [1],
        "players_in": [2],
        "current_roster": [1, 3, 4],
        "league_size": 8,
        "max_per_club": 15,
    }


def test_execute_tool_evaluate_trade_defaults_max_per_club_to_unconstrained(monkeypatch):
    captured = {}

    def fake_evaluate_trade(
        players_out, players_in, current_roster, league_size, max_per_club, client, draft_client
    ):
        captured["max_per_club"] = max_per_club
        return {}

    monkeypatch.setattr(draft_trade, "evaluate_trade", fake_evaluate_trade)

    execute_tool(
        "evaluate_trade",
        {"players_out": [1], "players_in": [2], "current_roster": [1, 3, 4], "league_size": 8},
        MagicMock(),
    )

    # Draft's real default is "unconstrained" (SQUAD_SIZE=15), not Classic
    # FPL's 3-per-club rule.
    assert captured["max_per_club"] == 15


def test_execute_tool_evaluate_trade_rejects_non_list_players_out():
    result = execute_tool(
        "evaluate_trade",
        {
            "players_out": "not-a-list",
            "players_in": [2],
            "current_roster": [1, 3, 4],
            "league_size": 8,
        },
        MagicMock(),
    )
    assert "error" in result
    assert "players_out" in result["error"]


def test_execute_tool_evaluate_trade_rejects_bool_in_players_in():
    result = execute_tool(
        "evaluate_trade",
        {
            "players_out": [1],
            "players_in": [True],
            "current_roster": [1, 3, 4],
            "league_size": 8,
        },
        MagicMock(),
    )
    assert "error" in result
    assert "players_in" in result["error"]


def test_execute_tool_evaluate_trade_wraps_domain_value_error(monkeypatch):
    def fake_evaluate_trade(*args, **kwargs):
        raise ValueError("players_out contains players not on current_roster: [2]")

    monkeypatch.setattr(draft_trade, "evaluate_trade", fake_evaluate_trade)

    result = execute_tool(
        "evaluate_trade",
        {"players_out": [2], "players_in": [3], "current_roster": [1], "league_size": 8},
        MagicMock(),
    )

    assert "error" in result
    assert "players_out contains players not on current_roster" in result["error"]


def test_execute_tool_evaluate_trade_passes_draft_client_through(monkeypatch):
    captured = {}
    sentinel_draft_client = object()

    def fake_evaluate_trade(
        players_out, players_in, current_roster, league_size, max_per_club, client, draft_client
    ):
        captured["draft_client"] = draft_client
        return {}

    monkeypatch.setattr(draft_trade, "evaluate_trade", fake_evaluate_trade)

    execute_tool(
        "evaluate_trade",
        {"players_out": [1], "players_in": [2], "current_roster": [1, 3, 4], "league_size": 8},
        MagicMock(),
        draft_client=sentinel_draft_client,
    )

    assert captured["draft_client"] is sentinel_draft_client
