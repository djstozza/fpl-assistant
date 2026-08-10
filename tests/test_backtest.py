from unittest.mock import MagicMock

from fpl_assistant.cache import FileCache
from fpl_assistant.draft.backtest import (
    _correlation,
    get_backtest_pairs,
    print_report,
    score_backtest,
)

TEAMS = [{"id": 1, "name": "Arsenal"}]


def element(id_, name, element_type, now_cost):
    return {"id": id_, "web_name": name, "team": 1, "element_type": element_type, "now_cost": now_cost}


def history_entry(season_name, total_points):
    return {"season_name": season_name, "total_points": total_points}


def make_client(elements, summaries):
    """summaries: {player_id: history_past list}"""
    client = MagicMock()
    client.get_bootstrap_static.return_value = {"teams": TEAMS, "elements": elements}
    client.get_element_summary.side_effect = lambda pid: {
        "history_past": summaries.get(pid, [])
    }
    return client


# -- _correlation -------------------------------------------------------


def test_correlation_perfect_positive():
    pairs = [(1, 10), (2, 20), (3, 30), (4, 40)]
    assert _correlation(pairs) > 0.999


def test_correlation_perfect_negative():
    pairs = [(1, 40), (2, 30), (3, 20), (4, 10)]
    assert _correlation(pairs) < -0.999


def test_correlation_no_x_variance_returns_zero():
    pairs = [(5, 10), (5, 20), (5, 30)]
    assert _correlation(pairs) == 0.0


def test_correlation_fewer_than_two_pairs_returns_zero():
    assert _correlation([]) == 0.0
    assert _correlation([(1, 2)]) == 0.0


# -- score_backtest -------------------------------------------------------


def pair(player_id, prior, actual, position="MID"):
    return {
        "player_id": player_id,
        "name": f"P{player_id}",
        "team": "Arsenal",
        "position": position,
        "prior_season": "2024/25",
        "prior_points": prior,
        "actual_season": "2025/26",
        "actual_points": actual,
    }


def test_score_backtest_empty_returns_zeroed_stats():
    result = score_backtest([])
    assert result["n"] == 0
    assert result["correlation"] == 0.0
    assert result["top_n_overlap"] == 0


def test_score_backtest_computes_mae_and_rmse():
    pairs = [pair(1, 100, 90), pair(2, 50, 60)]  # errors: -10, +10

    result = score_backtest(pairs, top_n=2)

    assert result["n"] == 2
    assert result["mean_absolute_error"] == 10.0
    assert result["rmse"] == 10.0


def test_score_backtest_top_n_overlap_counts_players_who_stayed_top():
    pairs = [
        pair(1, 100, 90),  # top by prior AND top by actual
        pair(2, 90, 95),  # top by prior AND top by actual
        pair(3, 10, 100),  # not top by prior, but top by actual
        pair(4, 5, 5),  # not top by either
    ]

    result = score_backtest(pairs, top_n=2)

    # top-2 by prior: players 1, 2. top-2 by actual: players 3, 2.
    # overlap = {1, 2} & {3, 2} = {2} -> 1
    assert result["top_n_overlap"] == 1
    assert result["top_n_overlap_pct"] == 0.5


def test_score_backtest_top_n_clamped_to_available_pairs():
    pairs = [pair(1, 100, 90), pair(2, 50, 60)]

    result = score_backtest(pairs, top_n=50)

    assert result["top_n"] == 2


# -- get_backtest_pairs -------------------------------------------------------


def test_get_backtest_pairs_skips_players_with_fewer_than_two_seasons():
    elements = [element(1, "NoHistory", 3, 100), element(2, "OneSeason", 3, 90)]
    summaries = {
        1: [],
        2: [history_entry("2025/26", 150)],
    }
    client = make_client(elements, summaries)

    result = get_backtest_pairs(client=client, cache=MagicMock(get_or_fetch=lambda key, fn, ttl: fn()))

    assert result == []


def test_get_backtest_pairs_uses_last_two_seasons():
    elements = [element(1, "Veteran", 3, 100)]
    summaries = {
        1: [
            history_entry("2022/23", 50),
            history_entry("2023/24", 80),
            history_entry("2024/25", 120),
            history_entry("2025/26", 140),
        ]
    }
    client = make_client(elements, summaries)

    result = get_backtest_pairs(client=client, cache=MagicMock(get_or_fetch=lambda key, fn, ttl: fn()))

    assert len(result) == 1
    assert result[0]["prior_season"] == "2024/25"
    assert result[0]["prior_points"] == 120
    assert result[0]["actual_season"] == "2025/26"
    assert result[0]["actual_points"] == 140
    assert result[0]["name"] == "Veteran"
    assert result[0]["team"] == "Arsenal"
    assert result[0]["position"] == "MID"


def test_get_backtest_pairs_respects_sample_size_sorted_by_price():
    elements = [
        element(1, "Cheap", 3, 50),
        element(2, "Expensive", 3, 150),
        element(3, "Mid", 3, 100),
    ]
    summaries = {
        pid: [history_entry("2024/25", 100), history_entry("2025/26", 110)] for pid in (1, 2, 3)
    }
    client = make_client(elements, summaries)

    result = get_backtest_pairs(
        client=client,
        cache=MagicMock(get_or_fetch=lambda key, fn, ttl: fn()),
        sample_size_per_position=2,
    )

    assert {r["name"] for r in result} == {"Expensive", "Mid"}


def test_get_backtest_pairs_samples_within_each_position_independently():
    # Regression: sampling "top N by price globally" would leave cheap
    # positions (e.g. GKP, always priced below outfield players)
    # essentially unsampled. Each position must get its own top-N.
    elements = [
        element(1, "ExpensiveFWD", 4, 150),
        element(2, "MidFWD", 4, 120),
        element(3, "CheapGKP", 1, 45),  # cheaper than every FWD above
    ]
    summaries = {
        pid: [history_entry("2024/25", 100), history_entry("2025/26", 110)] for pid in (1, 2, 3)
    }
    client = make_client(elements, summaries)

    result = get_backtest_pairs(
        client=client,
        cache=MagicMock(get_or_fetch=lambda key, fn, ttl: fn()),
        sample_size_per_position=1,
    )

    # Top-1 FWD (ExpensiveFWD) and top-1 GKP (CheapGKP, the only one) --
    # not just the top-1 globally, which would exclude the GKP entirely.
    assert {r["name"] for r in result} == {"ExpensiveFWD", "CheapGKP"}


def test_get_backtest_pairs_uses_the_cache_not_a_fresh_fetch_every_time():
    elements = [element(1, "Veteran", 3, 100)]
    summaries = {1: [history_entry("2024/25", 120), history_entry("2025/26", 140)]}
    client = make_client(elements, summaries)

    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as tmp:
        cache = FileCache(Path(tmp))
        get_backtest_pairs(client=client, cache=cache)
        get_backtest_pairs(client=client, cache=cache)

    assert client.get_element_summary.call_count == 1


# -- print_report -------------------------------------------------------


def test_print_report_handles_empty_pairs_without_crashing(capsys):
    print_report([])
    assert "No backtest pairs available" in capsys.readouterr().out


def test_print_report_prints_overall_and_per_position_stats(capsys):
    pairs = [
        pair(1, 100, 90, position="GKP"),
        pair(2, 150, 140, position="FWD"),
    ]

    print_report(pairs)

    output = capsys.readouterr().out
    assert "Overall (n=2)" in output
    assert "GKP" in output
    assert "FWD" in output
