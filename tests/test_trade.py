from unittest.mock import MagicMock

import pytest

from fpl_assistant.draft.constraints import SQUAD_SLOTS
from fpl_assistant.draft.trade import evaluate_trade


def player(player_id, name, position, team, vor, draft_rank=None, price_value_note=None):
    return {
        "player_id": player_id,
        "name": name,
        "position": position,
        "team": team,
        "price": 5.0,
        "last_season_points": vor,
        "projected_points": vor,
        "high_variance": False,
        "vor": vor,
        "draft_rank": draft_rank,
        "price_value_note": price_value_note,
    }


def build_full_squad_pool():
    """A legal, full 15-player pool (ids 1-15, one of each squad slot,
    each on a distinct club), plus one "free agent" per position (ids
    16-19, draft_rank=1) not on anyone's roster -- available to trade in.
    """
    pool = []
    player_id = 1
    for position, slots in SQUAD_SLOTS.items():
        for i in range(slots):
            pool.append(
                player(player_id, f"{position}{i}", position, f"{position}Club{i}", 100 - i)
            )
            player_id += 1
    for position in SQUAD_SLOTS:
        pool.append(
            player(player_id, f"Free{position}", position, f"Free{position}Club", 50, draft_rank=1)
        )
        player_id += 1
    return pool


def patch_pool(monkeypatch, pool):
    monkeypatch.setattr(
        "fpl_assistant.draft.trade.get_valuations_with_vor",
        lambda league_size, client=None, draft_client=None: pool,
    )
    monkeypatch.setattr("fpl_assistant.draft.trade.DraftClient", lambda: MagicMock())


def full_roster_ids():
    return list(range(1, 16))


def test_evaluate_trade_computes_vor_delta_for_like_for_like_swap(monkeypatch):
    pool = build_full_squad_pool()
    patch_pool(monkeypatch, pool)

    result = evaluate_trade(
        players_out=[8],  # MID0, vor=100
        players_in=[18],  # FreeMID, vor=50, draft_rank=1
        current_roster=full_roster_ids(),
        league_size=1,
        client=MagicMock(),
    )

    assert result["vor_out_total"] == 100
    assert result["vor_in_total"] == 50
    assert result["vor_delta"] == -50
    assert result["draft_rank_out_avg"] is None
    assert result["draft_rank_in_avg"] == 1
    assert result["roster_legal_after_trade"] is True
    assert result["position_counts_after_trade"]["MID"] == 5


def test_evaluate_trade_averages_draft_rank_across_multiple_traded_players(monkeypatch):
    pool = [
        player(1, "A", "MID", "ClubA", 100, draft_rank=10),
        player(2, "B", "MID", "ClubB", 90, draft_rank=20),
        player(3, "C", "MID", "ClubC", 80, draft_rank=4),
        player(4, "D", "MID", "ClubD", 70, draft_rank=6),
        player(5, "E", "GKP", "ClubE", 50),
        player(6, "F", "GKP", "ClubF", 40),
        player(7, "G", "DEF", "ClubG", 30),
        player(8, "H", "DEF", "ClubH", 20),
        player(9, "I", "DEF", "ClubI", 10),
        player(10, "J", "DEF", "ClubJ", 5),
        player(11, "K", "DEF", "ClubK", 3),
        player(12, "L", "FWD", "ClubL", 2),
        player(13, "M", "FWD", "ClubM", 1),
        player(14, "N", "FWD", "ClubN", 0),
        player(15, "O", "MID", "ClubO", -1),
        player(16, "FreeIn1", "MID", "ClubP", 60, draft_rank=4),
        player(17, "FreeIn2", "MID", "ClubQ", 55, draft_rank=6),
    ]
    patch_pool(monkeypatch, pool)

    result = evaluate_trade(
        players_out=[1, 2],
        players_in=[16, 17],
        current_roster=list(range(1, 16)),
        league_size=1,
        client=MagicMock(),
    )

    assert result["vor_out_total"] == 190
    assert result["vor_in_total"] == 115
    assert result["vor_delta"] == -75
    assert result["draft_rank_out_avg"] == 15
    assert result["draft_rank_in_avg"] == 5
    assert result["roster_legal_after_trade"] is True


def test_evaluate_trade_vor_delta_none_when_incoming_player_has_no_projection(monkeypatch):
    pool = build_full_squad_pool()
    for p in pool:
        if p["player_id"] == 18:
            p["vor"] = None
    patch_pool(monkeypatch, pool)

    result = evaluate_trade(
        players_out=[8],
        players_in=[18],
        current_roster=full_roster_ids(),
        league_size=1,
        client=MagicMock(),
    )

    assert result["vor_out_total"] == 100
    assert result["vor_in_total"] is None
    assert result["vor_delta"] is None


def test_evaluate_trade_surfaces_price_value_note_on_traded_players(monkeypatch):
    pool = build_full_squad_pool()
    note = "Priced like a lesser player after an injury-disrupted season."
    for p in pool:
        if p["player_id"] == 8:
            p["price_value_note"] = note
    patch_pool(monkeypatch, pool)

    result = evaluate_trade(
        players_out=[8],
        players_in=[18],
        current_roster=full_roster_ids(),
        league_size=1,
        client=MagicMock(),
    )

    assert result["players_out"][0]["price_value_note"] == note
    assert result["players_in"][0]["price_value_note"] is None


def test_evaluate_trade_flags_illegal_resulting_roster_without_raising(monkeypatch):
    pool = [
        player(1, "GKP_a", "GKP", "ClubA", 50),
        player(2, "GKP_b", "GKP", "ClubB", 40),
        player(3, "DEF_a", "DEF", "ClubA", 30),
        player(4, "DEF_b", "DEF", "ClubC", 25),
        player(5, "DEF_c", "DEF", "ClubD", 20),
        player(6, "MID_a", "MID", "ClubA", 15),
        player(7, "Incoming", "DEF", "ClubA", 10),
    ]
    patch_pool(monkeypatch, pool)
    current_roster = [1, 3, 4, 5, 6]  # ClubA count = 3 (GKP_a, DEF_a, MID_a): at the limit already

    result = evaluate_trade(
        players_out=[4],  # DEF_b, ClubC
        players_in=[7],  # Incoming, ClubA -> ClubA count becomes 4
        current_roster=current_roster,
        league_size=1,
        max_per_club=3,  # Draft's real default is unconstrained -- opt into a cap for this test
        client=MagicMock(),
    )

    assert result["roster_legal_after_trade"] is False
    assert "ClubA" in result["roster_legality_error"]


def test_evaluate_trade_rejects_players_out_not_owned(monkeypatch):
    pool = build_full_squad_pool()
    patch_pool(monkeypatch, pool)

    with pytest.raises(ValueError, match="not on current_roster"):
        evaluate_trade(
            players_out=[18],
            players_in=[8],
            current_roster=full_roster_ids(),
            league_size=1,
            client=MagicMock(),
        )


def test_evaluate_trade_rejects_players_in_already_owned(monkeypatch):
    pool = build_full_squad_pool()
    patch_pool(monkeypatch, pool)

    with pytest.raises(ValueError, match="already on current_roster"):
        evaluate_trade(
            players_out=[9],
            players_in=[8],
            current_roster=full_roster_ids(),
            league_size=1,
            client=MagicMock(),
        )


def test_evaluate_trade_rejects_overlap_between_out_and_in(monkeypatch):
    pool = build_full_squad_pool()
    patch_pool(monkeypatch, pool)

    with pytest.raises(ValueError, match="overlap"):
        evaluate_trade(
            players_out=[8, 9],
            players_in=[9, 18],
            current_roster=full_roster_ids(),
            league_size=1,
            client=MagicMock(),
        )


def test_evaluate_trade_rejects_duplicate_players_out(monkeypatch):
    pool = build_full_squad_pool()
    patch_pool(monkeypatch, pool)

    with pytest.raises(ValueError, match="players_out contains duplicate"):
        evaluate_trade(
            players_out=[8, 8],
            players_in=[18],
            current_roster=full_roster_ids(),
            league_size=1,
            client=MagicMock(),
        )


def test_evaluate_trade_rejects_duplicate_players_in(monkeypatch):
    pool = build_full_squad_pool()
    patch_pool(monkeypatch, pool)

    with pytest.raises(ValueError, match="players_in contains duplicate"):
        evaluate_trade(
            players_out=[8],
            players_in=[18, 18],
            current_roster=full_roster_ids(),
            league_size=1,
            client=MagicMock(),
        )


def test_evaluate_trade_rejects_unknown_player_id_in_current_roster(monkeypatch):
    pool = build_full_squad_pool()
    patch_pool(monkeypatch, pool)

    with pytest.raises(ValueError, match="unknown player_id"):
        evaluate_trade(
            players_out=[8],
            players_in=[18],
            current_roster=[999],
            league_size=1,
            client=MagicMock(),
        )


def test_evaluate_trade_rejects_non_positive_league_size():
    with pytest.raises(ValueError, match="league_size must be positive"):
        evaluate_trade(
            players_out=[8], players_in=[18], current_roster=[], league_size=0, client=MagicMock()
        )
