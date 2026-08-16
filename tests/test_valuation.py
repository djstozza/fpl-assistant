from unittest.mock import MagicMock

import pytest

from fpl_assistant.draft.valuation import _fit_linear, get_player_valuations

PRE_SEASON_EVENTS = [
    {"id": 1, "is_current": False, "is_next": True, "finished": False},
    {"id": 2, "is_current": False, "is_next": False, "finished": False},
]

IN_SEASON_EVENTS = [
    {"id": 1, "is_current": False, "is_next": False, "finished": True},
    {"id": 2, "is_current": True, "is_next": False, "finished": False},
]

TEAMS = [{"id": 1, "name": "Arsenal"}, {"id": 2, "name": "Chelsea"}]


def make_client(events, elements):
    client = MagicMock()
    client.get_bootstrap_static.return_value = {
        "events": events,
        "teams": TEAMS,
        "elements": elements,
    }
    return client


def element(
    id_,
    name,
    team,
    element_type,
    now_cost,
    total_points,
    clean_sheets=0,
    status="a",
    news="",
    penalties_order=None,
    direct_freekicks_order=None,
    corners_and_indirect_freekicks_order=None,
    minutes=3000,
    first_name="First",
    second_name=None,
    code=None,
):
    # minutes defaults to a near-full season (above
    # DISRUPTED_SEASON_MINUTES_THRESHOLD) so existing tests don't
    # accidentally trip the price_value_note flag -- tests that actually
    # exercise it pass a low minutes value explicitly.
    #
    # first_name/second_name/code default to something derived from id_
    # rather than being required -- only the draft_client cross-reference
    # path reads them at all (see test_get_player_valuations_draft_client
    # below), so no existing draft_client=None test needs to care.
    return {
        "id": id_,
        "web_name": name,
        "first_name": first_name,
        "second_name": second_name if second_name is not None else name,
        "code": code if code is not None else id_,
        "team": team,
        "element_type": element_type,
        "now_cost": now_cost,
        "total_points": total_points,
        "clean_sheets": clean_sheets,
        "status": status,
        "news": news,
        "penalties_order": penalties_order,
        "direct_freekicks_order": direct_freekicks_order,
        "corners_and_indirect_freekicks_order": corners_and_indirect_freekicks_order,
        "minutes": minutes,
    }


def draft_element(
    id_,
    name,
    team,
    element_type,
    total_points,
    draft_rank,
    clean_sheets=0,
    status="a",
    news="",
    penalties_order=None,
    direct_freekicks_order=None,
    corners_and_indirect_freekicks_order=None,
    minutes=3000,
    first_name="First",
    second_name=None,
    code=None,
):
    # Draft API's bootstrap-static element shape -- same field names as
    # Classic's for everything except price (now_cost doesn't exist here
    # at all, confirmed live) and the addition of draft_rank. `code`
    # defaults to id_ -- callers cross-referencing against a Classic
    # element for the *same* real person must pass matching `code`
    # values explicitly (id_ alone is exactly what can legitimately
    # differ between the two, see the divergence tests below).
    return {
        "id": id_,
        "web_name": name,
        "first_name": first_name,
        "second_name": second_name if second_name is not None else name,
        "code": code if code is not None else id_,
        "team": team,
        "element_type": element_type,
        "total_points": total_points,
        "clean_sheets": clean_sheets,
        "status": status,
        "news": news,
        "penalties_order": penalties_order,
        "direct_freekicks_order": direct_freekicks_order,
        "corners_and_indirect_freekicks_order": corners_and_indirect_freekicks_order,
        "minutes": minutes,
        "draft_rank": draft_rank,
    }


def make_draft_client(elements):
    draft_client = MagicMock()
    draft_client.get_bootstrap_static.return_value = {"elements": elements}
    return draft_client


def test_pre_season_uses_total_points_as_last_season_signal():
    client = make_client(
        PRE_SEASON_EVENTS,
        [element(1, "Raya", 1, 1, 60, 162)],
    )

    result = get_player_valuations(client=client)

    assert result[0]["last_season_points"] == 162
    assert result[0]["projected_points"] == 162
    assert result[0]["high_variance"] is False
    assert result[0]["name"] == "Raya"
    assert result[0]["team"] == "Arsenal"
    assert result[0]["position"] == "GKP"
    assert result[0]["price"] == 6.0


def test_pre_season_zero_points_flagged_high_variance_debutant():
    client = make_client(
        PRE_SEASON_EVENTS,
        [element(2, "NewSigning", 2, 4, 55, 0)],
    )

    result = get_player_valuations(client=client)

    # last_season_points keeps the raw signal (0 is a real prior value).
    # projected_points falls back to a price-derived estimate -- here 0.0,
    # since there are no established peers at this position to fit a
    # price->points relationship from (see test_price_fallback_* below
    # for the case where peers do exist).
    assert result[0]["last_season_points"] == 0
    assert result[0]["projected_points"] == 0.0
    assert result[0]["high_variance"] is True
    # Price is still surfaced as the underlying signal per ARCHITECTURE.md.
    assert result[0]["price"] == 5.5


def test_in_season_treats_everyone_as_high_variance_regardless_of_points():
    # v1 limitation: total_points means "this season so far" once any
    # gameweek has finished, not "last season" -- not a usable signal yet.
    client = make_client(
        IN_SEASON_EVENTS,
        [element(1, "Raya", 1, 1, 60, 45)],
    )

    result = get_player_valuations(client=client)

    assert result[0]["last_season_points"] is None
    # No established players exist anywhere in-season (every player lacks
    # the primary signal), so there's nothing to fit a price regression
    # from either -- degrades to the same 0.0 fallback as an isolated
    # debutant, rather than crashing.
    assert result[0]["projected_points"] == 0.0
    assert result[0]["high_variance"] is True


def test_sorts_by_projected_points_descending():
    client = make_client(
        PRE_SEASON_EVENTS,
        [
            element(1, "LowScorer", 1, 3, 45, 20),
            element(2, "Debutant", 1, 3, 50, 0),
            element(3, "TopScorer", 2, 4, 120, 200),
        ],
    )

    result = get_player_valuations(client=client)

    points = [v["projected_points"] for v in result]
    assert points == sorted(points, reverse=True)


def test_debutant_can_outrank_an_established_player_given_a_high_enough_price():
    # Confirms debutants genuinely compete in the ranking now (via their
    # price-derived estimate), not unconditionally sorted last regardless
    # of price -- a big, expensive signing should be able to outrank a
    # cheap, low-scoring established player.
    client = make_client(
        PRE_SEASON_EVENTS,
        [
            element(1, "CheapVeteran", 1, 3, 40, 5),  # established, low price, low points
            element(2, "AnchorVeteran", 1, 3, 100, 150),  # established, sets the price->points slope
            element(3, "BigSigning", 1, 3, 95, 0),  # debutant, priced almost like the anchor
        ],
    )

    result = get_player_valuations(client=client)
    by_name = {v["name"]: v for v in result}

    assert by_name["BigSigning"]["projected_points"] > by_name["CheapVeteran"]["projected_points"]
    assert by_name["BigSigning"]["high_variance"] is True  # still flagged, just not zeroed out


def test_price_fallback_is_computed_independently_per_position():
    client = make_client(
        PRE_SEASON_EVENTS,
        [
            # GKP: established peer projects a low points-per-price rate.
            element(1, "EstablishedGKP", 1, 1, 50, 20),
            element(2, "DebutantGKP", 1, 1, 50, 0),
            # FWD: established peer projects a much higher rate at the same price.
            element(3, "EstablishedFWD", 1, 4, 50, 150),
            element(4, "DebutantFWD", 1, 4, 50, 0),
        ],
    )

    result = get_player_valuations(client=client)
    by_name = {v["name"]: v for v in result}

    # Same price (50), but each debutant should track its own position's
    # price->points relationship, not a relationship blended across positions.
    assert by_name["DebutantGKP"]["projected_points"] == pytest.approx(20.0)
    assert by_name["DebutantFWD"]["projected_points"] == pytest.approx(150.0)


def test_price_fallback_handles_zero_price_variance_among_established_peers():
    # All established peers at the same price -- can't fit a slope (would
    # divide by zero), must fall back to their mean points instead of crashing.
    client = make_client(
        PRE_SEASON_EVENTS,
        [
            element(1, "Peer1", 1, 3, 60, 40),
            element(2, "Peer2", 1, 3, 60, 60),
            element(3, "Debutant", 1, 3, 60, 0),
        ],
    )

    result = get_player_valuations(client=client)
    debutant = next(v for v in result if v["name"] == "Debutant")

    assert debutant["projected_points"] == pytest.approx(50.0)  # mean of 40 and 60


def test_fit_linear_empty_returns_zero_zero():
    assert _fit_linear([]) == (0.0, 0.0)


def test_fit_linear_single_pair_returns_flat_fit():
    slope, intercept = _fit_linear([(5.0, 42.0)])
    assert slope == 0.0
    assert intercept == 42.0


def test_fit_linear_computes_correct_linear_fit():
    # Perfectly linear: y = 10 * x + 0.
    pairs = [(4.0, 40.0), (6.0, 60.0), (8.0, 80.0)]
    slope, intercept = _fit_linear(pairs)
    assert slope == pytest.approx(10.0)
    assert intercept == pytest.approx(0.0)


def test_fit_linear_zero_x_variance_falls_back_to_mean_y():
    pairs = [(5.0, 40.0), (5.0, 60.0)]
    slope, intercept = _fit_linear(pairs)
    assert slope == 0.0
    assert intercept == pytest.approx(50.0)


# -- clean-sheets substitution for GKP/DEF (validated via backtest.py) -----


def test_gkp_projected_points_derived_from_clean_sheets_reorders_vs_raw_points():
    # 3 established GKPs where clean_sheets and raw points disagree enough
    # that the fitted line doesn't just reproduce each player's own raw
    # points (which a 2-point fit trivially would) -- proves the
    # substitution is actually doing something, not a no-op.
    client = make_client(
        PRE_SEASON_EVENTS,
        [
            element(1, "HighCsLowPoints", 1, 1, 50, 80, clean_sheets=20),
            element(2, "LowCsHighPoints", 1, 1, 50, 120, clean_sheets=15),
            element(3, "LowCsLowPoints", 1, 1, 50, 60, clean_sheets=5),
        ],
    )

    result = get_player_valuations(client=client)
    by_name = {v["name"]: v for v in result}

    # By raw points: LowCsHighPoints (120) > HighCsLowPoints (80) > LowCsLowPoints (60).
    # By the clean-sheets fit (slope=2.0, intercept=60.0 for this data):
    # HighCsLowPoints=100, LowCsHighPoints=90, LowCsLowPoints=70 -- the
    # top two swap order entirely.
    assert by_name["HighCsLowPoints"]["projected_points"] == pytest.approx(100.0)
    assert by_name["LowCsHighPoints"]["projected_points"] == pytest.approx(90.0)
    assert by_name["LowCsLowPoints"]["projected_points"] == pytest.approx(70.0)
    assert by_name["HighCsLowPoints"]["projected_points"] > by_name["LowCsHighPoints"]["projected_points"]

    # last_season_points stays the honest raw signal, unaffected.
    assert by_name["HighCsLowPoints"]["last_season_points"] == 80
    assert by_name["HighCsLowPoints"]["last_season_clean_sheets"] == 20


def test_gkp_clean_sheets_projection_clamped_to_established_points_range():
    # Regression for a real bug found live: an elite player's clean_sheets
    # count can sit far enough outside the rest of the fit's range that
    # the raw linear extrapolation projects them above anyone's actual
    # best season on record. Elite (cs=30) here fits to 175 unclamped
    # (slope=4.0, intercept=55.0 for this data) -- above the established
    # max of 160 -- and must be pulled back down to exactly that max.
    client = make_client(
        PRE_SEASON_EVENTS,
        [
            element(1, "A", 1, 1, 50, 50, clean_sheets=5),
            element(2, "B", 1, 1, 50, 100, clean_sheets=10),
            element(3, "C", 1, 1, 50, 150, clean_sheets=15),
            element(4, "Elite", 1, 1, 50, 160, clean_sheets=30),
        ],
    )

    result = get_player_valuations(client=client)
    by_name = {v["name"]: v for v in result}

    assert by_name["Elite"]["projected_points"] == pytest.approx(160.0)
    # Non-extreme players still get their (unclamped) fitted values.
    assert by_name["A"]["projected_points"] == pytest.approx(75.0)
    assert by_name["B"]["projected_points"] == pytest.approx(95.0)
    assert by_name["C"]["projected_points"] == pytest.approx(115.0)


def test_clean_sheets_projection_also_clamped_at_the_lower_bound():
    # Symmetric case: a player with an unusually *low* clean_sheets count
    # relative to peers could extrapolate below the established minimum.
    client = make_client(
        PRE_SEASON_EVENTS,
        [
            element(1, "A", 1, 1, 50, 50, clean_sheets=5),
            element(2, "B", 1, 1, 50, 100, clean_sheets=10),
            element(3, "C", 1, 1, 50, 150, clean_sheets=15),
            element(4, "NoCleanSheets", 1, 1, 50, 50, clean_sheets=0),
        ],
    )

    result = get_player_valuations(client=client)
    by_name = {v["name"]: v for v in result}

    # Established minimum raw points is 50 -- nothing should project below it.
    assert by_name["NoCleanSheets"]["projected_points"] >= 50.0


def test_def_mid_and_fwd_are_not_affected_by_clean_sheets_substitution():
    # DEF was on the clean_sheets substitution too until a larger backtest
    # sample showed the edge over raw points didn't hold (r=0.45 vs 0.46,
    # a tie) -- reverted, so DEF now behaves like MID/FWD: raw points must
    # stay exactly as-is (see module docstring).
    client = make_client(
        PRE_SEASON_EVENTS,
        [
            element(1, "HighCsLowPoints", 1, 2, 50, 80, clean_sheets=20),
            element(2, "LowCsHighPoints", 1, 2, 50, 120, clean_sheets=15),
            element(3, "HighCsLowPointsMid", 1, 3, 50, 80, clean_sheets=20),
            element(4, "LowCsHighPointsMid", 1, 3, 50, 120, clean_sheets=15),
        ],
    )

    result = get_player_valuations(client=client)
    by_name = {v["name"]: v for v in result}

    assert by_name["HighCsLowPoints"]["projected_points"] == 80
    assert by_name["LowCsHighPoints"]["projected_points"] == 120
    assert by_name["HighCsLowPointsMid"]["projected_points"] == 80
    assert by_name["LowCsHighPointsMid"]["projected_points"] == 120


def test_gkp_debutant_price_fallback_uses_clean_sheets_derived_signal():
    # The debutant price fallback for GKP/DEF should be fit against the
    # *already-substituted* clean-sheets-derived projected_points, not
    # the original raw points -- confirms the two steps compose in the
    # right order. Prices vary here (unlike a same-price setup, where the
    # fallback degrades to a mean and mean(fitted) == mean(raw) always
    # holds for least-squares regression regardless of which target was
    # used, making the two scenarios indistinguishable by the numbers
    # alone) so the two scenarios produce genuinely different predictions.
    client = make_client(
        PRE_SEASON_EVENTS,
        [
            element(1, "HighCsLowPoints", 1, 1, 40, 80, clean_sheets=20),
            element(2, "LowCsHighPoints", 1, 1, 60, 120, clean_sheets=15),
            element(3, "LowCsLowPoints", 1, 1, 80, 60, clean_sheets=5),
            element(4, "DebutantGKP", 1, 1, 70, 0),
        ],
    )

    result = get_player_valuations(client=client)
    by_name = {v["name"]: v for v in result}

    # Clean-sheets-derived projected_points for the 3 established GKPs
    # (price, cs_derived): (40, 100), (60, 90), (80, 70). Fitting price ->
    # cs_derived gives slope=-0.75, intercept=131.667; at price=70 that's
    # 79.167. Fitting price -> *raw* points (40,80),(60,120),(80,60) would
    # instead give slope=-0.5, intercept=116.667, i.e. 81.667 at price=70
    # -- a different number, so this pins down which one was actually used.
    assert by_name["DebutantGKP"]["projected_points"] == pytest.approx(79.167, abs=0.01)


def test_default_client_constructed_when_none_passed(monkeypatch):
    fake_client = make_client(PRE_SEASON_EVENTS, [element(1, "Raya", 1, 1, 60, 162)])
    monkeypatch.setattr(
        "fpl_assistant.draft.valuation.FPLClient", lambda: fake_client
    )

    result = get_player_valuations()

    assert result[0]["name"] == "Raya"


# -- departed players / availability / set-piece duties --------------------


def test_departed_players_excluded_entirely():
    # Regression for a real bug found live: Chalobah ("Has joined Como
    # permanently") was still being valued as a trustworthy Chelsea DEF
    # option -- status="u" means definitively left, not just injured/
    # doubtful, and must not appear in the pool at all.
    client = make_client(
        PRE_SEASON_EVENTS,
        [
            element(1, "Departed", 1, 2, 55, 136, status="u", news="Has joined Como permanently"),
            element(2, "StillHere", 1, 2, 55, 100),
        ],
    )

    result = get_player_valuations(client=client)

    assert {v["name"] for v in result} == {"StillHere"}


def test_availability_note_none_for_available_player():
    client = make_client(PRE_SEASON_EVENTS, [element(1, "Fit", 1, 1, 60, 162, status="a")])

    result = get_player_valuations(client=client)

    assert result[0]["availability_note"] is None


def test_availability_note_set_for_injured_player():
    client = make_client(
        PRE_SEASON_EVENTS,
        [
            element(
                1, "Injured", 1, 2, 55, 130, status="i", news="Back injury - Unknown return date"
            )
        ],
    )

    result = get_player_valuations(client=client)

    assert result[0]["availability_note"] == "Back injury - Unknown return date"


def test_availability_note_falls_back_to_status_when_news_empty():
    client = make_client(PRE_SEASON_EVENTS, [element(1, "Doubtful", 1, 2, 55, 130, status="d")])

    result = get_player_valuations(client=client)

    assert result[0]["availability_note"] == "status: d"


def test_set_piece_duties_lists_first_choice_roles():
    client = make_client(
        PRE_SEASON_EVENTS,
        [
            element(
                1,
                "SetPieceTaker",
                1,
                3,
                80,
                150,
                penalties_order=1,
                direct_freekicks_order=1,
                corners_and_indirect_freekicks_order=2,
            )
        ],
    )

    result = get_player_valuations(client=client)

    assert result[0]["set_piece_duties"] == ["penalties", "free_kicks"]


def test_set_piece_duties_empty_when_not_first_choice_any_duty():
    client = make_client(PRE_SEASON_EVENTS, [element(1, "NoDuties", 1, 3, 60, 100)])

    result = get_player_valuations(client=client)

    assert result[0]["set_piece_duties"] == []


# -- price_value_note -------------------------------------------------------


def _price_value_test_pool():
    # 10 established DEF along a clean price->points line (small alternating
    # noise) so the fit is stable, plus one outlier priced at 10.0 but with
    # only 20 points -- hand-verified via _fit_linear directly: this outlier
    # lands at 2.66 sigma above the fit's residual stdev (comfortably over
    # PRICE_VALUE_GAP_SIGMA=1.5), every normal point stays under 1.2 sigma.
    elements = [
        element(1, "D1", 1, 2, 50, 48),
        element(2, "D2", 1, 2, 50, 52),
        element(3, "D3", 1, 2, 60, 68),
        element(4, "D4", 1, 2, 60, 72),
        element(5, "D5", 1, 2, 70, 88),
        element(6, "D6", 1, 2, 70, 92),
        element(7, "D7", 1, 2, 80, 108),
        element(8, "D8", 1, 2, 80, 112),
        element(9, "D9", 1, 2, 90, 128),
        element(10, "D10", 1, 2, 90, 132),
    ]
    return elements


def test_price_value_note_flags_low_minutes_with_large_price_gap():
    elements = _price_value_test_pool() + [
        element(11, "InjuredOutlier", 1, 2, 100, 20, minutes=500),
    ]
    client = make_client(PRE_SEASON_EVENTS, elements)

    result = get_player_valuations(client=client)
    by_name = {v["name"]: v for v in result}

    assert by_name["InjuredOutlier"]["price_value_note"] is not None
    assert "500 minutes" in by_name["InjuredOutlier"]["price_value_note"]
    # None of the normal-fit players should trip the flag.
    for name in ["D1", "D2", "D3", "D4", "D5", "D6", "D7", "D8", "D9", "D10"]:
        assert by_name[name]["price_value_note"] is None


def test_price_value_note_adjusts_projected_points_not_just_informational():
    # Hand-verified against _fit_linear directly (including InjuredOutlier
    # itself in the fit, same as the real pipeline -- its own (price=10.0,
    # points=20) pair is part of `established` when the fit is computed):
    # slope=7.42, intercept=29.68, so price-implied points at 10.0m =
    # 103.87. Adjusted = average of raw (20) and implied (103.87) = 61.94
    # -- not the raw 20 (which would leave a real elite-reputation player
    # invisible to VOR) and not the full 103.87 (verified live a full
    # replacement is too aggressive elsewhere, see
    # PRICE_VALUE_ADJUSTMENT_WEIGHT).
    elements = _price_value_test_pool() + [
        element(11, "InjuredOutlier", 1, 2, 100, 20, minutes=500),
    ]
    client = make_client(PRE_SEASON_EVENTS, elements)

    result = get_player_valuations(client=client)
    by_name = {v["name"]: v for v in result}

    assert by_name["InjuredOutlier"]["projected_points"] == pytest.approx(61.935, abs=0.01)
    assert "adjusted to 62" in by_name["InjuredOutlier"]["price_value_note"]
    # last_season_points stays the honest raw figure -- only
    # projected_points (the ranking signal) is adjusted.
    assert by_name["InjuredOutlier"]["last_season_points"] == 20


def test_price_value_note_not_flagged_when_season_wasnt_disrupted():
    # Same price/points gap as the outlier above, but a near-full season --
    # this is "the market overpriced an ordinary season" (e.g. B.Fernandes,
    # confirmed live), not hidden value a truncated season is masking.
    elements = _price_value_test_pool() + [
        element(11, "OverpricedNotInjured", 1, 2, 100, 20, minutes=3200),
    ]
    client = make_client(PRE_SEASON_EVENTS, elements)

    result = get_player_valuations(client=client)
    by_name = {v["name"]: v for v in result}

    assert by_name["OverpricedNotInjured"]["price_value_note"] is None


def test_price_value_note_none_for_debutant():
    elements = _price_value_test_pool() + [
        element(11, "Debutant", 1, 2, 100, 0, minutes=0),
    ]
    client = make_client(PRE_SEASON_EVENTS, elements)

    result = get_player_valuations(client=client)
    by_name = {v["name"]: v for v in result}

    assert by_name["Debutant"]["price_value_note"] is None


# -- draft_client identity cross-referencing --------------------------------
#
# Verified live (league 36593, 2026-08) that Draft and Classic API element
# ids can genuinely diverge for the same numeric id -- a real batch of ~27
# recently-transferred players had the two APIs assign the same id range to
# different real people. When a draft_client is given, identity (name/
# position/team) must come from Draft's own bootstrap-static, not be
# assumed to match Classic's numbering.


def test_get_player_valuations_uses_draft_identity_when_ids_diverge():
    # Classic id 580 is "Charles" (MID, Fulham) in this test's classic
    # data -- but Draft id 580 is a different real person, "Araujo" (DEF).
    # The real Araujo exists in classic data too, just at a different id
    # (579). Matched by `code` (445087), not id -- deliberately NOT equal
    # to either element's own id, so this test can't accidentally pass
    # via leftover id-based matching.
    classic_elements = [
        element(579, "Araujo", 1, 2, 55, 0, code=445087),
        element(580, "Charles", 2, 3, 50, 0, code=463210),
    ]
    draft_elements = [
        draft_element(580, "Araujo", 1, 2, 0, draft_rank=219, code=445087),
    ]
    client = make_client(PRE_SEASON_EVENTS, classic_elements)
    draft_client = make_draft_client(draft_elements)

    result = get_player_valuations(client=client, draft_client=draft_client)

    assert len(result) == 1
    entry = result[0]
    # Identity comes from Draft's data (id 580, position DEF) ...
    assert entry["player_id"] == 580
    assert entry["name"] == "Araujo"
    assert entry["position"] == "DEF"
    assert entry["draft_rank"] == 219
    # ... but price is cross-referenced from Classic's real Araujo (id
    # 579, now_cost=55), not Classic's id-580 entry (Charles, now_cost=50).
    assert entry["price"] == 5.5


def test_get_player_valuations_draft_client_aligned_ids_unaffected():
    # The common case: Draft and Classic agree on both id and code for
    # id 1 -- result should look exactly like the draft_client=None
    # case, just with draft_rank populated too.
    classic_elements = [element(1, "Raya", 1, 1, 60, 162, code=100001)]
    draft_elements = [draft_element(1, "Raya", 1, 1, 162, draft_rank=59, code=100001)]
    client = make_client(PRE_SEASON_EVENTS, classic_elements)
    draft_client = make_draft_client(draft_elements)

    result = get_player_valuations(client=client, draft_client=draft_client)

    assert len(result) == 1
    assert result[0]["player_id"] == 1
    assert result[0]["name"] == "Raya"
    assert result[0]["price"] == 6.0
    assert result[0]["draft_rank"] == 59


def test_get_player_valuations_draft_player_with_no_classic_price_match_is_skipped():
    # A Draft-side player with no cross-referenceable Classic counterpart
    # at all (by code) can't be priced -- skipped, not guessed at.
    classic_elements = [element(1, "Raya", 1, 1, 60, 162, code=100001)]
    draft_elements = [
        draft_element(1, "Raya", 1, 1, 162, draft_rank=59, code=100001),
        draft_element(2, "Nobody", 1, 2, 0, draft_rank=500, code=999999),
    ]
    client = make_client(PRE_SEASON_EVENTS, classic_elements)
    draft_client = make_draft_client(draft_elements)

    result = get_player_valuations(client=client, draft_client=draft_client)

    assert len(result) == 1
    assert result[0]["name"] == "Raya"
