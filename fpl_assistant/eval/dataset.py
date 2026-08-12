"""Representative question set for the eval harness (ARCHITECTURE.md
section 6). Each case here checks *tool usage* -- does the assistant
reach for the right grounding mechanism (or correctly avoid an unrelated
one). Content-level grounding (does the final answer's actual claims
match what the tools returned) is a separate, opt-in check -- see
fpl_assistant/eval/judge.py and runner.py's --judge flag -- since it
costs a second real API call per case and doesn't need its own dataset;
it judges whatever question/tool_calls/answer it's given.

IDs are real, confirmed-live values (not guessed) so a run is
deterministic instead of depending on the model asking for one:
- team_id 12345 ("No Hablo Inglés") and player_id 1 (Raya) were checked
  directly against the live FPL API while building this harness.
- league_id 1 ("Garth Crooks Fan Club Draft", draft_status "pre" as of
  2026-08) and the 15 named players in the evaluate_squad case (2 GKP/5
  DEF/5 MID/3 FWD -- Raya, Donnarumma, Gabriel, Guéhi, Virgil, Senesi,
  Tarkowski, B.Fernandes, Semenyo, Gibbs-White, Rice, Anderson, Haaland,
  Thiago, Walle Egeli) were confirmed live while adding the Classic squad
  and live draft-state tools. Player names, not IDs, are used
  deliberately in cases that should exercise search_players -- passing a
  bare ID would let the model skip that resolution step entirely.
- Mbeumo (id 427, Man Utd) and Watkins (id 55, Aston Villa) in the
  evaluate_trade case were confirmed live via search_players while adding
  the trade evaluator (Anthony Gordon, an earlier candidate for that case,
  turned out not to be in the current player pool at all -- checked
  directly rather than assumed).
"""

EVAL_QUESTIONS = [
    {
        "question": "What's my current squad? My FPL team ID is 12345.",
        "expected_tools": {"get_my_team"},
    },
    {
        "question": "Who are the biggest price risers in FPL this week?",
        "expected_tools": {"get_price_changes"},
    },
    {
        "question": "Show me the recent form and season stats for FPL player ID 1.",
        "expected_tools": {"get_player_stats"},
    },
    {
        "question": (
            "Should I take a 4-point hit to bring in a player with a great "
            "run of fixtures coming up?"
        ),
        "expected_tools": {"search_strategy_corpus"},
        "forbidden_tools": {"get_draft_recommendation"},
    },
    {
        "question": (
            "Is it worth captaining a low-ownership differential instead of "
            "my most popular player this gameweek?"
        ),
        "expected_tools": {"search_strategy_corpus"},
    },
    {
        "question": "How many points do defenders get for defensive contribution this season?",
        "expected_tools": {"search_strategy_corpus"},
    },
    {
        "question": (
            "I'm picking 5th in a 10-team FPL snake draft. Who should I "
            "target in the first three rounds?"
        ),
        "expected_tools": {"get_draft_recommendation"},
        "forbidden_tools": {"search_strategy_corpus"},
    },
    {
        "question": "When should I use my wildcard chip?",
        "expected_tools": {"search_strategy_corpus"},
        "forbidden_tools": {"get_my_team", "get_draft_recommendation"},
    },
    {
        "question": "What's Erling Haaland's FPL player ID? I need it for another question.",
        "expected_tools": {"search_players"},
    },
    {
        "question": "Has FPL Draft league 1 started yet, and who are the managers in it?",
        "expected_tools": {"get_draft_state"},
        "forbidden_tools": {"get_draft_recommendation"},
    },
    {
        "question": (
            "Build me the best possible Classic FPL squad for a £100m budget "
            "-- this is a Classic league, not a draft."
        ),
        "expected_tools": {"get_classic_squad_recommendation"},
        "forbidden_tools": {"get_draft_recommendation"},
    },
    {
        "question": (
            "I'm building a Classic FPL squad and I want Erling Haaland in it "
            "no matter what the optimizer would otherwise pick."
        ),
        "expected_tools": {"search_players", "get_classic_squad_recommendation"},
    },
    {
        "question": (
            "I already have this Classic FPL squad -- GKP: Raya, Donnarumma. "
            "DEF: Gabriel, Guéhi, Virgil, Senesi, Tarkowski. MID: B.Fernandes, "
            "Semenyo, Gibbs-White, Rice, Anderson. FWD: Haaland, Thiago, "
            "Walle Egeli. What's my best starting lineup, and how many "
            "points is it projected for?"
        ),
        "expected_tools": {"search_players", "evaluate_squad"},
        "forbidden_tools": {"get_classic_squad_recommendation"},
    },
    {
        "question": (
            "In my FPL Draft league (8 teams), my current 15-man squad is: "
            "Raya, Donnarumma, Gabriel, Guéhi, Virgil, Senesi, Tarkowski, "
            "B.Fernandes, Semenyo, Gibbs-White, Rice, Anderson, Haaland, "
            "Thiago, Walle Egeli. Someone's offered me a trade: I give up "
            "Thiago and Walle Egeli, and get Bryan Mbeumo and Ollie Watkins "
            "in return. Is that a good trade for me?"
        ),
        "expected_tools": {"search_players", "evaluate_trade"},
        "forbidden_tools": {"get_classic_squad_recommendation", "get_draft_recommendation"},
    },
]
