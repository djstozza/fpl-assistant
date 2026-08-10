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
]
