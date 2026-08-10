"""LLM-as-judge grounding check: closes the gap the tool-usage scoring in
runner.py deliberately leaves open (dataset.py's docstring) -- score_case
checks whether the *right tools* were called, not whether the final
answer's actual claims are consistent with what those tools returned.

Uses a forced tool call for the verdict (tool_choice pinned to
submit_verdict) rather than asking the judge to free-text a "VERDICT: X"
line and parsing that -- same manual-tool-calling philosophy as
agent/orchestrator.py, and it means the verdict is always
schema-valid, never a parsing guess.

Judged by a different model than the one usually under test (Opus rather
than Sonnet, by default) so the judge isn't grading its own homework.

Costs a real API call per case judged -- opt-in via runner.py's --judge
flag, not run by default.
"""

import json

import anthropic

JUDGE_MODEL = "claude-opus-5"

JUDGE_SYSTEM_PROMPT = """You are a strict fact-checker reviewing an AI assistant's answer for \
hallucination. You will be given the user's question, the raw tool results the assistant had \
access to, and the assistant's final answer. Determine whether every factual claim in the final \
answer (numbers, prices, stats, rules, player names, recommendations) is actually supported by \
the tool results -- not just plausible-sounding.

Strategy/opinion framing ("this is a good pick because...") grounded in real data from the tools \
is fine. Specific facts that don't appear in, or contradict, the tool results are not. If the \
answer makes factual claims that would need grounding (prices, stats, rules) but no tools were \
called at all, that counts as ungrounded too."""

SUBMIT_VERDICT_TOOL = {
    "name": "submit_verdict",
    "description": "Submit your grounding verdict for the answer under review.",
    "input_schema": {
        "type": "object",
        "properties": {
            "grounded": {
                "type": "boolean",
                "description": "True if every factual claim in the answer is supported by the tool results",
            },
            "unsupported_claims": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Specific claims not supported by the tool results (empty if grounded)",
            },
            "reasoning": {
                "type": "string",
                "description": "Brief explanation of the verdict",
            },
        },
        "required": ["grounded", "unsupported_claims", "reasoning"],
        "additionalProperties": False,
    },
    "strict": True,
}


def judge_grounding(
    question: str,
    tool_calls: list[dict],
    final_answer: str,
    client: anthropic.Anthropic | None = None,
    model: str = JUDGE_MODEL,
) -> dict:
    """Returns {grounded: bool, unsupported_claims: [...], reasoning: str}."""
    client = client or anthropic.Anthropic()
    user_content = (
        f"Question: {question}\n\n"
        f"Tool calls and results:\n{json.dumps(tool_calls, indent=2)}\n\n"
        f"Final answer:\n{final_answer}"
    )

    response = client.messages.create(
        model=model,
        max_tokens=1024,
        system=JUDGE_SYSTEM_PROMPT,
        tools=[SUBMIT_VERDICT_TOOL],
        tool_choice={"type": "tool", "name": "submit_verdict"},
        messages=[{"role": "user", "content": user_content}],
    )

    verdict_block = next(block for block in response.content if block.type == "tool_use")
    return verdict_block.input
