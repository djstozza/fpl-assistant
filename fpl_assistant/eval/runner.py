"""Eval harness (ARCHITECTURE.md section 6): runs the representative
question set (dataset.py) through a real Orchestrator and checks whether
the expected tools were actually used. Catches "wrong tool" or "no tool
at all" regressions from prompt/schema changes -- the structural half of
grounding, not answer-quality judging.

Optional --judge flag adds the content-grounding half (judge.py): does
the final answer's actual claims match what the tools returned. Off by
default -- it's a second real API call per case, doubling cost/time for a
check that's a genuine addition on top of, not a replacement for, the
tool-usage scoring.

score_case is pure logic (no API calls), unit tested directly. run_eval
hits the real Anthropic API (and FPL/RAG where relevant) -- costs money
and time, so this is a separate `fpl-assistant-eval` CLI, not part of the
pytest suite.
"""

import argparse
import sys

from dotenv import load_dotenv

from fpl_assistant.agent.orchestrator import DEFAULT_MODEL, Orchestrator
from fpl_assistant.eval.dataset import EVAL_QUESTIONS
from fpl_assistant.eval.judge import judge_grounding


def score_case(case: dict, tool_calls: list[dict], answer: str) -> dict:
    """Check one case's actual tool usage against its expectations.

    Not exact-match: `expected_tools` only requires those tools to appear
    among the ones called (extra tools beyond what's expected are fine --
    e.g. a strategy question also pulling a live stat isn't wrong).
    """
    called_tools = {tc["tool"] for tc in tool_calls}
    missing_expected = case.get("expected_tools", set()) - called_tools
    called_forbidden = case.get("forbidden_tools", set()) & called_tools
    tool_errors = (
        [] if case.get("expect_tool_errors", False) else [tc for tc in tool_calls if "error" in tc["result"]]
    )

    passed = not missing_expected and not called_forbidden and not tool_errors
    return {
        "question": case["question"],
        "passed": passed,
        "called_tools": sorted(called_tools),
        "missing_expected_tools": sorted(missing_expected),
        "called_forbidden_tools": sorted(called_forbidden),
        "unexpected_tool_errors": tool_errors,
        "answer": answer,
    }


def run_eval(model: str = DEFAULT_MODEL, judge: bool = False) -> list[dict]:
    results = []
    for case in EVAL_QUESTIONS:
        # Fresh orchestrator per question -- one question's conversation
        # history shouldn't leak into the next one's tool-choice.
        orchestrator = Orchestrator(model=model)
        answer = orchestrator.send(case["question"])
        result = score_case(case, orchestrator.last_tool_calls, answer)
        if judge:
            # Reuses orchestrator.client (same credentials) rather than
            # building a second Anthropic client just for this.
            verdict = judge_grounding(
                case["question"], orchestrator.last_tool_calls, answer, client=orchestrator.client
            )
            result["grounding_verdict"] = verdict
            result["passed"] = result["passed"] and verdict["grounded"]
        results.append(result)
    return results


def print_report(results: list[dict]) -> None:
    for r in results:
        status = "PASS" if r["passed"] else "FAIL"
        print(f"[{status}] {r['question']}")
        if not r["passed"]:
            if r["missing_expected_tools"]:
                print(f"    missing expected tools: {r['missing_expected_tools']}")
            if r["called_forbidden_tools"]:
                print(f"    called forbidden tools: {r['called_forbidden_tools']}")
            if r["unexpected_tool_errors"]:
                print(f"    unexpected tool errors: {r['unexpected_tool_errors']}")
            verdict = r.get("grounding_verdict")
            if verdict and not verdict["grounded"]:
                print(f"    ungrounded claims: {verdict['unsupported_claims']}")
                print(f"    judge reasoning: {verdict['reasoning']}")
    passed_count = sum(r["passed"] for r in results)
    print(f"\n{passed_count}/{len(results)} passed")


def main():
    load_dotenv()
    parser = argparse.ArgumentParser(description="Run the FPL Assistant eval harness")
    parser.add_argument(
        "--judge",
        action="store_true",
        help="Also run an LLM-as-judge grounding check per case (one extra API call per question)",
    )
    args = parser.parse_args()

    try:
        results = run_eval(judge=args.judge)
    except RuntimeError as exc:
        # Same missing-credentials error Orchestrator() raises in cli.py --
        # match its handling rather than dumping a raw traceback.
        print(f"Setup error: {exc}", file=sys.stderr)
        sys.exit(1)
    print_report(results)
    sys.exit(0 if all(r["passed"] for r in results) else 1)


if __name__ == "__main__":
    main()
