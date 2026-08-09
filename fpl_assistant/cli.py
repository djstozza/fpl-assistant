"""CLI REPL for the FPL Assistant (v1 UI -- see ARCHITECTURE.md)."""

import argparse
import sys

from dotenv import load_dotenv

from fpl_assistant.agent.orchestrator import DEFAULT_MODEL, Orchestrator


def main():
    # Loads ANTHROPIC_API_KEY (etc.) from a local .env file into the process
    # environment, if one exists -- keeps the key out of shell history.
    # .env is gitignored; see .env.example for the expected format.
    load_dotenv()

    parser = argparse.ArgumentParser(description="FPL Assistant chat REPL")
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"Claude model to use (default: {DEFAULT_MODEL})",
    )
    args = parser.parse_args()

    try:
        orchestrator = Orchestrator(model=args.model)
    except RuntimeError as exc:
        print(f"Setup error: {exc}", file=sys.stderr)
        sys.exit(1)

    print(f"FPL Assistant ({args.model}). Type 'exit' or Ctrl-D to quit.\n")
    while True:
        try:
            user_input = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit"}:
            break

        try:
            reply = orchestrator.send(user_input)
        except Exception as exc:  # noqa: BLE001 -- top-level REPL guard
            print(f"Error: {exc}", file=sys.stderr)
            continue

        print(f"\n{reply}\n")


if __name__ == "__main__":
    main()
