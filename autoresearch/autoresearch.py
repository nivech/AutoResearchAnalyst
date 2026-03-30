import argparse
import asyncio

from dotenv import load_dotenv

from orchestrator import OrchestratorAgent


load_dotenv()


def main() -> None:
    parser = argparse.ArgumentParser(description="AutoResearch MVP")
    parser.add_argument(
        "--model",
        default="gpt-4.1-mini",
        choices=["gpt-4.1-mini", "gpt-4o"],
        help="Model for Writer agent (default: gpt-4.1-mini)",
    )
    parser.add_argument(
        "--query",
        type=str,
        default=None,
        help="Research query (prompted interactively if omitted)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Skip Writer; print Critic output only",
    )
    args = parser.parse_args()

    query = args.query
    if not query:
        query = input("Enter your research query: ").strip()
    if not query:
        print("Error: query cannot be empty.")
        return

    orch = OrchestratorAgent(writer_model=args.model, dry_run=args.dry_run)
    asyncio.run(orch.run(query))


if __name__ == "__main__":
    main()

