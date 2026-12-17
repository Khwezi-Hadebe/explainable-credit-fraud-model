"""Command line entry point: `credit-risk <command>`."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence

from credit_risk.config import DATASET_URL, Settings


def cmd_info(settings: Settings) -> None:
    """Print the configured folders and costs."""
    print(f"Dataset URL     {DATASET_URL}")
    print(f"Data folder     {settings.data_dir}")
    print(f"Artifacts       {settings.artifacts_dir}")
    print(f"Reports         {settings.reports_dir}")
    print(f"Random seed     {settings.random_seed}")
    print(
        f"Error costs     missed default = {settings.cost_false_negative:g}, "
        f"declined good customer = {settings.cost_false_positive:g}"
    )


COMMANDS: dict[str, tuple[Callable[[Settings], None], str]] = {
    "info": (cmd_info, "Show configured folders, seed and error costs"),
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="credit-risk", description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name, (_, help_text) in COMMANDS.items():
        subparsers.add_parser(name, help=help_text)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    handler, _ = COMMANDS[args.command]
    handler(Settings.from_env())


if __name__ == "__main__":
    main()
