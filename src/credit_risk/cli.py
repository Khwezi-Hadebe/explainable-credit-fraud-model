"""Command line entry point: `credit-risk <command>`."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence

from credit_risk import data
from credit_risk.config import DATASET_URL, Settings
from credit_risk.download import download_dataset
from credit_risk.profile import profile_markdown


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


def cmd_download(settings: Settings) -> None:
    path = download_dataset(settings.raw_file)
    print(f"Raw data ready at {path}")


def cmd_prepare(settings: Settings) -> None:
    df = data.prepare(settings.raw_file, settings.clean_file)
    print(f"Cleaned and validated {len(df):,} rows -> {settings.clean_file}")


def cmd_profile(settings: Settings) -> None:
    report = profile_markdown(data.load_clean(settings.clean_file))
    settings.reports_dir.mkdir(parents=True, exist_ok=True)
    (settings.reports_dir / "data_profile.md").write_text(report + "\n")
    print(report)


COMMANDS: dict[str, tuple[Callable[[Settings], None], str]] = {
    "info": (cmd_info, "Show configured folders, seed and error costs"),
    "download": (cmd_download, "Download the UCI credit default dataset into data/raw"),
    "prepare": (cmd_prepare, "Clean and validate the raw data and save it as Parquet"),
    "profile": (cmd_profile, "Write class balance and group default rates to reports/"),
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
