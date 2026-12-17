"""Command line entry point: `credit-risk <command>`."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence

from credit_risk import artifacts, data
from credit_risk.config import DATASET_URL, Settings
from credit_risk.download import download_dataset
from credit_risk.explain import reason_codes
from credit_risk.profile import profile_markdown
from credit_risk.report import write_report
from credit_risk.train import run_training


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


def cmd_train(settings: Settings) -> None:
    result = run_training(settings)
    lgbm = result.metrics["models"]["lightgbm"]
    chosen = lgbm["test_decisions"]["cost_optimal"]
    print(
        f"LightGBM test PR-AUC {lgbm['test']['pr_auc']:.3f} "
        f"(logistic {result.metrics['models']['logistic']['test']['pr_auc']:.3f}, "
        f"no skill {lgbm['test']['prevalence']:.3f})"
    )
    print(
        f"Threshold {chosen['threshold']:.2f}: precision {chosen['precision']:.2f}, "
        f"recall {chosen['recall']:.2f}, flag rate {chosen['flag_rate']:.2f}"
    )
    for group in result.fairness:
        flag = "  <- review" if group.needs_review else ""
        print(f"Fairness {group.attribute:<15} flag-rate ratio {group.flag_rate_ratio:.2f}{flag}")
    write_report(artifacts.load_run(settings.artifacts_dir), settings.reports_dir)
    print(f"Artifacts in {settings.artifacts_dir}, report in {settings.reports_dir}/results.md")


def cmd_report(settings: Settings) -> None:
    path = write_report(artifacts.load_run(settings.artifacts_dir), settings.reports_dir)
    print(f"Report written to {path}")


def cmd_explain(settings: Settings) -> None:
    """Print reason codes for the five highest-risk customers in the test set."""
    run = artifacts.load_run(settings.artifacts_dir)
    top = run.scored_test["score_lightgbm"].nlargest(5).index
    for position in top:
        row = run.scored_test.iloc[position]
        print(f"Customer {int(row['customer_id'])}: predicted risk {row['score_lightgbm']:.2f}")
        for reason in reason_codes(run.shap_test.iloc[position], row):
            print(f"  + {reason.description} = {reason.value:,.2f} (impact {reason.impact:+.2f})")


COMMANDS: dict[str, tuple[Callable[[Settings], None], str]] = {
    "info": (cmd_info, "Show configured folders, seed and error costs"),
    "download": (cmd_download, "Download the UCI credit default dataset into data/raw"),
    "prepare": (cmd_prepare, "Clean and validate the raw data and save it as Parquet"),
    "profile": (cmd_profile, "Write class balance and group default rates to reports/"),
    "train": (cmd_train, "Train both models, tune the threshold, run SHAP and the fairness audit"),
    "report": (cmd_report, "Rebuild reports/results.md and figures from the saved run"),
    "explain": (cmd_explain, "Print reason codes for the highest-risk test customers"),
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
