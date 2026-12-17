"""Write reports/results.md and the static figures from a saved training run."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # render to files; no display needed

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from sklearn.metrics import precision_recall_curve

from credit_risk import theme
from credit_risk.artifacts import RunArtifacts
from credit_risk.data import TARGET
from credit_risk.markdown import markdown_table

MODEL_LABELS = {"lightgbm": "LightGBM", "logistic": "Logistic regression"}


def _style(ax: Axes, title: str) -> None:
    ax.set_title(title, loc="left", color=theme.PURPLE, fontsize=12, fontweight="bold")
    ax.set_facecolor(theme.WHITE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(theme.PURPLE_MUTED)
    ax.tick_params(colors=theme.PURPLE_MUTED)
    ax.grid(color=theme.MINT_DEEP, linewidth=0.8)
    ax.set_axisbelow(True)


def _save(fig: Figure, path: Path) -> None:
    fig.patch.set_facecolor(theme.MINT)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_pr_curves(run: RunArtifacts, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    y = run.scored_test[TARGET]
    for name, label in MODEL_LABELS.items():
        precision, recall, _ = precision_recall_curve(y, run.scored_test[f"score_{name}"])
        pr_auc = run.metrics["models"][name]["test"]["pr_auc"]
        ax.plot(
            recall,
            precision,
            color=theme.MODEL_COLOURS[name],
            lw=2,
            label=f"{label} (PR-AUC {pr_auc:.3f})",
        )
    ax.axhline(
        y.mean(), color=theme.PURPLE_MUTED, ls="--", lw=1, label=f"No skill ({y.mean():.3f})"
    )
    ax.set_xlabel("Recall (share of defaulters caught)")
    ax.set_ylabel("Precision (share of flags that default)")
    ax.legend(frameon=False)
    _style(ax, "Precision-recall on the test set")
    _save(fig, path)


def plot_threshold_costs(run: RunArtifacts, path: Path) -> None:
    table = run.thresholds_valid
    chosen = run.metrics["models"]["lightgbm"]["thresholds"]["cost_optimal"]
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    ax.plot(
        table["threshold"], table["precision"], color=theme.PURPLE_SOFT, lw=2, label="Precision"
    )
    ax.plot(table["threshold"], table["recall"], color=theme.PURPLE_TINT, lw=2, label="Recall")
    cost_ax = ax.twinx()
    cost_ax.plot(
        table["threshold"],
        table["cost_per_customer"],
        color=theme.PURPLE,
        lw=2,
        ls=":",
        label="Cost per customer",
    )
    cost_ax.set_ylabel("Expected cost per customer", color=theme.PURPLE_MUTED)
    cost_ax.spines["top"].set_visible(False)
    ax.axvline(chosen, color=theme.MANGO, lw=2.5, label=f"Chosen threshold {chosen:.2f}")
    ax.set_xlabel("Decision threshold (flag if predicted risk is at least this)")
    handles = ax.get_legend_handles_labels()[0] + cost_ax.get_legend_handles_labels()[0]
    ax.legend(handles=handles, frameon=False, loc="center right")
    _style(ax, "Choosing the threshold on validation data")
    _save(fig, path)


def plot_shap_importance(run: RunArtifacts, path: Path, top_n: int = 12) -> None:
    importance = pd.DataFrame(run.metrics["global_importance"]).head(top_n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(6.8, 4.8))
    ax.barh(importance["description"], importance["mean_abs_shap"], color=theme.PURPLE_SOFT)
    ax.set_xlabel("Mean |SHAP value| (log-odds)")
    _style(ax, "What drives the LightGBM risk score")
    _save(fig, path)


def plot_fairness(run: RunArtifacts, path: Path) -> None:
    by_group: dict[str, list[dict[str, Any]]] = run.metrics["fairness"]["by_group"]
    fig, axes = plt.subplots(1, len(by_group), figsize=(4.0 * len(by_group), 4.0), sharey=True)
    for ax, (attribute, rows) in zip(axes, by_group.items(), strict=True):
        table = pd.DataFrame(rows)
        x = range(len(table))
        ax.bar(
            [i - 0.2 for i in x],
            table["flag_rate"],
            width=0.4,
            color=theme.PURPLE,
            label="Flag rate",
        )
        ax.bar(
            [i + 0.2 for i in x],
            table["false_positive_rate"],
            width=0.4,
            color=theme.MANGO,
            label="False positive rate",
        )
        ax.set_xticks(list(x), table["group"], rotation=20)
        _style(ax, attribute.replace("_", " ").capitalize())
    axes[0].legend(frameon=False)
    _save(fig, path)


def results_markdown(run: RunArtifacts) -> str:
    m = run.metrics
    lgbm, logit = m["models"]["lightgbm"], m["models"]["logistic"]
    ranking = pd.DataFrame(
        [{"model": label, **m["models"][name]["test"]} for name, label in MODEL_LABELS.items()]
    )
    decisions = pd.DataFrame(
        [
            {
                "rule": rule,
                **{
                    k: v
                    for k, v in lgbm["test_decisions"][rule].items()
                    if k in ("threshold", "precision", "recall", "flag_rate", "cost_per_customer")
                },
            }
            for rule in ("default_0.5", "f1_optimal", "cost_optimal")
        ]
    )
    fairness = pd.DataFrame(m["fairness"]["summary"])
    importance = pd.DataFrame(m["global_importance"]).head(8)[["description", "mean_abs_shap"]]
    lines = [
        "# Results",
        "",
        f"Test set: {m['rows']['test']:,} customers, never used for training or tuning. "
        f"Costs: missed default = {m['costs']['false_negative']:g}, "
        f"declined good customer = {m['costs']['false_positive']:g}. "
        f"LightGBM used {m['lightgbm_trees']} trees after early stopping.",
        "",
        "## Ranking quality (threshold-free)",
        "",
        markdown_table(ranking),
        "",
        "## LightGBM decisions on the test set under three threshold rules",
        "",
        markdown_table(decisions),
        "",
        f"The logistic baseline at its own cost-optimal threshold "
        f"({logit['thresholds']['cost_optimal']:.2f}) costs "
        f"{logit['test_decisions']['cost_optimal']['cost_per_customer']:.3f} per customer.",
        "",
        "## Sensitivity to the cost assumption",
        "",
        "Threshold chosen on validation data for each cost ratio, outcomes on the test set.",
        "",
        markdown_table(pd.DataFrame(m["cost_sensitivity"])),
        "",
        "## Top SHAP drivers",
        "",
        markdown_table(importance),
        "",
        f"## Fairness at threshold {m['fairness']['threshold']:.2f}",
        "",
        markdown_table(fairness),
        "",
    ]
    for attribute, rows in m["fairness"]["by_group"].items():
        lines += [f"### {attribute}", "", markdown_table(pd.DataFrame(rows)), ""]
    lines += [
        "![Precision-recall](figures/pr_curves.png)",
        "![Threshold](figures/threshold_costs.png)",
        "![SHAP](figures/shap_importance.png)",
        "![Fairness](figures/fairness_rates.png)",
    ]
    return "\n".join(lines) + "\n"


def write_report(run: RunArtifacts, reports_dir: Path) -> Path:
    figures = reports_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    plot_pr_curves(run, figures / "pr_curves.png")
    plot_threshold_costs(run, figures / "threshold_costs.png")
    plot_shap_importance(run, figures / "shap_importance.png")
    plot_fairness(run, figures / "fairness_rates.png")
    path = reports_dir / "results.md"
    path.write_text(results_markdown(run))
    return path
