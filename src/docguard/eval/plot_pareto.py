"""Generate Publication-Grade Ablation Figures & Markdown/LaTeX Tables from `eval_summary.json`.

Usage:
    python -m docguard.eval.plot_pareto \
        --summary-json outputs/eval_summary.json \
        --out-figure assets/ablation_results.png \
        --out-table outputs/results_table.md
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def render_ablation_figure_and_tables(
    summary_json: Path,
    out_figure: Path,
    out_table: Path,
) -> None:
    with summary_json.open("r", encoding="utf-8") as f:
        data: Dict[str, Dict[str, Any]] = json.load(f)

    if not data:
        raise ValueError(f"Empty evaluation summary: {summary_json}")

    models: List[str] = list(data.keys())
    risk_f1 = [float(data[m].get("risk_macro_f1", 0.0)) for m in models]
    field_f1 = [float(data[m].get("field_extraction_f1", 0.0)) for m in models]
    ground_r50 = [float(data[m].get("grounding_recall_at_50", 0.0)) for m in models]
    halluc = [float(data[m].get("ungrounded_hallucination_rate", 0.0)) for m in models]

    plt.rcParams.update({
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.8), gridspec_kw={"width_ratios": [1.45, 1.0]})

    # Panel A: Grouped Bar Chart across Core Verifiable Capabilities
    x = np.arange(len(models))
    width = 0.25
    b1 = ax1.bar(x - width, risk_f1, width, label="Risk Macro-F1 (%)", color="#2b5c8f")
    b2 = ax1.bar(x, field_f1, width, label="Structured Field F1 (%)", color="#388e7c")
    b3 = ax1.bar(x + width, ground_r50, width, label="Grounding R@IoU>=0.5 (%)", color="#d97a2b")

    ax1.set_ylabel("Score (%) ↑")
    ax1.set_title("(a) Multimodal Post-Training Alignment Comparison", fontweight="bold", pad=10)
    ax1.set_xticks(x)
    ax1.set_xticklabels(models, rotation=16, ha="right")
    ax1.set_ylim(0, 108)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(frameon=False, loc="upper left")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax1.annotate(
                f"{h:.1f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 2),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    # Panel B: Grounding Precision vs. Ungrounded Hallucination Trade-off (Pareto View)
    palette = ["#7f8c8d", "#5dade2", "#2e86c1", "#8e44ad", "#d35400", "#1e8449"]
    for idx, m in enumerate(models):
        color = palette[idx % len(palette)]
        ax2.scatter(halluc[idx], risk_f1[idx], s=130, color=color, edgecolors="black", linewidth=0.9, zorder=4)
        ax2.annotate(
            m,
            (halluc[idx], risk_f1[idx]),
            xytext=(6, 5),
            textcoords="offset points",
            fontsize=8.5,
            fontweight="semibold",
        )

    ax2.set_xlabel("Ungrounded Risk Hallucination Rate (%) ↓ (Lower is Better)")
    ax2.set_ylabel("Risk Macro-F1 (%) ↑")
    ax2.set_title("(b) Reliability Frontier: Accuracy vs. Hallucination", fontweight="bold", pad=10)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.invert_xaxis()  # Top-right = Pareto optimal (Low hallucination, High F1)

    fig.tight_layout()
    out_figure.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_figure, dpi=300, bbox_inches="tight")
    pdf_path = out_figure.with_suffix(".pdf")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)

    # Export Markdown + LaTeX booktabs summary tables
    md_lines = [
        "### Main Benchmark Results",
        "",
        "| Method | Schema Valid (%) ↑ | Risk Macro-F1 (%) ↑ | Field F1 (%) ↑ | Grounding R@0.5 (%) ↑ | Hallucination (%) ↓ | Avg `<think>` Chars |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    latex_lines = [
        "% Auto-generated LaTeX booktabs table for arXiv Technical Report",
        "\\begin{table}[t]",
        "\\centering",
        "\\small",
        "\\begin{tabular}{lcccccc}",
        "\\toprule",
        "Method & Schema (\\%) $\\uparrow$ & Risk F1 (\\%) $\\uparrow$ & Field F1 (\\%) $\\uparrow$ & R@0.5 (\\%) $\\uparrow$ & Halluc. (\\%) $\\downarrow$ & Len \\\\",
        "\\midrule",
    ]
    for m in models:
        s = data[m]
        md_lines.append(
            f"| **{m}** | {s.get('schema_valid_rate', 0):.2f} | {s.get('risk_macro_f1', 0):.2f} | "
            f"{s.get('field_extraction_f1', 0):.2f} | {s.get('grounding_recall_at_50', 0):.2f} | "
            f"{s.get('ungrounded_hallucination_rate', 0):.2f} | {s.get('avg_think_chars', 0):.1f} |"
        )
        safe_m = m.replace("_", "\\_").replace("&", "\\&")
        latex_lines.append(
            f"{safe_m} & {s.get('schema_valid_rate', 0):.2f} & {s.get('risk_macro_f1', 0):.2f} & "
            f"{s.get('field_extraction_f1', 0):.2f} & {s.get('grounding_recall_at_50', 0):.2f} & "
            f"{s.get('ungrounded_hallucination_rate', 0):.2f} & {s.get('avg_think_chars', 0):.1f} \\\\"
        )

    latex_lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\caption{Comparison of post-training paradigms on VLM-DocGuard benchmark.}",
        "\\label{tab:main_results}",
        "\\end{table}",
    ])

    out_table.parent.mkdir(parents=True, exist_ok=True)
    out_table.write_text("\n".join(md_lines) + "\n\n```latex\n" + "\n".join(latex_lines) + "\n```\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot ablation & Pareto charts from eval_summary.json.")
    parser.add_argument("--summary-json", type=Path, default=Path("outputs/eval_summary.json"))
    parser.add_argument("--out-figure", type=Path, default=Path("assets/ablation_results.png"))
    parser.add_argument("--out-table", type=Path, default=Path("outputs/results_table.md"))
    args = parser.parse_args()

    render_ablation_figure_and_tables(args.summary_json, args.out_figure, args.out_table)
    print(f"[DocGuard Plotter] Saved figure to {args.out_figure} and table to {args.out_table}")


if __name__ == "__main__":
    main()
