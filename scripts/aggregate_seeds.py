"""Combine measured seed runs without mixing test sets or configurations."""

import argparse
import json
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main() -> None:
    """Validate replicate comparability, then save mean and sample SD."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", type=Path, default=[Path("results"), Path("results/seed43"), Path("results/seed44")])
    parser.add_argument("--outdir", type=Path, default=Path("results"))
    args = parser.parse_args()
    configs = [json.loads((run / "experiment_config.json").read_text()) for run in args.runs]
    baseline = configs[0]
    fixed_keys = ["test_list_sha256", "upstream_commit", "model_revision", "shots", "precision", "post_processing", "image_score"]
    fixed_settings = ["resolution", "aug_count", "pca_ev", "layers"]
    for config in configs:
        assert config["status"] == "complete"
        assert not config["smoke"]
        assert all(config[key] == baseline[key] for key in fixed_keys)
        assert all(config["config"][key] == baseline["config"][key] for key in fixed_settings)
    seeds = [config["config"]["seed"] for config in configs]
    assert len(set(seeds)) == len(seeds)
    metrics = pd.concat([pd.read_csv(run / "metrics.csv") for run in args.runs], ignore_index=True)
    assert len(metrics) == len(seeds) * len(baseline["shots"])
    metrics.to_csv(args.outdir / "metrics_by_seed.csv", index=False)
    keys = ["image_auroc", "pixel_auroc", "aupro_0_3", "mean_inference_seconds", "pca_fit_seconds"]
    summary = metrics.groupby("shots")[keys].agg(["mean", "std"])
    summary.columns = [f"{metric}_{statistic}" for metric, statistic in summary.columns]
    summary["seeds"] = len(seeds)
    summary.to_csv(args.outdir / "aggregate_metrics.csv")
    fig, axis = plt.subplots(figsize=(8, 4.7), layout="constrained")
    xs = np.arange(len(summary))
    for index, (key, label, color) in enumerate(zip(keys[:3], ["Image AUROC", "Pixel AUROC", "AUPRO @ 0.3"], ["#2576a8", "#e87f35", "#569a62"], strict=True)):
        values = 100 * summary[f"{key}_mean"].to_numpy()
        errors = 100 * summary[f"{key}_std"].to_numpy()
        bars = axis.bar(xs + (index - 1) * 0.25, values, yerr=errors, width=0.25, capsize=4, color=color, label=label)
        axis.bar_label(bars, fmt="%.2f", padding=7, fontsize=9)
    axis.set_xticks(xs, [f"{shots}-shot" for shots in summary.index])
    axis.set_ylim(0, 110)
    axis.set_yticks([0, 25, 50, 75, 100])
    axis.set_ylabel("Metric (%) · mean ± sample standard deviation")
    axis.set_title(f"Bottle · {len(seeds)} reference-selection seeds · 83 test images")
    axis.legend(loc="lower right")
    fig.savefig(args.outdir / "few_shot_seed_comparison.png", dpi=260)
    plt.close(fig)
    lines = [
        "\n<!-- MULTISEED START -->\n\n## Repeated reference-selection seeds\n",
        f"Completed seeds {', '.join(map(str, seeds))} with the same complete 83-image test split, backbone, resolution and evaluation settings. "
        "Values below are mean ± sample standard deviation in percentage points across reference selections; they are not confidence intervals. "
        "The detailed results and qualitative figure above use the primary seed 42.\n",
        "| Shots | Image AUROC (%) | Pixel AUROC (%) | AUPRO @ 0.3 (%) |",
        "| --- | --- | --- | --- |",
    ]
    for shots, row in summary.iterrows():
        values = [f"{100 * row[f'{key}_mean']:.2f} ± {100 * row[f'{key}_std']:.2f}" for key in keys[:3]]
        lines.append(f"| {shots} | {' | '.join(values)} |")
    lines.extend(
        [
            "",
            "![Three-seed comparison](few_shot_seed_comparison.png)",
            "",
            "All per-seed measurements are in `metrics_by_seed.csv`; aggregate values are in `aggregate_metrics.csv`. "
            "Three seeds provide a preliminary sensitivity check, not a robust estimate of performance across categories.",
        ]
    )
    path = args.outdir / "meeting_summary.md"
    text = path.read_text().split("<!-- MULTISEED START -->")[0].rstrip()
    text = text.replace("**single seed only**", "**primary seed; three seeds evaluated below**")
    text = text.replace("one category, one seed,", "one category, three seeds,")
    path.write_text(text + "\n" + "\n".join(lines) + "\n")
    baseline["replicates"] = {
        "seeds": seeds,
        "run_directories": [str(run) for run in args.runs],
        "summary": "aggregate_metrics.csv",
        "raw_metrics": "metrics_by_seed.csv",
        "spread": "sample standard deviation (ddof=1)",
    }
    (args.outdir / "experiment_config.json").write_text(json.dumps(baseline, indent=2))


if __name__ == "__main__":
    main()
