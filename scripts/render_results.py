"""Regenerate meeting figures from saved raw maps, without rerunning inference."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from subspacead.data.datasets import MVTecADDataset

from subspacead.local_pipeline import ROOT
from subspacead.local_report import make_figures, write_summary


def main() -> None:
    """Use a robust shared display scale while preserving every measured score."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "results")
    parser.add_argument("--data", type=Path, default=ROOT / "datasets/mvtec-ad")
    args = parser.parse_args()
    info = json.loads((args.run / "experiment_config.json").read_text())
    paths = [args.data / path for path in info["test_paths"]]
    references = [args.data / path for path in info["reference_paths"]]
    handler = MVTecADDataset(str(args.data), "bottle")
    resolution = info["config"]["resolution"]
    masks = np.stack([handler.get_ground_truth_mask(str(path), (resolution, resolution)) for path in paths])
    maps = {
        shots: np.stack([np.load(args.run / "heatmaps" / f"{shots}shot" / path.parent.name / f"{path.stem}.npy") for path in paths]) for shots in info["shots"]
    }
    with (args.run / "metrics.csv").open() as handle:
        metrics = [{key: value if key == "device" else float(value) for key, value in row.items()} for row in csv.DictReader(handle)]
    for row in metrics:
        for key in ("shots", "seed", "pca_components"):
            row[key] = int(row[key])
    with (args.run / "image_scores.csv").open() as handle:
        predictions = list(csv.DictReader(handle))
    for row in predictions:
        for key in ("shots", "seed", "is_anomaly"):
            row[key] = int(row[key])
        for key in ("score", "inference_seconds"):
            row[key] = float(row[key])
    info["heatmap_raw_max"] = float(max(array.max() for array in maps.values()))
    info["heatmap_display_vmin"] = 0.0
    info["heatmap_display_vmax"] = float(np.quantile(np.concatenate([array.ravel() for array in maps.values()]), 0.999))
    info["heatmap_display_policy"] = "Pooled 99.9th residual percentile across all images and shot settings; upper 0.1% clipped for display only"
    (args.run / "experiment_config.json").write_text(json.dumps(info, indent=2))
    make_figures(args.run, paths, references, masks, maps, predictions, metrics, info)
    write_summary(args.run, info, metrics, predictions)


if __name__ == "__main__":
    main()
