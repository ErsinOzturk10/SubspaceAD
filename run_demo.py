"""Run the official SubspaceAD pipeline locally and save measured evidence."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import logging
import os
import platform
import resource
import subprocess
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
import psutil
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score
from subspacead.data.datasets import MVTecADDataset

from subspacead.local_pipeline import (
    MODEL_ID,
    MODEL_REVISION,
    ROOT,
    UPSTREAM_COMMIT,
    ExperimentConfig,
    LocalSubspaceAD,
    choose_references,
    official_aupro,
    synchronize,
)
from subspacead.local_report import make_figures, write_summary

LOGGER = logging.getLogger(__name__)
BOTTLE_TEST_COUNT = 83


def write_csv(path: Path, rows: list[dict]) -> None:
    """Save incrementally so completed experiments survive later failures."""
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_rgb(path: Path) -> Image.Image:
    """Decode an image outside the inference timer."""
    with Image.open(path) as image:
        return image.convert("RGB")


def parse_args() -> argparse.Namespace:
    """Parse local wrapper options; official-equivalent settings are documented."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="One normal and one image per defect type; no benchmark claim")
    parser.add_argument("--shots", nargs="+", type=int, default=[1, 2, 4])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resolution", type=int, default=336)
    parser.add_argument("--aug-count", type=int, default=10)
    parser.add_argument("--pca-ev", type=float, default=0.99)
    parser.add_argument("--device", choices=["auto", "mps", "cpu"], default="auto")
    parser.add_argument("--data", type=Path, default=ROOT / "datasets/mvtec-ad")
    parser.add_argument("--outdir", type=Path, default=ROOT / "results")
    return parser.parse_args()


def main() -> None:  # noqa: C901, PLR0915 - linear experiment orchestration and provenance recording
    """Execute frozen model inference, normal-only PCA, metrics and figures."""
    args = parse_args()
    if args.resolution % 14 or not 0 < args.pca_ev <= 1 or args.aug_count < 0:
        msg = "Resolution must be divisible by 14; variance in (0,1]; augmentation count nonnegative"
        raise ValueError(msg)
    out = args.outdir / "smoke" if args.smoke else args.outdir
    out.mkdir(parents=True, exist_ok=True)
    (ROOT / "logs").mkdir(exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(out / "run.log", mode="w")],
        force=True,
    )
    config = ExperimentConfig(resolution=args.resolution, aug_count=args.aug_count, pca_ev=args.pca_ev, seed=args.seed, device=args.device)
    handler = MVTecADDataset(str(args.data), "bottle")
    training = [Path(p) for p in handler.get_train_paths()]
    tests = [Path(p) for p in handler.get_test_paths()]
    if not training or not tests:
        msg = "Missing bottle dataset; run uv run python scripts/prepare_dataset.py"
        raise FileNotFoundError(msg)
    if args.smoke:
        tests = [next(p for p in tests if p.parent.name == kind) for kind in ("good", "broken_large", "broken_small", "contamination")]
    elif len(tests) != BOTTLE_TEST_COUNT:
        msg = f"Expected complete bottle test split of 83 images, found {len(tests)}"
        raise ValueError(msg)
    references = choose_references(training, max(args.shots), args.seed)
    if set(references) & set(tests) or any(p.parent.name != "good" or p.parent.parent.name != "train" for p in references):
        msg = "Reference/test split separation failed"
        raise ValueError(msg)
    mask_arrays = []
    for path in tests:
        if path.parent.name != "good" and not Path(handler.get_ground_truth_path(str(path))).exists():
            msg = f"Missing anomalous ground-truth mask for {path}"
            raise FileNotFoundError(msg)
        mask_arrays.append(handler.get_ground_truth_mask(str(path), (args.resolution, args.resolution)))
    masks = np.stack(mask_arrays)
    labels = np.array([int(p.parent.name != "good") for p in tests], dtype=np.uint8)
    packages = ["torch", "torchvision", "transformers", "numpy", "opencv-python", "scikit-learn", "scipy", "pillow", "matplotlib", "streamlit"]
    info = {
        "status": "running",
        "created_at": datetime.now(ZoneInfo("Europe/Amsterdam")).isoformat(),
        "experiment": "Preliminary Apple Silicon experiment; not a paper benchmark reproduction",
        "config": asdict(config),
        "upstream_url": "https://github.com/CLendering/SubspaceAD",
        "upstream_commit": UPSTREAM_COMMIT,
        "model": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "hardware": subprocess.check_output(["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        if platform.system() == "Darwin"
        else platform.processor(),
        "system_memory_gib": psutil.virtual_memory().total / 1024**3,
        "packages": {name: importlib.metadata.version(name) for name in packages},
        "smoke": args.smoke,
        "shots": args.shots,
        "test_count": len(tests),
        "normal_test_count": int((labels == 0).sum()),
        "anomalous_test_count": int(labels.sum()),
        "reference_paths": [str(p.relative_to(args.data)) for p in references],
        "test_paths": [str(p.relative_to(args.data)) for p in tests],
        "test_list_sha256": hashlib.sha256("\n".join(str(p.relative_to(args.data)) for p in tests).encode()).hexdigest(),
        "precision": "float32 extraction, CPU PCA and reconstruction; upstream PCA export cast back to float32",
        "post_processing": "official bilinear resize to evaluation resolution, 3x3 Gaussian blur sigma=4; no masking/filtering",
        "image_score": "official mean of highest 1% of raw map values; uncalibrated squared residual",
        "pixel_evaluation": f"Pooled raw maps and nearest-neighbor masks at {args.resolution}x{args.resolution}",
        "aupro": "official compute_aupro; 300 thresholds; 8-connectivity; FPR integral normalized over [0,0.3]",
        "timing": (
            "Model loading and one-image warmup separate. Per-image timer includes processor, forward, CPU transfer, "
            "reconstruction, smoothing and image aggregation; excludes disk I/O, metrics and plots. MPS synchronized at both boundaries."
        ),
        "memory": (
            "Process peak RSS from getrusage; includes CPU allocations. MPS current/driver allocations sampled after each image; "
            "these are sampled maxima, not GPU peak usage. Unified-memory values must not be added together."
        ),
        "reference_selection": (
            "Python Random(seed).shuffle(sorted(train/good)); nested prefixes for 1/2/4 shots; "
            "ten independent upstream rotations per reference, torch seed=seed+reference_index"
        ),
        "modifications": [
            "Runtime override of extractor.DEVICE for MPS/CPU",
            "PCAModel CPU device and float32 dtype override",
            "Cached fixed reference features for two PCA passes",
            "Base-layer indices -4,-5 per official backbone_ablation.sh",
            "np.trapz -> np.trapezoid in official AUPRO for NumPy compatibility",
            "Shared display scale, raw pooled metric maps, separate synchronized timers",
        ],
    }
    manifest_path = args.data / "bottle_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        info["dataset"] = {key: value for key, value in manifest.items() if key != "files"}
        info["dataset_manifest_sha256"] = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    (out / "experiment_config.json").write_text(json.dumps(info, indent=2))
    model = LocalSubspaceAD(config)
    info["model_load_seconds"] = model.model_load_seconds
    synchronize(model.device)
    start = time.perf_counter()
    model.extract(load_rgb(references[0]))
    synchronize(model.device)
    info["warmup_seconds"] = time.perf_counter() - start
    LOGGER.info("Model loaded in %.3fs; warmup %.3fs; device=%s", model.model_load_seconds, info["warmup_seconds"], model.device)
    metrics, predictions, all_maps = [], [], {}
    for shots in args.shots:
        LOGGER.info("Starting %d-shot on %d test images", shots, len(tests))
        fitting = model.fit([load_rgb(p) for p in references[:shots]])
        assert model.params is not None
        subspace_dir = out / "subspaces"
        subspace_dir.mkdir(exist_ok=True)
        np.savez_compressed(subspace_dir / f"{shots}shot.npz", **model.params)
        maps, times, scores = [], [], []
        sampled_rss, sampled_mps, sampled_driver = [], [], []
        for index, path in enumerate(tests):
            anomaly_map, score, elapsed = model.predict(load_rgb(path))
            maps.append(anomaly_map)
            scores.append(score)
            times.append(elapsed)
            raw_dir = out / "heatmaps" / f"{shots}shot" / path.parent.name
            raw_dir.mkdir(parents=True, exist_ok=True)
            np.save(raw_dir / f"{path.stem}.npy", anomaly_map)
            predictions.append(
                {
                    "shots": shots,
                    "seed": args.seed,
                    "path": str(path.relative_to(args.data)),
                    "defect_type": path.parent.name,
                    "is_anomaly": int(labels[index]),
                    "score": score,
                    "inference_seconds": elapsed,
                }
            )
            sampled_rss.append(psutil.Process().memory_info().rss)
            if model.device.type == "mps":
                sampled_mps.append(torch.mps.current_allocated_memory())
                sampled_driver.append(torch.mps.driver_allocated_memory())
            if (index + 1) % 10 == 0 or index + 1 == len(tests):
                LOGGER.info("%d-shot: %d/%d; mean inference %.3fs", shots, index + 1, len(tests), np.mean(times))
        stacked = np.stack(maps)
        all_maps[shots] = stacked
        row = {
            "shots": shots,
            "seed": args.seed,
            "test_images": len(tests),
            "normal_images": int((labels == 0).sum()),
            "anomalous_images": int(labels.sum()),
            "image_auroc": float(roc_auc_score(labels, scores)),
            "pixel_auroc": float(roc_auc_score(masks.ravel(), stacked.ravel())),
            "aupro_0_3": official_aupro(stacked, masks),
            "mean_inference_seconds": float(np.mean(times)),
            "median_inference_seconds": float(np.median(times)),
            "total_inference_seconds": sum(times),
            **fitting,
            "model_load_seconds": model.model_load_seconds,
            "warmup_seconds": info["warmup_seconds"],
            "process_peak_rss_gib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**3 if platform.system() == "Darwin" else 1024**2),
            "sampled_rss_max_gib": max(sampled_rss) / 1024**3,
            "sampled_mps_tensor_max_gib": max(sampled_mps, default=0) / 1024**3,
            "sampled_mps_driver_max_gib": max(sampled_driver, default=0) / 1024**3,
            "device": str(model.device),
        }
        metrics.append(row)
        write_csv(out / "metrics.csv", metrics)
        write_csv(out / "image_scores.csv", predictions)
        LOGGER.info("Measured result: %s", json.dumps(row))
    info["actual_device"] = str(model.device)
    info["status"] = "complete"
    info["heatmap_display_vmin"] = 0.0
    info["heatmap_raw_max"] = float(max(array.max() for array in all_maps.values()))
    info["heatmap_display_vmax"] = float(np.quantile(np.concatenate([array.ravel() for array in all_maps.values()]), 0.999))
    info["heatmap_display_policy"] = "Pooled 99.9th residual percentile across all images and shot settings; upper 0.1% clipped for display only"
    (out / "experiment_config.json").write_text(json.dumps(info, indent=2))
    make_figures(out, tests, references, masks, all_maps, predictions, metrics, info)
    write_summary(out, info, metrics, predictions)
    LOGGER.info("Completed. Meeting figure: %s", out / "meeting_figure.png")


if __name__ == "__main__":
    main()
