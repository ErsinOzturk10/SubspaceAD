"""Presentation figures and a summary generated strictly from measured results."""

# Ruff cannot wrap the rendered Markdown paragraphs without changing their source.
# ruff: noqa: E501

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize
from PIL import Image

if TYPE_CHECKING:
    from pathlib import Path

    from matplotlib.figure import Figure


COLORS = ("#2576a8", "#e87f35", "#569a62")


def display_images(path: Path, anomaly_map: np.ndarray, vmax: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Use a fixed score scale, with no per-image min-max normalization."""
    with Image.open(path) as source:
        image = np.array(source.convert("RGB").resize((anomaly_map.shape[1], anomaly_map.shape[0]), Image.Resampling.BICUBIC))
    heat = plt.colormaps["inferno"](Normalize(0, vmax, clip=True)(anomaly_map))[..., :3]
    # Fixed blend opacity keeps the display transformation identical for every image.
    overlay = np.clip(0.55 * image / 255.0 + 0.45 * heat, 0, 1)
    return image, heat, overlay


def example_figure(  # noqa: PLR0913 - explicit aligned figure inputs
    paths: list[Path], reference: Path, masks: np.ndarray, maps: np.ndarray, indices: list[int], scores: dict[str, float], vmax: float, title: str
) -> Figure:
    """Place reference, test, ground truth, residual map and overlay in each row."""
    fig, axes = plt.subplots(len(indices), 5, figsize=(15, 3 * len(indices)), squeeze=False, layout="constrained")
    with Image.open(reference) as source:
        ref = np.array(source.convert("RGB"))
    image_artist = None
    for row, index in enumerate(indices):
        path = paths[index]
        image, _, overlay = display_images(path, maps[index], vmax)
        axes[row, 0].imshow(ref)
        axes[row, 1].imshow(image)
        axes[row, 2].imshow(masks[index], cmap="gray", vmin=0, vmax=1)
        image_artist = axes[row, 3].imshow(maps[index], cmap="inferno", vmin=0, vmax=vmax)
        axes[row, 4].imshow(overlay)
        for axis in axes[row]:
            axis.set_xticks([])
            axis.set_yticks([])
            for spine in axis.spines.values():
                spine.set_visible(False)
        axes[row, 0].set_ylabel(path.parent.name.replace("_", " "), fontsize=12)
        axes[row, 1].set_xlabel(f"{path.name}  |  raw score {scores[str(path)]:.3f}", fontsize=10)
        if row == 0:
            for axis, name in zip(axes[row], ["Normal reference", "Unseen test image", "Ground truth", "Residual heatmap", "Overlay"], strict=True):
                axis.set_title(name, fontsize=12, weight="bold")
    fig.suptitle(title, fontsize=16, weight="bold")
    if image_artist is not None:
        fig.colorbar(
            image_artist, ax=axes[:, 3:5].ravel().tolist(), fraction=0.025, pad=0.02, label="Squared reconstruction residual (shared scale)", extend="max"
        )
    return fig


def make_figures(  # noqa: PLR0913, PLR0915 - independent publication figures from shared data
    out: Path,
    paths: list[Path],
    references: list[Path],
    masks: np.ndarray,
    all_maps: dict[int, np.ndarray],
    predictions: list[dict[str, Any]],
    metrics: list[dict[str, Any]],
    info: dict[str, Any],
) -> None:
    """Save consistent-scale maps, individual examples and comparative charts."""
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    for directory in ("qualitative", "overlays"):
        (out / directory).mkdir(exist_ok=True)
    indices = [next(i for i, p in enumerate(paths) if p.parent.name == kind) for kind in ("good", "broken_large", "broken_small", "contamination")]
    vmax = info["heatmap_display_vmax"]
    main_shots = min(all_maps)
    first_rows = [p for p in predictions if p["shots"] == main_shots]
    first_scores = {str(path): row["score"] for path, row in zip(paths, first_rows, strict=True)}
    for shots, maps in all_maps.items():
        rows = [p for p in predictions if p["shots"] == shots]
        scores = {str(path): row["score"] for path, row in zip(paths, rows, strict=True)}
        for index in indices:
            path = paths[index]
            key = f"{shots}shot_{path.parent.name}_{path.stem}"
            _, heat, overlay = display_images(path, maps[index], vmax)
            Image.fromarray((heat * 255).astype(np.uint8)).save(out / "heatmaps" / f"{key}.png")
            Image.fromarray((overlay * 255).astype(np.uint8)).save(out / "overlays" / f"{key}.png")
            fig = example_figure(
                paths, references[0], masks, maps, [index], scores, vmax, f"SubspaceAD · bottle · {shots}-shot · seed {info['config']['seed']}"
            )
            if shots > 1:
                fig.text(0.01, 0.01, f"First of {shots} normal references shown", fontsize=9)
            fig.savefig(out / "qualitative" / f"{key}.png", dpi=240)
            plt.close(fig)
    fig = example_figure(
        paths,
        references[0],
        masks,
        all_maps[main_shots],
        indices,
        first_scores,
        vmax,
        f"Preliminary Apple Silicon experiment · {main_shots}-shot SubspaceAD\nDINOv2 registers base · {info['config']['resolution']} px · PCA EV {info['config']['pca_ev']}",
    )
    fig.savefig(out / "meeting_figure.png", dpi=260)
    plt.close(fig)
    # Explicitly show score extremes, without assigning an uncalibrated threshold.
    normal = [i for i, p in enumerate(paths) if p.parent.name == "good"]
    anomalous = [i for i, p in enumerate(paths) if p.parent.name != "good"]
    difficult = [max(normal, key=lambda i: first_scores[str(paths[i])]), min(anomalous, key=lambda i: first_scores[str(paths[i])])]
    fig = example_figure(
        paths, references[0], masks, all_maps[main_shots], difficult, first_scores, vmax, "Score extremes · highest-scoring normal / lowest-scoring anomaly"
    )
    fig.savefig(out / "qualitative" / "score_extremes.png", dpi=240)
    plt.close(fig)
    if len(metrics) > 1:
        fig, axis = plt.subplots(figsize=(8, 4.5), layout="constrained")
        xs = np.arange(len(metrics))
        for offset, (key, label, color) in enumerate(
            zip(("image_auroc", "pixel_auroc", "aupro_0_3"), ("Image AUROC", "Pixel AUROC", "AUPRO @ 0.3"), COLORS, strict=True)
        ):
            bars = axis.bar(xs + (offset - 1) * 0.25, [100 * m[key] for m in metrics], width=0.25, label=label, color=color)
            axis.bar_label(bars, fmt="%.1f", fontsize=9, padding=3)
        axis.set_xticks(xs, [f"{m['shots']}-shot" for m in metrics])
        axis.set_ylim(0, 110)
        axis.set_yticks([0, 25, 50, 75, 100])
        axis.set_ylabel("Metric (%)")
        axis.set_title(f"Bottle · fixed {len(paths)}-image test set · seed {info['config']['seed']}")
        axis.legend(loc="lower right")
        fig.savefig(out / "few_shot_comparison.png", dpi=260)
        plt.close(fig)
    if not info["smoke"]:
        fig, axis = plt.subplots(figsize=(8, 4.5), layout="constrained")
        score_array = np.array([first_scores[str(p)] for p in paths])
        bins = np.linspace(score_array.min(), score_array.max(), 18).tolist()
        for group, color, label in ((normal, COLORS[0], "Normal"), (anomalous, COLORS[1], "Anomalous")):
            axis.hist(score_array[group], bins=bins, color=color, alpha=0.65, label=f"{label} (n={len(group)})")
            axis.plot(score_array[group], np.full(len(group), -0.3), "|", color=color, alpha=0.6)
        axis.set_xlabel("Raw image anomaly score (top 1% mean squared residual)")
        axis.set_ylabel("Number of test images")
        axis.set_title(f"Bottle score distribution · {main_shots}-shot · no classification threshold")
        axis.legend()
        fig.savefig(out / "score_distribution.png", dpi=260)
        plt.close(fig)


def write_summary(out: Path, info: dict[str, Any], metrics: list[dict[str, Any]], predictions: list[dict[str, Any]]) -> None:
    """Describe local measurements and their practical limitations in English."""
    first_shots = min(m["shots"] for m in metrics)
    rows = [p for p in predictions if p["shots"] == first_shots]
    high_normal = max((p for p in rows if not p["is_anomaly"]), key=lambda p: p["score"])
    low_anomaly = min((p for p in rows if p["is_anomaly"]), key=lambda p: p["score"])
    pair_inversions = sum(a["score"] <= n["score"] for a in rows if a["is_anomaly"] for n in rows if not n["is_anomaly"])
    table = "\n".join(
        f"| {m['shots']} | {100 * m['image_auroc']:.2f} | {100 * m['pixel_auroc']:.2f} | {100 * m['aupro_0_3']:.2f} | {m['mean_inference_seconds']:.4f} | {m['pca_fit_seconds']:.3f} | {m['pca_components']} |"
        for m in metrics
    )
    text = f"""# SubspaceAD: preliminary Apple Silicon experiment

## Research objective
Establish a reproducible local proof of concept of training-free industrial anomaly detection before expanding to a benchmark reproduction. These are **local experimental measurements**, not published paper results.

## Method
Frozen DINOv2-with-registers-base patch features, mean aggregation of hidden states -4 and -5 (the official base-backbone ablation setting), normal-only PCA at explained variance {info["config"]["pca_ev"]}, squared feature reconstruction residual, official bilinear upsampling and Gaussian smoothing. Image scores average the highest 1% of map values. No fine-tuning, test-set fitting, calibrated probabilities, or classification threshold.

Official source: https://github.com/CLendering/SubspaceAD, commit `{info["upstream_commit"]}`. Paper: https://arxiv.org/abs/2602.23013. Model revision: `{info["model_revision"]}`.

## Hardware and environment
Detected {info["hardware"]}, {info["system_memory_gib"]:.0f} GiB unified memory; {info["platform"]}; Python {info["python"]}; PyTorch {info["packages"]["torch"]}; transformers {info["packages"]["transformers"]}; device **{info["actual_device"]}**. Existing uv environment retained. Float32 feature extraction/reconstruction and CPU float32 PCA. MPS fallback enabled before importing torch.

## Experimental configuration
Bottle category from MVTec AD; {info["test_count"]} test images ({info["normal_test_count"]} normal, {info["anomalous_test_count"]} anomalous). Resolution {info["config"]["resolution"]} x {info["config"]["resolution"]}, batch size 1, {info["config"]["aug_count"]} upstream random rotations plus the original per normal reference. Nested reproducible reference subsets; seed {info["config"]["seed"]}; **single seed only**. Reference order: {", ".join(info["reference_paths"])}. Same test list and scoring settings for every shot count. {"This is a four-image smoke test; its metrics are diagnostic only." if info["smoke"] else "The complete 83-image bottle test split was evaluated."}

## Actual measured results

| Shots | Image AUROC (%) | Pixel AUROC (%) | AUPRO @ 0.3 (%) | Mean inference (s/image) | PCA fit (s) | PCA dimensions |
| --- | --- | --- | --- | --- | --- | --- |
{table}

Model loading: {info["model_load_seconds"]:.3f} s; one-image warmup: {info["warmup_seconds"]:.3f} s, excluded from inference. Inference times include preprocessing, forward pass, CPU transfer, reconstruction, smoothing and image-score aggregation, and exclude image disk I/O, metrics and plotting. MPS is synchronized before and after timing. Reference extraction and PCA fitting are separate columns in `metrics.csv`.

Pixel metrics pool raw maps and nearest-neighbor masks at the inference resolution, rather than full native resolution. AUPRO uses the official function, 8-connectivity, 300 thresholds and normalized FPR interval [0, 0.3]. No per-image min-max normalization enters the metrics.

Peak process RSS observed through the end of inference/metrics: {max(m["process_peak_rss_gib"] for m in metrics):.2f} GiB. Maximum sampled MPS tensor allocation: {max(m["sampled_mps_tensor_max_gib"] for m in metrics):.2f} GiB; sampled driver allocation: {max(m["sampled_mps_driver_max_gib"] for m in metrics):.2f} GiB. MPS values are snapshots, not GPU peaks; unified-memory measurements overlap and must not be added.

## Representative visual examples

![One-shot qualitative examples](meeting_figure.png)

The first sorted normal test image and first image of each defect subtype are displayed, rather than selecting examples by their score. All heatmaps and overlays across shot settings share [0, {info["heatmap_display_vmax"]:.4f}] squared-residual display bounds. The upper bound is the pooled 99.9th residual percentile over all test images and shot settings; only the upper 0.1% is clipped for display. Individual examples are in `qualitative/`, colored maps in `heatmaps/`, and overlays in `overlays/`. Raw float32 `.npy` maps preserve unnormalized scores.

## Observed failure cases and ambiguity
At {first_shots}-shot, the highest-scoring normal is `{high_normal["path"]}` (score {high_normal["score"]:.4f}); the lowest-scoring anomaly is `{low_anomaly["path"]}` (score {low_anomaly["score"]:.4f}). There are {pair_inversions} normal/anomalous pairs with anomalous score ≤ normal score. Inspect `qualitative/score_extremes.png` for these difficult examples. These are score extremes, not thresholded false positives or false negatives. Pixel AUROC and AUPRO below 100% reflect incomplete localization and/or background response; low resolution may obscure small defects.

## Limitations
This is a preliminary Apple Silicon experiment, not a full reproduction of the published benchmark: one category, one seed, a smaller backbone, lower resolution and fewer augmentations. Native-resolution pixel evaluation remains untested. CPU float32 PCA and fixed cached augmentations are documented local implementation choices. Mirror integrity was verified against its pinned file hashes and PNG decoding; bytes were not independently compared against the official MVTec archive. Data license: CC BY-NC-SA 4.0, non-commercial research; attribution and license are retained under `datasets/mvtec-ad/bottle/`. A full comparison to published aggregate MVTec results would be inappropriate.

## Proposed next experiments
1. Repeat nested 1/2/4-shot evaluation for at least five reference-selection seeds and report mean ± standard deviation.
2. Compare 336, 448 and 672 px using identical references, recording small-defect localization and runtime.
3. Evaluate DINOv2 registers large and the published configuration after local validation.
4. Extend to all MVTec categories and independently verify the data against the official archive.
5. Calibrate any future operating threshold using a separate validation protocol.

## Reproduction
From the project root: `uv sync --locked`, `sh scripts/bootstrap_upstream.sh`, `uv run python scripts/prepare_dataset.py`, `uv run python scripts/prepare_model.py`, then `uv run python run_demo.py --shots 1 2 4 --seed 42`. Use `--smoke --shots 1` for the diagnostic smoke test and `--device cpu` for CPU fallback. Launch the interactive demo with `uv run streamlit run app.py`.
"""
    (out / "meeting_summary.md").write_text(text)
