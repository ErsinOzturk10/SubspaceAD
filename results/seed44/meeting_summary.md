# SubspaceAD: preliminary Apple Silicon experiment

## Research objective
Establish a reproducible local proof of concept of training-free industrial anomaly detection before expanding to a benchmark reproduction. These are **local experimental measurements**, not published paper results.

## Method
Frozen DINOv2-with-registers-base patch features, mean aggregation of hidden states -4 and -5 (the official base-backbone ablation setting), normal-only PCA at explained variance 0.99, squared feature reconstruction residual, official bilinear upsampling and Gaussian smoothing. Image scores average the highest 1% of map values. No fine-tuning, test-set fitting, calibrated probabilities, or classification threshold.

Official source: https://github.com/CLendering/SubspaceAD, commit `ef56d5c8ab2f1feb7dda1c93b25cc3f73f0960d7`. Paper: https://arxiv.org/abs/2602.23013. Model revision: `a1d738ccfa7ae170945f210395d99dde8adb1805`.

## Hardware and environment
Detected Apple M3 Max, 36 GiB unified memory; macOS-14.6-arm64-arm-64bit; Python 3.12.12; PyTorch 2.5.1; transformers 4.57.6; device **mps**. Existing uv environment retained. Float32 feature extraction/reconstruction and CPU float32 PCA. MPS fallback enabled before importing torch.

## Experimental configuration
Bottle category from MVTec AD; 83 test images (20 normal, 63 anomalous). Resolution 336 x 336, batch size 1, 10 upstream random rotations plus the original per normal reference. Nested reproducible reference subsets; seed 44; **single seed only**. Reference order: bottle/train/good/135.png, bottle/train/good/093.png, bottle/train/good/030.png, bottle/train/good/119.png. Same test list and scoring settings for every shot count. The complete 83-image bottle test split was evaluated.

## Actual measured results

| Shots | Image AUROC (%) | Pixel AUROC (%) | AUPRO @ 0.3 (%) | Mean inference (s/image) | PCA fit (s) | PCA dimensions |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 100.00 | 98.23 | 95.37 | 0.0388 | 0.060 | 477 |
| 2 | 100.00 | 98.40 | 95.59 | 0.0387 | 0.051 | 511 |
| 4 | 100.00 | 98.44 | 95.69 | 0.0398 | 0.074 | 527 |

Model loading: 0.674 s; one-image warmup: 0.158 s, excluded from inference. Inference times include preprocessing, forward pass, CPU transfer, reconstruction, smoothing and image-score aggregation, and exclude image disk I/O, metrics and plotting. MPS is synchronized before and after timing. Reference extraction and PCA fitting are separate columns in `metrics.csv`.

Pixel metrics pool raw maps and nearest-neighbor masks at the inference resolution, rather than full native resolution. AUPRO uses the official function, 8-connectivity, 300 thresholds and normalized FPR interval [0, 0.3]. No per-image min-max normalization enters the metrics.

Peak process RSS observed through the end of inference/metrics: 1.78 GiB. Maximum sampled MPS tensor allocation: 0.32 GiB; sampled driver allocation: 1.39 GiB. MPS values are snapshots, not GPU peaks; unified-memory measurements overlap and must not be added.

## Representative visual examples

![One-shot qualitative examples](meeting_figure.png)

The first sorted normal test image and first image of each defect subtype are displayed, rather than selecting examples by their score. All heatmaps and overlays across shot settings share [0, 82.2468] squared-residual display bounds. Bounds use the maximum observed evaluation residual for display only. Individual examples are in `qualitative/`, colored maps in `heatmaps/`, and overlays in `overlays/`. Raw float32 `.npy` maps preserve unnormalized scores.

## Observed failure cases and ambiguity
At 1-shot, the highest-scoring normal is `bottle/test/good/006.png` (score 22.8524); the lowest-scoring anomaly is `bottle/test/contamination/001.png` (score 23.3662). There are 0 normal/anomalous pairs with anomalous score ≤ normal score. Inspect `qualitative/score_extremes.png` for these difficult examples. These are score extremes, not thresholded false positives or false negatives. Pixel AUROC and AUPRO below 100% reflect incomplete localization and/or background response; low resolution may obscure small defects.

## Limitations
This is a preliminary Apple Silicon experiment, not a full reproduction of the published benchmark: one category, one seed, a smaller backbone, lower resolution and fewer augmentations. Full-resolution pixel evaluation and uncertainty across reference selections remain untested. CPU float32 PCA and fixed cached augmentations are documented local implementation choices. Mirror integrity was verified against its pinned file hashes and PNG decoding; bytes were not independently compared against the official MVTec archive. Data license: CC BY-NC-SA 4.0, non-commercial research; attribution and license are retained under `datasets/mvtec-ad/bottle/`. A full comparison to published aggregate MVTec results would be inappropriate.

## Proposed next experiments
1. Repeat nested 1/2/4-shot evaluation for at least five reference-selection seeds and report mean ± standard deviation.
2. Compare 336, 448 and 672 px using identical references, recording small-defect localization and runtime.
3. Evaluate DINOv2 registers large and the published configuration after local validation.
4. Extend to all MVTec categories and independently verify the data against the official archive.
5. Calibrate any future operating threshold using a separate validation protocol.

## Reproduction
From the project root: `uv sync --locked`, `sh scripts/bootstrap_upstream.sh`, `uv run python scripts/prepare_dataset.py`, `uv run python scripts/prepare_model.py`, then `uv run python run_demo.py --shots 1 2 4 --seed 42`. Use `--smoke --shots 1` for the diagnostic smoke test and `--device cpu` for CPU fallback. Launch the interactive demo with `uv run streamlit run app.py`.
