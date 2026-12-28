# SubspaceAD local Apple Silicon experiment

This project runs the **official SubspaceAD implementation** with a small local adapter. It is a preliminary bottle-category experiment, not a reproduction of the published aggregate MVTec benchmark. Start with [the meeting summary](results/meeting_summary.md), [qualitative figure](results/meeting_figure.png), and [three-seed comparison](results/few_shot_seed_comparison.png).

## Run on this workspace

All Python commands use uv and the existing project `.venv`. Global Python and Conda environments are untouched.

```sh
uv sync --locked
sh scripts/bootstrap_upstream.sh
uv run python scripts/prepare_dataset.py
uv run python scripts/prepare_model.py

# Four genuine images: one normal, one of each defect subtype
uv run python run_demo.py --smoke --shots 1

# Complete bottle test split: 20 normal + 63 anomalous images
uv run python run_demo.py --shots 1 2 4 --seed 42
uv run python run_demo.py --shots 1 2 4 --seed 43 --outdir results/seed43
uv run python run_demo.py --shots 1 2 4 --seed 44 --outdir results/seed44
uv run python scripts/aggregate_seeds.py

# Interactive demo; open the local address printed by Streamlit
uv run streamlit run app.py --server.address 127.0.0.1
```

Downloads are resumable at the file level. Existing files are verified before reuse. Model weights use the pinned local Hugging Face snapshot after preparation; inference does not require network access. The first run may build library/font caches. Use `--device cpu` for CPU inference; `auto` prefers MPS. `PYTORCH_ENABLE_MPS_FALLBACK=1` is set before importing PyTorch.

The app accepts multiple normal-reference uploads or local training examples, fits PCA, and accepts a test upload or local test example. Frozen DINOv2 weights and fitted reference subspaces are cached separately. Changing references or explained variance requires a matching fit. Maps use a fixed, editable display scale; colors may clip above its upper bound. Raw scores remain unchanged. Scores are reconstruction residuals, not probabilities, and no classification threshold is applied.

## Provenance and environment

- Official code: <https://github.com/CLendering/SubspaceAD>, commit `ef56d5c8ab2f1feb7dda1c93b25cc3f73f0960d7` (Apache-2.0). The clone lives in `vendor/SubspaceAD`, is ignored by the parent Git repository, and is recreated by the pinned bootstrap script. No second Python environment is created inside it.
- Paper: <https://arxiv.org/abs/2602.23013>; project: <https://clendering.github.io/SubspaceAD/>.
- Backbone: `facebook/dinov2-with-registers-base`, revision `a1d738ccfa7ae170945f210395d99dde8adb1805`; frozen float32 weights in `.cache/huggingface`.
- Detected hardware: Apple M3 Max, 36 GiB unified memory, macOS 14.6 ARM64. This differs from the M3 Pro stated in the request; reports use the detected hardware.
- Existing Python 3.12 was retained. Its initial Conda-derived 3.12.9 interpreter segfaulted while importing `readline` in pytest. The project `.venv` was rebuilt with the already installed uv-managed **3.12.12**, pinned in `.python-version`. No global installation was changed.
- PyTorch **2.5.1** and torchvision **0.20.1** are pinned as a matched ARM64 pair. The initial latest PyTorch 2.15.0 caused an uncaught Metal exception on this macOS version: `-[MPSNDArray arrayViewWithShape:strides:]: unrecognized selector`. The evidence is in `logs/mps-torch-2.15-crash.log`.
- OpenCV is restricted to `<5`: the initial 5.1 resolution triggered an unnecessary native source build; 4.14.0 has a compatible ARM64 wheel.
- Ruff is pinned to 0.14.9 to match the existing pre-commit hook. Existing hook and CI YAML files are preserved. Other dependencies are recorded exactly in `uv.lock`; installed measurement versions are recorded in each run's JSON.
- The upstream requirements mention anomalib, but the executed extraction/PCA/scoring/evaluation path does not import it. It is deliberately omitted. No CUDA-only package is installed on this Mac.

## Data and license

Only the complete **bottle** category is downloaded: 209 training normals, 83 test images, and 63 ground-truth masks. The folder layout is `datasets/mvtec-ad/bottle/{train/good,test/{good,broken_large,broken_small,contamination},ground_truth/...}`.

Official dataset: <https://www.mvtec.com/research-teaching/datasets/mvtec-ad>. Public mirror: <https://huggingface.co/datasets/foersben/mvtec-ad>, pinned revision `c75b39616f84db43677bcc8228caaafaf5096d7f`. Both declare **CC BY-NC-SA 4.0**, including the non-commercial restriction. This PhD research experiment uses that license; dataset attribution and license files are retained in the category directory.

The downloader checks mirror LFS SHA256 values, sizes, PNG decoding, exact split counts and anomalous-mask correspondence. `datasets/mvtec-ad/bottle_manifest.json` lists local checksums. This verifies consistency with the mirror; it does not independently establish byte identity with the original MVTec archive. All visualizations use genuine dataset images and supplied masks.

If the mirror becomes inaccessible, use the download form on the official MVTec page, obtain the bottle archive/category and extract it under `datasets/mvtec-ad/`, preserving the category's `train`, `test`, `ground_truth`, `license.txt` and `readme.txt`. The full runner requires all 83 bottle test images and all anomalous masks. A manual dataset can run without the mirror manifest, but its source should be recorded separately.

Please cite the original dataset authors: Paul Bergmann et al., *MVTec AD — A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection*, CVPR 2019; and *The MVTec Anomaly Detection Dataset: A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection*, IJCV 2021.

## Official implementation reuse and modifications

`src/subspacead/__init__.py` extends this project's package search path to the pinned official checkout, avoiding a conflicting second package installation. `local_pipeline.py` calls these upstream methods directly:

1. `FeatureExtractor.extract_tokens`: original processor, register-token removal, frozen hidden states and feature aggregation.
2. `get_augmentation_transform(["rotate"], ...)`: original random rotations, ten per reference plus the original image.
3. `PCAModel.fit`: original two-pass covariance PCA and explained-variance component selection.
4. `calculate_anomaly_scores(..., "reconstruction", 0)`: original squared reconstruction residual.
5. `post_process_map`: original bilinear resize and 3 x 3 Gaussian blur, sigma 4.
6. `aggregate_image_score(..., "mtop1p")`: original mean of top 1% of map values.
7. `compute_aupro` from upstream `main.py`: original connected-region metric, 300 thresholds, FPR cap 0.3.

The **only edit to official source** is `np.trapz` → `np.trapezoid` in `main.py`, because NumPy >=2.4 removed `trapz`. Its patch is saved at `results/upstream_numpy_compat.patch`; the bootstrap script applies it idempotently.

Local adapter choices, with no neural network training:

- Override the upstream module's CUDA/CPU device selector at runtime to select MPS or CPU; move to CPU on caught unsupported MPS operations. Native crashes cannot be caught in Python, which is why the compatible PyTorch version is pinned.
- Use float32 features and reconstruction. Set the official PCA object's device to CPU and dtype to float32; cast its exported arrays back to float32. PCA equations and component selection are unchanged. The upstream log text says “eigendecomposition on GPU”; the actual PCA device is explicitly CPU and is recorded as such.
- Use mean aggregation of hidden states **-4,-5**, matching the base-model setting in upstream `scripts/backbone_ablation.sh`. The generic default `-12,...,-18` is invalid for a 12-layer base model. The wrapper does not change to a hand-written feature extractor.
- Cache the exact normal-reference features once so the two PCA passes consume identical augmentations. Upstream's fresh feature generator redraws augmentations for each pass. This is a deliberate local reproducibility improvement, with unchanged PCA math.
- Use sorted training paths, a seeded Python shuffle, nested prefixes for 1/2/4 shots, and per-reference rotation seed `seed + index`. No test image or test label participates in subspace fitting.
- Use no background masking, CLAHE, crop, patch tiling, specular filter, or dropped PCA components. Resize to 336 x 336, batch 1, EV 0.99.
- Pool **raw** residual maps for pixel AUROC and AUPRO, and share one heatmap scale across examples/shot settings. The display upper bound is the pooled 99.9th residual percentile; the upper 0.1% is clipped for colors only. No independent min-max normalization is used.
- Use synchronized MPS timing around full per-image inference. Disk image decoding, evaluation and plotting are outside the timer. Model loading, warmup, reference extraction and PCA fitting are separate measurements.

The requested official arguments are supported (`--model_ckpt`, `--image_res`, `--k_shot`, `--aug_count`, `--pca_ev`, `--batch_size`, `--seed`). There is no upstream `--device` option. The wrapper supplies `--device` and `--smoke`, handles multiple shot settings in one loaded model, and adds reliable timing and saved artifacts. Do not invoke the upstream `--batched_zero_shot` mode for this experiment: it fits on test images and is outside this protocol.

## Outputs and interpretation

- `results/metrics.csv`: primary seed-42 measurements for 1/2/4 shots.
- `results/image_scores.csv`: every image score, label and measured inference time.
- `results/metrics_by_seed.csv`, `aggregate_metrics.csv`: all nine measurements and mean ± sample standard deviation over three seeds.
- `results/experiment_config.json`: complete settings, revisions, references, test-list digest, installed versions and runtime details.
- `results/heatmaps/{1,2,4}shot/<defect>/<image>.npy`: raw float32 residual maps for every test image; colored PNG examples are also saved.
- `results/qualitative/`, `results/overlays/`, `results/meeting_figure.png`, `results/score_distribution.png`, `results/few_shot_comparison.png`, `results/few_shot_seed_comparison.png`.
- `results/qualitative/score_extremes.png`: highest-scoring normal and lowest-scoring anomalous test image; these are not thresholded classification errors.
- `results/subspaces/*.npz`: fitted PCA parameters. Extra seeds have their own results directories. Diagnostic smoke outputs are separate under `results/smoke`.
- `logs/`: installation, download, crash and validation logs; each run also has its own `run.log`.

AUROC and AUPRO are measured at 336 x 336, not native 900 x 900. Image-level performance on bottle is not comparable to the paper's all-category mean. Three seeds provide only a preliminary measure of reference sensitivity. MPS inference includes CPU fallback for unsupported antialiased bicubic interpolation, as recorded in logs. Process peak RSS and sampled MPS allocations overlap in unified memory and must not be summed; MPS snapshots are not GPU peak measurements.

## Verification

```sh
uv run ruff check .
uv run ruff format --check .
uv run pytest -q
uv lock --locked
uv build --sdist --wheel
uv run python scripts/verify_app.py
```

Official-code numerical integration tests skip if the optional checkout has not been bootstrapped; the existing framework smoke test remains available. Full inference validation requires prepared real data and checkpoint files. The app validator exercises normal-reference fitting, normal/anomalous inference and PCA-setting invalidation. A CPU smoke test is available with:

```sh
uv run python run_demo.py --smoke --shots 1 --device cpu --outdir results/cpu_validation
```

The installed uv 0.9.17 reports an archive-extraction error during plain `uv build`; the explicit `--sdist --wheel` invocation builds both artifacts successfully. The original build-backend requirement and CI workflow are preserved. Evidence is in `logs/build-verbose.log` and `logs/build.log`.

To regenerate figures from saved maps without model inference, run `uv run python scripts/render_results.py`, then `uv run python scripts/aggregate_seeds.py` to restore the multi-seed summary section. The optional higher-resolution/backbone experiment was deferred; the complete 336 px evaluation and demonstration were prioritized.
