"""Apple Silicon adapter around official feature extraction, PCA and scoring."""

from __future__ import annotations

import importlib.util
import logging
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from huggingface_hub import snapshot_download

from subspacead.core import extractor as upstream_extractor
from subspacead.core.pca import PCAModel
from subspacead.data.transforms import get_augmentation_transform
from subspacead.post_process.scoring import aggregate_image_score, calculate_anomaly_scores, post_process_map

if TYPE_CHECKING:
    from collections.abc import Sequence

    from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
UPSTREAM_COMMIT = "ef56d5c8ab2f1feb7dda1c93b25cc3f73f0960d7"
MODEL_ID = "facebook/dinov2-with-registers-base"
MODEL_REVISION = "a1d738ccfa7ae170945f210395d99dde8adb1805"
LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class ExperimentConfig:
    """Fixed local settings; base layers follow upstream backbone ablation."""

    resolution: int = 336
    aug_count: int = 10
    pca_ev: float = 0.99
    seed: int = 42
    device: str = "auto"
    layers: tuple[int, ...] = (-4, -5)


def synchronize(device: torch.device) -> None:
    """Wait for accelerator work before recording a wall-clock boundary."""
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize(device)


def choose_references(paths: Sequence[Path], shots: int, seed: int) -> list[Path]:
    """Choose nested references, independently of labels or test scores."""
    selected = sorted(paths)
    random.Random(seed).shuffle(selected)  # noqa: S311 - reproducible sampling, not cryptography
    if not 1 <= shots <= len(selected):
        msg = "Shot count exceeds available normal training images"
        raise ValueError(msg)
    return selected[:shots]


class LocalSubspaceAD:
    """Reuse upstream math, with CPU float32 PCA and MPS float32 features."""

    def __init__(self, config: ExperimentConfig) -> None:
        """Load the pinned backbone onto the requested local device."""
        self.config = config
        torch.set_num_threads(6)
        device = config.device
        if device == "auto":
            device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.device = torch.device(device)
        upstream_extractor.DEVICE = self.device
        start = time.perf_counter()
        # Download separately if needed; subsequent loading uses this exact snapshot.
        self.model_path = snapshot_download(
            MODEL_ID, revision=MODEL_REVISION, allow_patterns=["config.json", "preprocessor_config.json", "model.safetensors"], local_files_only=True
        )
        self.extractor = upstream_extractor.FeatureExtractor(self.model_path)
        self.extractor.model = self.extractor.model.float()
        self.extractor.model.requires_grad_(requires_grad=False)
        synchronize(self.device)
        self.model_load_seconds = time.perf_counter() - start
        self.params: dict[str, Any] | None = None

    def extract(self, image: Image.Image) -> np.ndarray:
        """Call the original extractor; move to CPU on an unsupported MPS op."""
        try:
            tokens, _, _ = self.extractor.extract_tokens(
                [image.convert("RGB")],
                self.config.resolution,
                list(self.config.layers),
                "mean",
            )
        except (NotImplementedError, RuntimeError) as error:
            if self.device.type != "mps" or not any(word in str(error).lower() for word in ("mps", "metal", "not implemented")):
                raise
            LOGGER.exception("MPS operation failed; continuing with CPU features")
            self.device = torch.device("cpu")
            upstream_extractor.DEVICE = self.device
            self.extractor.model.to(self.device)
            return self.extract(image)
        if tokens.dtype != np.float32 or not np.isfinite(tokens).all():
            msg = "Expected finite float32 patch features"
            raise ValueError(msg)
        return np.asarray(tokens[0], dtype=np.float32)

    def fit(self, images: Sequence[Image.Image]) -> dict[str, float | int]:
        """Fit only supplied normal references, caching identical PCA pass inputs."""
        if not images:
            msg = "At least one normal reference is required"
            raise ValueError(msg)
        start = time.perf_counter()
        features = []
        transform = get_augmentation_transform(["rotate"], self.config.resolution)
        for index, image in enumerate(images):
            # Nested shot settings reuse the same augmentation draws per reference.
            torch.manual_seed(self.config.seed + index)
            random.seed(self.config.seed + index)
            variants = [image.convert("RGB")]
            variants.extend(transform(image.convert("RGB")) for _ in range(self.config.aug_count))
            for variant in variants:
                tokens = self.extract(variant)
                features.append(tokens.reshape(-1, tokens.shape[-1]))
        synchronize(self.device)
        feature_seconds = time.perf_counter() - start
        pca = PCAModel(ev=self.config.pca_ev)
        pca.device = torch.device("cpu")
        pca.dtype = torch.float32
        start = time.perf_counter()
        self.params = pca.fit(lambda: iter(features), features[0].shape[1], sum(len(x) for x in features), len(features))
        # Upstream exports float64 arrays; reconstruction casts them to feature dtype.
        for key, value in self.params.items():
            if isinstance(value, np.ndarray):
                self.params[key] = value.astype(np.float32)
        pca_seconds = time.perf_counter() - start
        return {
            "reference_feature_seconds": feature_seconds,
            "pca_fit_seconds": pca_seconds,
            "pca_components": self.params["k"],
            "reference_tokens": sum(len(x) for x in features),
            "fit_total_seconds": feature_seconds + pca_seconds,
        }

    def predict(self, image: Image.Image) -> tuple[np.ndarray, float, float]:
        """Return raw residual map, top-1%-mean image score and measured seconds."""
        if self.params is None:
            msg = "Fit the normal subspace first"
            raise RuntimeError(msg)
        synchronize(self.device)
        start = time.perf_counter()
        tokens = self.extract(image)
        h, w, channels = tokens.shape
        residual = calculate_anomaly_scores(tokens.reshape(-1, channels), self.params, "reconstruction", 0)
        anomaly_map = post_process_map(residual.reshape(h, w), self.config.resolution)
        score = aggregate_image_score(anomaly_map, "mtop1p")
        synchronize(self.device)
        elapsed = time.perf_counter() - start
        if not np.isfinite(anomaly_map).all() or not np.isfinite(score):
            msg = "Nonfinite anomaly prediction"
            raise ValueError(msg)
        return anomaly_map, score, elapsed


def official_aupro(maps: np.ndarray, masks: np.ndarray) -> float:
    """Load the official evaluation function without invoking its benchmark CLI."""
    spec = importlib.util.spec_from_file_location("official_subspacead_benchmark", ROOT / "vendor/SubspaceAD/main.py")
    if spec is None or spec.loader is None:
        msg = "Cannot load the pinned official benchmark"
        raise ImportError(msg)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return float(module.compute_aupro(maps, masks, fpr_limit=0.3, num_thresholds=300, connectivity=8))
