"""Check normal-only PCA reconstruction and reproducible nested references."""

from pathlib import Path

import numpy as np
import pytest
import torch

pytest.importorskip("subspacead.core.pca", reason="Run sh scripts/bootstrap_upstream.sh for official-code integration tests")

from subspacead.core.pca import PCAModel
from subspacead.post_process.scoring import calculate_anomaly_scores

from subspacead.local_pipeline import choose_references


def test_normal_subspace_rejects_orthogonal_defect() -> None:
    """A held-out on-subspace vector has no residual; an orthogonal one does."""
    normal = np.array([[-2, 0, 0], [-1, 0, 0], [1, 0, 0], [2, 0, 0]], dtype=np.float32)
    model = PCAModel(ev=0.99)
    model.device = torch.device("cpu")
    model.dtype = torch.float32
    params = model.fit(lambda: iter([normal]), 3, 4, 1)
    unseen = np.array([[0.5, 0, 0], [0.5, 3, 4]], dtype=np.float32)
    scores = calculate_anomaly_scores(unseen, params, "reconstruction")
    assert params["k"] == 1
    np.testing.assert_allclose(scores, [0, 25], atol=1e-5)


def test_reference_selection_is_nested_and_order_independent() -> None:
    """One/two/four shots share prefixes regardless of filesystem enumeration."""
    paths = [Path(f"train/good/{index:03d}.png") for index in range(10)]
    shots = 4
    four = choose_references(paths, shots, 42)
    assert choose_references(paths[::-1], 1, 42) == four[:1]
    assert choose_references(paths, 2, 42) == four[:2]
    assert len(set(four)) == shots
