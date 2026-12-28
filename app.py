"""Interactive local demo using the same official SubspaceAD experiment adapter."""

from __future__ import annotations

import hashlib
import io
import json
import threading
from dataclasses import replace

import matplotlib as mpl
import numpy as np
import streamlit as st
from PIL import Image

from subspacead.local_pipeline import ROOT, ExperimentConfig, LocalSubspaceAD, choose_references

st.set_page_config(page_title="SubspaceAD · local bottle demo", layout="wide")


@st.cache_resource
def get_engine() -> tuple[LocalSubspaceAD, threading.RLock]:
    """Share frozen backbone weights; serialize mutable upstream device access."""
    return LocalSubspaceAD(ExperimentConfig()), threading.RLock()


@st.cache_data(show_spinner=False)
def fit_subspace(images: tuple[bytes, ...], explained_variance: float) -> tuple[dict, dict, float]:
    """Cache a separate fitted subspace for each reference set and variance."""
    engine, lock = get_engine()
    decoded = [Image.open(io.BytesIO(data)).convert("RGB") for data in images]
    with lock:
        engine.config = replace(engine.config, pca_ev=explained_variance)
        stats = engine.fit(decoded)
        assert engine.params is not None
        params = {key: value.copy() if isinstance(value, np.ndarray) else value for key, value in engine.params.items()}
        bound = max(float(engine.predict(image)[0].max()) for image in decoded)
    return params, stats, max(bound, 1e-6)


def main() -> None:  # noqa: PLR0915 - sequential Streamlit controls
    """Fit normal references and show uncalibrated residual maps on test images."""
    st.title("SubspaceAD · Apple Silicon demonstration")
    st.caption("Frozen DINOv2 registers base · 336 x 336 · official PCA reconstruction scoring · no fine-tuning")
    root = ROOT / "datasets/mvtec-ad/bottle"
    training = sorted((root / "train/good").glob("*.png"))
    test_paths = sorted((root / "test").glob("*/*.png"))
    st.sidebar.header("Normal subspace")
    variance = st.sidebar.slider("PCA explained variance", 0.90, 0.999, 0.99, 0.001, format="%.3f")
    reference_mode = st.sidebar.radio("Reference source", ["Local normal training images", "Upload normal images"])
    data: tuple[bytes, ...] = ()
    if reference_mode == "Local normal training images":
        options = [str(p.relative_to(root)) for p in training]
        default = [str(p.relative_to(root)) for p in choose_references(training, 1, 42)] if training else []
        selected = st.sidebar.multiselect("Normal references", options, default=default)
        data = tuple((root / p).read_bytes() for p in selected)
    else:
        uploads = st.sidebar.file_uploader("Upload verified normal reference images", type=["png", "jpg", "jpeg"], accept_multiple_files=True)
        data = tuple(upload.getvalue() for upload in uploads)
    st.sidebar.caption("Ten official random rotations per reference; seed 42. Only normal references may be fitted.")
    signature = hashlib.sha256(b"".join(hashlib.sha256(blob).digest() for blob in data) + repr(variance).encode()).hexdigest()
    if st.sidebar.button("Fit PCA subspace", type="primary", disabled=not data):
        with st.spinner("Extracting normal features and fitting CPU PCA…"):
            params, stats, bound = fit_subspace(data, variance)
        st.session_state["subspace"] = (signature, params, stats, bound)
    fit = st.session_state.get("subspace")
    if fit is None or fit[0] != signature:
        st.info("Select normal references and fit the PCA subspace to begin.")
        return
    _, params, stats, bound = fit
    st.sidebar.success(f"Fitted {len(data)} reference(s) · {stats['pca_components']} PCA dimensions")
    st.sidebar.caption(
        f"Reference extraction {stats['reference_feature_seconds']:.2f} s · PCA {stats['pca_fit_seconds']:.3f} s. "
        "Cached fits reuse these original measured timings."
    )
    st.image([Image.open(io.BytesIO(blob)).convert("RGB") for blob in data], caption=[f"Normal reference {i + 1}" for i in range(len(data))], width=160)
    mode = st.radio("Test source", ["Local bottle test examples", "Upload a test image"], horizontal=True)
    if mode == "Local bottle test examples":
        if not test_paths:
            st.warning("Local test images are unavailable. Use upload or prepare the dataset.")
            return
        names = [str(p.relative_to(root)) for p in test_paths]
        selected_test = st.selectbox("Unseen test image", names, index=names.index("test/good/000.png") if "test/good/000.png" in names else 0)
        image = Image.open(root / selected_test).convert("RGB")
    else:
        upload = st.file_uploader("Test image", type=["png", "jpg", "jpeg"])
        if upload is None:
            return
        image = Image.open(io.BytesIO(upload.getvalue())).convert("RGB")
    meeting_config = ROOT / "results/experiment_config.json"
    if meeting_config.exists():
        bound = json.loads(meeting_config.read_text()).get("heatmap_display_vmax", bound)
    vmax = st.number_input("Heatmap upper bound (display only; keep fixed when comparing images)", min_value=1e-6, value=float(bound), format="%.4f")
    if st.button("Run inference", type="primary"):
        engine, lock = get_engine()
        with lock, st.spinner("Running official SubspaceAD inference…"):
            engine.params = params
            anomaly_map, score, elapsed = engine.predict(image)
        heat = mpl.colormaps["inferno"](np.clip(anomaly_map / vmax, 0, 1))[..., :3]
        resized = np.array(image.resize((336, 336), Image.Resampling.BICUBIC))
        overlay = np.clip(0.55 * resized / 255.0 + 0.45 * heat, 0, 1)
        left, middle, right = st.columns(3)
        left.image(image, caption="Unseen test image", width="stretch")
        middle.image(heat, caption=f"Raw residual heatmap · scale [0, {vmax:.3f}]", width="stretch")
        right.image(overlay, caption="Overlay", width="stretch")
        a, b = st.columns(2)
        a.metric("Raw anomaly score", f"{score:.5f}")
        b.metric("Inference time", f"{elapsed * 1000:.1f} ms")
        st.caption(
            f"Device: {engine.device}. Score is mean of the top 1% of squared reconstruction residuals. "
            "It is not a calibrated probability. No classification threshold is applied. Display clipping affects colors only."
        )
        buffer = io.BytesIO()
        np.save(buffer, anomaly_map)
        st.download_button("Download raw anomaly map (.npy)", buffer.getvalue(), "anomaly_map.npy")


if __name__ == "__main__":
    main()
