"""Exercise the local Streamlit app with real reference fitting and inference."""

import json
from pathlib import Path

from streamlit.testing.v1 import AppTest


def main() -> None:
    """Check normal/anomalous examples and invalidate a changed PCA setting."""
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=120)
    app.run()
    assert not app.exception
    app.sidebar.button[0].click().run()
    assert not app.exception
    next(button for button in app.button if button.label == "Run inference").click().run()
    assert not app.exception
    normal_score = float(app.metric[0].value)
    normal_time = app.metric[1].value
    app.selectbox[0].select("test/broken_large/000.png").run()
    next(button for button in app.button if button.label == "Run inference").click().run()
    assert not app.exception
    anomaly_score = float(app.metric[0].value)
    anomaly_time = app.metric[1].value
    assert anomaly_score > normal_score > 0
    app.sidebar.slider[0].set_value(0.98).run()
    assert not app.exception
    assert any("fit the PCA subspace" in item.value for item in app.info)
    result = {
        "status": "passed",
        "normal_raw_score": normal_score,
        "anomalous_raw_score": anomaly_score,
        "normal_inference_display": normal_time,
        "anomalous_inference_display": anomaly_time,
        "checked": ["real normal-reference fit", "normal inference", "anomalous inference", "PCA change invalidates fit"],
    }
    Path("logs/app-validation.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
