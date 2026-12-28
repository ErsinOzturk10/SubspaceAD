"""Download the pinned DINOv2 base weights into the project cache."""

import os
from pathlib import Path

os.environ.setdefault("HF_HOME", str(Path(__file__).resolve().parents[1] / ".cache/huggingface"))

from huggingface_hub import snapshot_download

if __name__ == "__main__":
    print(  # noqa: T201 - CLI prints the downloaded snapshot path
        snapshot_download(
            "facebook/dinov2-with-registers-base",
            revision="a1d738ccfa7ae170945f210395d99dde8adb1805",
            allow_patterns=["config.json", "preprocessor_config.json", "model.safetensors"],
        )
    )
