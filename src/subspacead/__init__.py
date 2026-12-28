"""Local experiment utilities plus the pinned official SubspaceAD modules."""

import os
from pathlib import Path

# Set before any module imports torch. Keep downloads inside the workspace.
_ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("HF_HOME", str(_ROOT / ".cache/huggingface"))
os.environ.setdefault("MPLCONFIGDIR", str(_ROOT / ".cache/matplotlib"))
_UPSTREAM = _ROOT / "vendor/SubspaceAD/src/subspacead"
if _UPSTREAM.is_dir():
    __path__.append(str(_UPSTREAM))
