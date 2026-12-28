#!/bin/sh
# Run from the project root. No upstream environment is created.
set -eu
if [ ! -d vendor/SubspaceAD/.git ]; then
    git clone https://github.com/CLendering/SubspaceAD.git vendor/SubspaceAD
fi
git -C vendor/SubspaceAD checkout ef56d5c8ab2f1feb7dda1c93b25cc3f73f0960d7
# NumPy >=2.4 removed trapz. This is the only source patch.
uv run python - <<'PY'
from pathlib import Path
path = Path('vendor/SubspaceAD/main.py')
source = path.read_text()
path.write_text(source.replace('np.trapz(pros_s, fprs_s)', 'np.trapezoid(pros_s, fprs_s)'))
PY
