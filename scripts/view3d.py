"""Deprecated: the 3D viewer is now unified inside `main.py`. Forwards straight to `main.py`."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from main import main

if __name__ == "__main__":
    print("Note: scripts/view3d.py is unified into `uv run main.py`. Launching unified cockpit...")
    main()
