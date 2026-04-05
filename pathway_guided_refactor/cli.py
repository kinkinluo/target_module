#!/usr/bin/env python3
from __future__ import annotations

"""
Convenience wrapper so you can run:

  python pathway_guided_refactor/cli.py ...

without installing the package.
"""

import sys
from pathlib import Path

# When running via `python pathway_guided_refactor/cli.py`, Python's sys.path[0]
# is this folder, not the project root. We add both so `src` and the inner
# package are importable without installation.
project_root = Path(__file__).resolve().parents[1]
package_root = Path(__file__).resolve().parent
for path in (project_root, package_root):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from pathway_guided_refactor.cli import main


if __name__ == "__main__":
    main()
