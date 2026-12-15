"""Standalone replay entrypoint.

Run from a copied package with PRIV12_WORKSPACE pointing at the research workspace.
The diagnostic code is imported from this package, not from the workspace copy.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path


def main() -> None:
    package = Path(__file__).resolve().parents[1]
    workspace_guess = Path(__file__).resolve().parents[3]
    if not (workspace_guess / "research").exists():
        workspace_guess = Path.cwd()
    os.environ.setdefault("PRIV12_WORKSPACE", str(workspace_guess))
    sys.path.insert(0, str(package / "src"))
    from r8a.run import main as run_main

    run_main()


if __name__ == "__main__":
    main()
