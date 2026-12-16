"""Pytest configuration.

Adds the `code/` directory to sys.path so tests can import the trial runner
and the scorer by their unqualified module names.
"""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
CODE_DIR = REPO_ROOT / "code"
CODE_DIR_STR = str(CODE_DIR)
if CODE_DIR_STR not in sys.path:
    sys.path.insert(0, CODE_DIR_STR)
