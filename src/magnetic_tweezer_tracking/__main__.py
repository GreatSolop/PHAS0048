"""
Entry point for `python -m magnetic_tweezer_tracking` (same as `magnetic-tweezer-track`).

New in the maintained package.
"""

import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main())
