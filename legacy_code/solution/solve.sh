#!/usr/bin/env bash
#
# solve.sh -- minimal entrypoint for the reference solution.
#
# It does nothing but invoke the reference runner solution.py, which
# materializes /app/track_beads.py and runs it on the fixed-bead data.
# No tracking logic lives here.
#
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec python3 "${HERE}/solution.py" "$@"
