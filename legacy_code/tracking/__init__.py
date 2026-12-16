"""Import alias for the archived first-generation package (``legacy_code/tracking_1``).

The early notebooks (``legacy_code/Z_tests`` 1-7) run ``sys.path.append("..")``
and then ``from tracking import ...``. Their modules
lived in a folder called ``tracking``, later renamed ``zzz_old_stuff/tracking_old``
and archived unchanged as ``legacy_code/tracking_1``. This file only points the
package search path at that folder so that the notebooks' imports resolve; it
contains no tracking code. Added during the 2026 repository clean-up.
"""

from pathlib import Path as _Path

__path__ = [str(_Path(__file__).resolve().parent.parent / "tracking_1")]
