"""The optional C++ extension (_accel.cpp), or None.

Every caller keeps its NumPy code, used when the extension isn't built (no
compiler, or an install from source on a platform it doesn't build on) and
as the reference the tests compare it with. CWSKIM_NO_ACCEL=1 turns it off.
"""
from __future__ import annotations

import os

accel = None
if os.environ.get("CWSKIM_NO_ACCEL") != "1":
    try:
        from . import _accel as accel
    except ImportError:
        accel = None
