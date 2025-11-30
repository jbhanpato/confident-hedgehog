from __future__ import annotations

import math
from typing import Dict

from helpers_numeric import to_float as _to_float


def classify_phase(feat: Dict[str, float]) -> str:
    """Return CLIMB/DESCENT/LEVEL based on kinematics and energy."""
    vr = _to_float(feat.get("mid_vertical_rate", feat.get("start_vertical_rate", float("nan"))))
    delta_alt = _to_float(feat.get("delta_alt_ft"))
    tas = _to_float(feat.get("mid_TAS"))
    if math.isfinite(vr):
        if vr > 400:
            return "CLIMB"
        if vr < -400:
            return "DESCENT"
    if math.isfinite(delta_alt):
        if delta_alt > 800:
            return "CLIMB"
        if delta_alt < -800:
            return "DESCENT"
    if math.isfinite(vr) and math.isfinite(tas):
        if vr > 250 and tas > 120:
            return "CLIMB"
        if vr < -250 and tas > 120:
            return "DESCENT"
    return "LEVEL"
