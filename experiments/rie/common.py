"""Shared setup for the sizing experiments.

Every experiment imports the *production* predictor from the drone-training
repository rather than re-implementing its formulas, so that a validation run
here validates the code that actually flies, not a paper-only copy of it.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]   # repository root
sys.path.insert(0, str(REPO / "src"))

OUT = Path(__file__).resolve().parent / "out"
FIGS = Path(__file__).resolve().parent / "figs"
OUT.mkdir(exist_ok=True)
FIGS.mkdir(exist_ok=True)


def dump(name: str, payload: dict) -> None:
    path = OUT / f"{name}.json"
    path.write_text(json.dumps(payload, indent=2, default=float), encoding="utf8")
    print(f"  -> wrote {path.relative_to(path.parent.parent)}")


def straight_track(
    *,
    closing_speed: float,
    standoff: float,
    n_fixes: int,
    interval: float,
    crossing_point: np.ndarray,
    lateral_velocity: np.ndarray | None = None,
    plane_x: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Ground-truth target states at the fix times for a straight-line approach.

    The target closes on ``plane_x`` at ``closing_speed`` along -x while also
    carrying an in-plane velocity ``lateral_velocity`` = (vy, vz), and crosses
    the plane at ``crossing_point``. The lateral component matters: it is what
    activates the ``b_k^2 * Var(t_c)`` term of the error model, which vanishes
    identically for a target flying exactly down the x axis and which §2 of the
    research notes identifies as the term that dominates at long standoff.

    Returns the fix times, the true positions at those times, and the true time
    from the last fix to the plane crossing.
    """
    if lateral_velocity is None:
        lateral_velocity = np.zeros(2)
    lateral_velocity = np.asarray(lateral_velocity, dtype=np.float64)

    t = np.arange(n_fixes, dtype=np.float64) * interval
    x0 = plane_x + standoff
    t_cross_abs = standoff / closing_speed

    # Back out the in-plane position at t = 0 from the required crossing point.
    yz0 = np.asarray(crossing_point, dtype=np.float64) - lateral_velocity * t_cross_abs

    x = x0 - closing_speed * t
    yz = yz0[None, :] + lateral_velocity[None, :] * t[:, None]
    pos = np.column_stack([x, yz])
    return t, pos, float(t_cross_abs - t[-1])
