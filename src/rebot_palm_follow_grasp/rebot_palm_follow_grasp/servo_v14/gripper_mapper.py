#!/usr/bin/env python3
"""2D thumb-index pinch pixel distance -> J7 gripper angle (deg) mapper with motion freeze.

Option A architecture: runs inside `servo_node` (which owns the arm and knows real-time
joint speed + initial gripper angle `seed()`), eliminating cross-node filter state drift.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from ..palm_detection import OneEuroFilter


class PinchGripperMapper:
    """Maps raw 2D pinch pixel distance to smoothed J7 gripper angle (deg)."""

    def __init__(self, grasp_cfg: dict) -> None:
        pinch = grasp_cfg.get("pinch") or {}
        grip = grasp_cfg.get("gripper") or {}
        self.enabled: bool = bool(grip.get("enabled", True))
        self.hold_while_moving: bool = bool(grip.get("hold_while_moving", True))
        self.move_speed_threshold: float = float(grip.get("move_speed_threshold", 0.05))
        self.closed_px: float = float(pinch.get("closed_px", 20.0))
        self.open_px: float = float(pinch.get("open_px", 200.0))
        self.closed_deg: float = float(grip.get("closed_deg", 5.2))
        self.open_deg: float = float(grip.get("open_deg", 285.2))
        self.deadband_deg: float = float(pinch.get("deadband_deg", 2.0))
        self.filter_type: str = str(pinch.get("filter_type", "one_euro")).lower()
        self.smoothing: float = float(pinch.get("smoothing", 0.35))
        if self.open_px <= self.closed_px:
            raise ValueError("grasp.yaml: pinch.open_px must be > pinch.closed_px")
        self._oe = OneEuroFilter(
            min_cutoff=float(pinch.get("min_cutoff_hz", 2.0)),
            beta=float(pinch.get("beta", 0.01)),
            d_cutoff=float(pinch.get("dcutoff_hz", 1.0)),
        )
        self._last_deg: Optional[float] = None
        self.frozen_by_motion: bool = False

    def seed(self, current_deg: float) -> None:
        """Seed smoother with actual initial J7 angle to prevent startup jump."""
        self._last_deg = float(current_deg)
        self._oe.reset()

    def update(
        self,
        pinch_px: Optional[float],
        timestamp_s: float,
        arm_joint_speed: float,
    ) -> Optional[float]:
        """Compute updated J7 target angle (deg); returns None if disabled/frozen/within deadband."""
        if not self.enabled or pinch_px is None or not np.isfinite(pinch_px):
            return None
        if self.hold_while_moving and arm_joint_speed > self.move_speed_threshold:
            self.frozen_by_motion = True
            return None
        self.frozen_by_motion = False

        span_px = max(1.0, self.open_px - self.closed_px)
        ratio = float(np.clip((float(pinch_px) - self.closed_px) / span_px, 0.0, 1.0))
        raw_deg = self.closed_deg + ratio * (self.open_deg - self.closed_deg)

        if self.filter_type == "one_euro":
            filt_deg = float(self._oe(raw_deg, float(timestamp_s)))
        else:
            prev = raw_deg if self._last_deg is None else self._last_deg
            filt_deg = prev + self.smoothing * (raw_deg - prev)

        if self._last_deg is not None and abs(filt_deg - self._last_deg) < self.deadband_deg:
            return None
        self._last_deg = filt_deg
        return filt_deg
