#!/usr/bin/env python3
"""Unified camera profile registry & factory for Orbbec Gemini 305 and Gemini 2.

Switching `camera_type` between `"gemini305"` and `"gemini2"` atomically aligns:
  1. Hardware driver (`Gemini305Camera` vs `Gemini2Camera`) and optimal resolution/mode
  2. Hand-eye calibration file (`hand_eye_calibration.json` vs `hand_eye_calibration_gemini2.json`)
  3. 4-layer depth guard limits (`0.07~1.20 m` vs `0.15~1.50 m`) & default follow distance (`0.35 m` vs `0.40 m`)
  4. Wrist gravity compensation payload (`0.095 kg` vs `0.320 kg`) and CoM in `link6` frame
  5. Default URDF camera mount visual (`gemini305_v3` vs `gemini2`)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

CAMERA_TYPES = ("gemini305", "gemini2", "auto")


@dataclass(frozen=True)
class CameraProfile:
    """Hardware-calibrated camera profile for B601-RS eye-in-hand servoing."""

    name: str
    display_name: str
    width: int
    height: int
    default_fps: int
    default_distance_m: float
    depth_min_valid_m: float
    depth_max_valid_m: float
    default_camera_mount: str
    hand_eye_filename: str
    payload_mass_kg: float
    payload_com_link6_m: Tuple[float, float, float]


CAMERA_PROFILES: dict[str, CameraProfile] = {
    "gemini305": CameraProfile(
        name="gemini305",
        display_name="Orbbec Gemini 305",
        width=848,
        height=480,
        default_fps=60,
        default_distance_m=0.35,
        depth_min_valid_m=0.07,
        depth_max_valid_m=1.20,
        default_camera_mount="gemini305_v3",
        hand_eye_filename="hand_eye_calibration.json",
        payload_mass_kg=0.095,
        payload_com_link6_m=(0.063, -0.010, 0.079),
    ),
    "gemini2": CameraProfile(
        name="gemini2",
        display_name="Orbbec Gemini 2",
        width=640,
        height=480,
        default_fps=60,
        default_distance_m=0.40,
        depth_min_valid_m=0.15,
        depth_max_valid_m=1.50,
        default_camera_mount="gemini2",
        hand_eye_filename="hand_eye_calibration_gemini2.json",
        payload_mass_kg=0.320,
        payload_com_link6_m=(0.056, -0.011, 0.095),
    ),
}


def detect_connected_camera_type(default: str = "gemini305") -> str:
    """Best-effort USB probe via pyorbbecsdk Context to identify connected Gemini 305 vs Gemini 2."""
    try:
        from pyorbbecsdk import Context

        ctx = Context()
        dev_list = ctx.query_devices()
        count = dev_list.get_count() if hasattr(dev_list, "get_count") else len(dev_list)
        for i in range(count):
            dev = dev_list.get_device_by_index(i)
            info = dev.get_device_info()
            name = str(info.get_name() if hasattr(info, "get_name") else "").lower()
            if "305" in name:
                return "gemini305"
            if "gemini 2" in name or "gemini2" in name:
                return "gemini2"
    except Exception:
        pass
    return default


def normalize_camera_type(camera_type: str, *, allow_probe: bool = True) -> str:
    """Normalize aliases (`305`/`gemini305`, `2`/`gemini2`, `auto`) to canonical profile key."""
    raw = str(camera_type or "gemini305").strip().lower().replace("-", "").replace("_", "").replace(" ", "")
    if raw in ("gemini305", "305", "g305"):
        return "gemini305"
    if raw in ("gemini2", "2", "g2"):
        return "gemini2"
    if raw == "auto":
        return detect_connected_camera_type(default="gemini305") if allow_probe else "gemini305"
    raise ValueError(
        f"Unsupported camera_type={camera_type!r}; expected one of ('gemini305', 'gemini2', 'auto')"
    )


def get_camera_profile(camera_type: str = "gemini305", *, allow_probe: bool = False) -> CameraProfile:
    """Return the `CameraProfile` for the requested camera type."""
    key = normalize_camera_type(camera_type, allow_probe=allow_probe)
    return CAMERA_PROFILES[key]


def resolve_camera_mount_for_type(camera_mount: str, camera_type: str) -> str:
    """Resolve `camera_mount='auto'` to the camera's matching URDF mount; preserve explicit overrides."""
    raw = str(camera_mount or "auto").strip()
    if raw.lower() in ("", "auto"):
        return get_camera_profile(camera_type, allow_probe=False).default_camera_mount
    return raw


def create_camera(
    camera_type: str = "gemini305",
    *,
    width: int | None = None,
    height: int | None = None,
    fps: int | None = None,
    align_to_color: bool = True,
    color_exposure_ms: float = 6.0,
    force_zero_distortion: bool = True,
):
    """Instantiate and start either `Gemini305Camera` or `Gemini2Camera` with matched defaults."""
    profile = get_camera_profile(camera_type, allow_probe=True)
    eff_w = profile.width if (width is None or width <= 0) else int(width)
    eff_h = profile.height if (height is None or height <= 0) else int(height)
    eff_fps = profile.default_fps if (fps is None or fps <= 0) else int(fps)

    if profile.name == "gemini2":
        from .gemini2_camera import Gemini2Camera

        return profile, Gemini2Camera(
            width=eff_w,
            height=eff_h,
            fps=eff_fps,
            align_to_color=align_to_color,
            color_exposure_ms=color_exposure_ms,
        )

    from .gemini305_camera import Gemini305Camera

    return profile, Gemini305Camera(
        width=eff_w,
        height=eff_h,
        fps=eff_fps,
        align_to_color=align_to_color,
        color_exposure_ms=color_exposure_ms,
        force_zero_distortion=force_zero_distortion,
    )
