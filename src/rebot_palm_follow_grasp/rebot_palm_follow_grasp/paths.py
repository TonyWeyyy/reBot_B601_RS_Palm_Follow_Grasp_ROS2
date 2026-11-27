#!/usr/bin/env python3
"""Centralized config, model, and URDF path resolution for ROS2 + standalone runs.

Zero hardcoded host paths. Search priority:
  1. Explicit argument / environment variable (`REBOT_PFG_CONFIG_DIR`)
  2. Installed ROS2 ament share directory (`get_package_share_directory(...)`)
  3. Local source tree fallback (`src/rebot_palm_follow_grasp/config`, etc.)
"""

from __future__ import annotations

import os
from typing import Optional

_MOD_DIR = os.path.dirname(os.path.abspath(__file__))


def get_package_share_or_source(pkg_name: str, fallback_rel: str = "..") -> str:
    """Resolve installed ROS2 package share directory or fallback to source dir."""
    try:
        from ament_index_python.packages import get_package_share_directory

        share = get_package_share_directory(pkg_name)
        if os.path.isdir(share):
            return os.path.abspath(share)
    except Exception:
        pass

    candidate = os.path.abspath(os.path.join(_MOD_DIR, fallback_rel))
    return candidate


def resolve_config_dir() -> str:
    """Resolve active config directory."""
    env_dir = os.environ.get("REBOT_PFG_CONFIG_DIR", "").strip()
    if env_dir and os.path.isdir(env_dir):
        return os.path.abspath(env_dir)

    share_cfg = os.path.join(
        get_package_share_or_source("rebot_palm_follow_grasp", ".."), "config"
    )
    if os.path.isdir(share_cfg):
        return os.path.abspath(share_cfg)

    local_cfg = os.path.abspath(os.path.join(_MOD_DIR, "..", "config"))
    return local_cfg


def resolve_config_file(filename: str, explicit_path: str = "") -> Optional[str]:
    """Resolve a config file by explicit path > env dir > ament share > source tree."""
    if explicit_path:
        ap = os.path.abspath(os.path.expanduser(explicit_path))
        if os.path.isfile(ap):
            return ap

    candidates = []
    env_dir = os.environ.get("REBOT_PFG_CONFIG_DIR", "").strip()
    if env_dir:
        candidates.append(os.path.join(env_dir, filename))

    share_dir = get_package_share_or_source("rebot_palm_follow_grasp", "..")
    candidates.append(os.path.join(share_dir, "config", filename))
    candidates.append(os.path.join(_MOD_DIR, "..", "config", filename))

    for path in candidates:
        if path and os.path.isfile(path):
            return os.path.abspath(path)
    return None


def resolve_urdf_file(
    gripper_type: str = "soft_gripper",
    custom_urdf: str = "",
) -> tuple[str, str]:
    """Resolve base URDF file from `rebot_description` package (no hardcoded paths)."""
    if custom_urdf:
        ap = os.path.abspath(os.path.expanduser(custom_urdf))
        if not os.path.isfile(ap):
            raise FileNotFoundError(f"Custom URDF not found: {ap}")
        return "custom", ap

    try:
        from rebot_description.urdf_builder import resolve_base_urdf_path

        return resolve_base_urdf_path(gripper_type=gripper_type, custom_urdf=custom_urdf)
    except Exception:
        pass

    # Fallback when running source tests without colcon install
    norm = str(gripper_type or "soft_gripper").strip().lower()
    if norm == "standard":
        norm = "rigid"
    fname = (
        "ReBot_Arm_RS_soft_gripper.urdf" if norm == "soft_gripper" else "ReBot_Arm_RS.urdf"
    )
    for base in (
        os.path.abspath(os.path.join(_MOD_DIR, "..", "..", "rebot_description", "urdf")),
        os.path.abspath(os.path.join(_MOD_DIR, "..", "urdf")),
    ):
        cand = os.path.join(base, fname)
        if os.path.isfile(cand):
            return norm, cand
    raise FileNotFoundError(f"Cannot locate B601-RS URDF ({fname}) in rebot_description")
