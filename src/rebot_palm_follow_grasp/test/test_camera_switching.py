"""Tests for unified Orbbec Gemini 305 <-> Gemini 2 camera switching across configs, URDF, and gravity."""

from __future__ import annotations

import numpy as np
import pytest

from rebot_description import compose_robot_urdf
from rebot_palm_follow_grasp.camera_factory import (
    get_camera_profile,
    normalize_camera_type,
    resolve_camera_mount_for_type,
)
from rebot_palm_follow_grasp.paths import resolve_config_file
from rebot_palm_follow_grasp.servo_v14.config import load_v14_config
from rebot_palm_follow_grasp.servo_v14.robot_backend import DigitalTwinBackend


def test_camera_type_normalization_and_profiles():
    assert normalize_camera_type("gemini305", allow_probe=False) == "gemini305"
    assert normalize_camera_type("305", allow_probe=False) == "gemini305"
    assert normalize_camera_type("Gemini-2", allow_probe=False) == "gemini2"
    assert normalize_camera_type("2", allow_probe=False) == "gemini2"
    assert normalize_camera_type("auto", allow_probe=False) == "gemini305"
    with pytest.raises(ValueError):
        normalize_camera_type("unknown_cam", allow_probe=False)

    p305 = get_camera_profile("gemini305")
    p2 = get_camera_profile("gemini2")
    assert p305.default_distance_m == pytest.approx(0.35)
    assert p305.depth_min_valid_m == pytest.approx(0.07)
    assert p305.payload_mass_kg == pytest.approx(0.095)
    assert p305.default_camera_mount == "gemini305_v3"
    assert resolve_config_file(p305.hand_eye_filename) is not None

    assert p2.default_distance_m == pytest.approx(0.40)
    assert p2.depth_min_valid_m == pytest.approx(0.15)
    assert p2.depth_max_valid_m == pytest.approx(1.50)
    assert p2.payload_mass_kg == pytest.approx(0.320)
    assert p2.default_camera_mount == "gemini2"
    assert resolve_config_file(p2.hand_eye_filename) is not None

    assert resolve_camera_mount_for_type("auto", "gemini305") == "gemini305_v3"
    assert resolve_camera_mount_for_type("auto", "gemini2") == "gemini2"
    assert resolve_camera_mount_for_type("none", "gemini2") == "none"


def test_gemini2_and_gemini305_urdf_mounts_and_gravity_payload_differ():
    xml_305 = compose_robot_urdf(gripper_type="soft_gripper", camera_mount="gemini305_v3")
    xml_g2 = compose_robot_urdf(gripper_type="soft_gripper", camera_mount="gemini2")
    assert "gemini305_mount_v3.stl" in xml_305
    assert "gemini2_housing" in xml_g2 and "gemini2_visor" in xml_g2

    cfg = load_v14_config(resolve_config_file("v14.yaml"))
    q_test = np.array([0.0, 0.8, 0.8, 0.2, 0.0, 0.0], dtype=np.float64)
    bk_none = DigitalTwinBackend(sim_cfg=cfg.sim, camera_type="gemini305", camera_mount="none")
    bk_305 = DigitalTwinBackend(sim_cfg=cfg.sim, camera_type="gemini305", camera_mount="auto")
    bk_g2 = DigitalTwinBackend(sim_cfg=cfg.sim, camera_type="gemini2", camera_mount="auto")

    g_none = bk_none.kin.gravity_torque(q_test)
    g_305 = bk_305.kin.gravity_torque(q_test)
    g_g2 = bk_g2.kin.gravity_torque(q_test)

    # Heavier Gemini 2 (0.320 kg) must produce noticeably larger J3/J4 gravity torque than Gemini 305 (0.095 kg)
    assert abs(g_g2[2]) > abs(g_305[2]) > abs(g_none[2])
    assert abs(g_g2[3]) > abs(g_305[3]) > abs(g_none[3])
