"""Offline verification of v14 4-layer pipeline, depth chain, Option-A gripper, and v15 teleop safety."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from rebot_palm_follow_grasp.paths import resolve_config_file
from rebot_palm_follow_grasp.servo_v14.config import load_v14_config, validate_v14_config
from rebot_palm_follow_grasp.servo_v14.depth_guard import DepthProtectionChain
from rebot_palm_follow_grasp.servo_v14.gripper_mapper import PinchGripperMapper
from rebot_palm_follow_grasp.servo_v14.pipeline import ServoV14Pipeline
from rebot_palm_follow_grasp.servo_v14.robot_backend import DigitalTwinBackend
from rebot_palm_follow_grasp.servo_v14.teleop_bridge import (
    SafeTeleopConfig,
    SafeTeleopController,
    TeleopCommand,
)
from rebot_palm_follow_grasp.servo_v14.types import FSMMode, Observation


def test_v14_config_enforces_hardware_redlines():
    cfg = load_v14_config(resolve_config_file("v14.yaml"))
    assert cfg.pbvs.distance == pytest.approx(0.35)
    assert cfg.depth.min_valid_m == pytest.approx(0.07)
    assert cfg.safety.workspace_max_radius <= 0.42
    assert cfg.safety.max_vel <= 0.85

    with pytest.raises(ValueError):
        validate_v14_config(replace(cfg, safety=replace(cfg.safety, workspace_max_radius=0.50)))
    with pytest.raises(ValueError):
        validate_v14_config(replace(cfg, safety=replace(cfg.safety, max_vel=1.20)))


def test_gemini305_depth_protection_chain_near_range_and_jump_rejection():
    cfg = load_v14_config(resolve_config_file("v14.yaml"))
    chain = DepthProtectionChain(cfg.depth, target_distance_m=0.35)
    # 5 consistent near-range frames at 0.12m (Gemini 305 sweet spot)
    res = None
    for k in range(6):
        res = chain.update(0.12, 1.0 + k * 0.016)
    assert res is not None and res.valid and not res.frozen
    assert abs(res.z_m - 0.12) < 0.02

    # Sudden jump to 0.90m must be rejected/frozen (not passed straight through as 0.90m)
    jump = chain.update(0.90, 1.15)
    assert (not jump.valid) or jump.frozen or (jump.z_m < 0.40)


def test_option_a_pinch_gripper_mapper_motion_freeze_and_seed():
    mapper = PinchGripperMapper(
        {
            "pinch": {"closed_px": 20.0, "open_px": 200.0, "deadband_deg": 2.0},
            "gripper": {
                "enabled": True,
                "hold_while_moving": True,
                "move_speed_threshold": 0.05,
                "closed_deg": 5.2,
                "open_deg": 285.2,
            },
        }
    )
    mapper.seed(285.2)
    # Arm moving fast -> MUST freeze gripper
    assert mapper.update(30.0, 1.0, arm_joint_speed=0.25) is None
    assert mapper.frozen_by_motion
    # Arm stationary -> releases freeze and commands pinch close
    cmd = mapper.update(20.0, 1.05, arm_joint_speed=0.01)
    assert cmd is not None and not mapper.frozen_by_motion
    assert cmd < 280.0


def test_v14_pipeline_closed_loop_tracking_and_safety_shield():
    cfg = load_v14_config(resolve_config_file("v14.yaml"))
    q_home = np.array([-0.4313, 0.3445, 0.3691, 0.0938, 0.0018, -0.0015], dtype=np.float64)
    backend = DigitalTwinBackend(
        sim_cfg=cfg.sim,
        q_init=q_home,
        gripper_type="soft_gripper",
        camera_mount="gemini305_v3",
        rng_seed=0,
    )
    T_tcp_cam = np.array(
        [[0, -1, 0, 0.06], [1, 0, 0, 0.0], [0, 0, 1, 0.08], [0, 0, 0, 1]], dtype=np.float64
    )
    pipe = ServoV14Pipeline(cfg=cfg, backend=backend, T_tcp_camera=T_tcp_cam)
    pipe.lock_current_orientation()

    # Move palm smoothly by +12cm along +Y/+Z over 0.8s, then hold still -> verify tracking + docking convergence
    tcp0, R0 = backend.fk_only(q_home)
    p_cam0 = tcp0 + R0 @ T_tcp_cam[:3, 3]
    R_cam0 = R0 @ T_tcp_cam[:3, :3]
    p_world_start = p_cam0 + R_cam0 @ np.array([0.0, 0.0, 0.35], dtype=np.float64)
    displacement = np.array([0.0, 0.10, 0.06], dtype=np.float64)

    tcp_start = tcp0.copy()
    err_end = None
    for step_idx in range(220):
        t = 10.0 + step_idx * 0.01
        alpha = min(1.0, step_idx / 80.0)
        p_world_target = p_world_start + alpha * displacement
        st = backend.get_state(t)
        tcp_a, R_a = backend.fk_only(st.q_act)
        cam_p = tcp_a + R_a @ T_tcp_cam[:3, 3]
        cam_R = R_a @ T_tcp_cam[:3, :3]
        p_in_cam = cam_R.T @ (p_world_target - cam_p)
        obs = Observation(
            seq=step_idx + 1,
            meas_time_s=t,
            host_time_s=t,
            visible=True,
            frozen=False,
            p_cam=p_in_cam,
        )
        sh, telem = pipe.step(obs, st, 0.01, following_enabled=True, apply_to_backend=True)
        # Hard safety checks every single tick
        assert np.all(np.abs(sh.dq_cmd_safe) <= np.array(cfg.safety.max_vel_joints) + 1e-6)
        assert not sh.trigger_return_home
        err_end = telem.error_norm_m

    tcp_end, _ = backend.fk_only(backend.q_act)
    moved_m = float(np.linalg.norm(tcp_end - tcp_start))
    assert moved_m > 0.07, f"Expected arm to follow palm >7cm, moved {moved_m:.3f}m"
    assert err_end is not None and err_end < 0.045
    assert telem.mode in (FSMMode.TRACKING, FSMMode.DOCKING, FSMMode.HOLDING)


def test_v15_teleop_five_safety_barriers():
    cfg = load_v14_config(resolve_config_file("v14.yaml"))
    q_home = np.array([-0.4313, 0.3445, 0.3691, 0.0938, 0.0018, -0.0015], dtype=np.float64)
    backend = DigitalTwinBackend(sim_cfg=cfg.sim, q_init=q_home, rng_seed=0)
    teleop = SafeTeleopController(SafeTeleopConfig().validate(), backend)

    st = backend.get_state(1.0)
    # Barrier 1: Large jump (>8 deg) MUST be rejected with ALIGN_REQUIRED
    bad_cmd = TeleopCommand(
        seq=1,
        armed=True,
        mode="JOINT",
        q_des=q_home + np.deg2rad([25.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
    )
    r_bad = teleop.step(bad_cmd, st, dt_s=0.01, apply_to_backend=False)
    assert not r_bad.armed
    assert r_bad.reason.startswith("ALIGN_REQUIRED")

    # Within 8 deg -> arms cleanly
    ok_cmd = TeleopCommand(
        seq=2,
        armed=True,
        mode="JOINT",
        q_des=q_home + np.deg2rad([3.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        max_speed_deg_s=20.0,
    )
    r_ok = teleop.step(ok_cmd, st, dt_s=0.01, apply_to_backend=False)
    assert r_ok.armed

    # Barrier 4: Watchdog timeout (cmd=None) -> immediately disarms & holds
    r_wd = teleop.step(None, st, dt_s=0.01, apply_to_backend=False)
    assert not r_wd.armed
    assert r_wd.reason == "WATCHDOG_TIMEOUT"
