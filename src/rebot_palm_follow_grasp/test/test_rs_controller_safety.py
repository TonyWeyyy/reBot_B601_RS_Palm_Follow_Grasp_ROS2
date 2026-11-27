"""Unit tests for B601-RS 200Hz MIT controller P0~P4 safety and OS CAN lock."""

from __future__ import annotations

import math

import pytest

from rebot_palm_follow_grasp.rs_controller import (
    CanFaultMonitor,
    DEFAULT_RS_MIT_CONFIG_PATH,
    ReBotRSMITController,
    SafetySupervisor,
    compute_p1_mit_step,
    compute_p3_gains,
    compute_p3_gravity_tau,
    load_rs_mit_config,
)


def test_rs_mit_config_loads_and_validates_payload():
    hw_cfg, ext_cfg = load_rs_mit_config(DEFAULT_RS_MIT_CONFIG_PATH)
    assert len(hw_cfg.motors) == 7
    assert hw_cfg.temperatures.alarm_c < hw_cfg.temperatures.return_zero_c < hw_cfg.temperatures.disconnect_c
    assert abs(float(ext_cfg["gravity_payload_mass_kg"]) - 0.095) < 1e-6


def test_p0_can_fault_monitor_ignores_transient_and_trips_after_window():
    # 30ms @ 200Hz => 6 consecutive ticks required to trip
    mon = CanFaultMonitor(window_s=0.03, control_hz=200.0)
    for _ in range(3):
        assert not mon.record_failure()
    mon.record_success()
    tripped = False
    for k in range(6):
        tripped = mon.record_failure()
        if k < 5:
            assert not tripped
    assert tripped


def test_p1_velocity_ff_watchdog_and_gripper_isolation():
    # Non-MIT-vel mode (e.g. J7 gripper or hold) MUST force dq_send = 0
    _, dq_g, _ = compute_p1_mit_step(
        target=0.5,
        command=0.45,
        dq_target=1.5,
        dq_prev_send=0.0,
        max_speed=2.0,
        period=0.005,
        elapsed=0.002,
        vel_ff_enable=True,
        vel_ff_scale=0.9,
        foh_enable=True,
        foh_upper_dt_s=0.01,
        watchdog_s=0.04,
        watchdog_tau_s=0.03,
        lpf_tau_s=0.008,
        mit_vel_mode=False,
    )
    assert dq_g == 0.0

    # Fresh vs expired MIT velocity FF (40ms watchdog decay)
    _, dq_fresh, _ = compute_p1_mit_step(
        target=0.5,
        command=0.49,
        dq_target=1.0,
        dq_prev_send=0.85,
        max_speed=2.0,
        period=0.005,
        elapsed=0.005,
        vel_ff_enable=True,
        vel_ff_scale=0.85,
        foh_enable=True,
        foh_upper_dt_s=0.01,
        watchdog_s=0.04,
        watchdog_tau_s=0.03,
        lpf_tau_s=0.008,
        mit_vel_mode=True,
    )
    _, dq_stale, decayed = compute_p1_mit_step(
        target=0.5,
        command=0.50,
        dq_target=1.0,
        dq_prev_send=0.85,
        max_speed=2.0,
        period=0.005,
        elapsed=0.250,
        vel_ff_enable=True,
        vel_ff_scale=0.85,
        foh_enable=True,
        foh_upper_dt_s=0.01,
        watchdog_s=0.04,
        watchdog_tau_s=0.03,
        lpf_tau_s=0.008,
        mit_vel_mode=True,
    )
    assert dq_fresh > 0.7
    assert decayed and dq_stale < dq_fresh


def test_p3_gravity_tau_respects_hard_caps_and_cradle_fade():
    raw_g = [5.0, 20.0, 20.0, 8.0, 5.0, 3.0]
    # Elevated pose -> cradle_zero_fade = 1.0, hard caps enforced
    tau, err_flag = compute_p3_gravity_tau(
        q_eval_6=[0.0, 0.8, 0.8, 0.0, 0.0, 0.0],
        prev_tau_6=[0.0] * 6,
        gravity_fn=lambda _q: raw_g,
        period=1.0,
        enabled=True,
        scales=[0.0, 0.65, 0.80, 0.80, 0.0, 0.0],
        max_nm=[0.0, 12.0, 12.0, 2.5, 2.0, 1.0],
        ramp_factor=1.0,
        slew_nm_s=100.0,
    )
    assert not err_flag
    assert tau[0] == 0.0
    assert 0.0 < tau[1] <= 12.0
    assert 0.0 < tau[2] <= 12.0
    assert 0.0 < tau[3] <= 2.5

    # Zero cradle pose -> cradle_zero_fade automatically fades gravity FF to 0
    tau_zero, err_zero = compute_p3_gravity_tau(
        q_eval_6=[0.0] * 6,
        prev_tau_6=[0.0] * 6,
        gravity_fn=lambda _q: raw_g,
        period=1.0,
        enabled=True,
        scales=[0.0, 0.65, 0.80, 0.80, 0.0, 0.0],
        max_nm=[0.0, 12.0, 12.0, 2.5, 2.0, 1.0],
        ramp_factor=1.0,
        slew_nm_s=100.0,
    )
    assert not err_zero
    assert all(abs(x) < 1e-9 for x in tau_zero)


def test_p3_reach_adaptive_gains():
    base_kp = [72.0, 216.0, 216.0, 50.0, 50.0, 50.0]
    base_kd = [3.6, 12.0, 12.0, 5.0, 4.0, 4.0]
    kd_near_cfg = [4.6, 13.5, 14.0, 5.0, 4.0, 4.0]
    kd_far_cfg = [6.4, 14.5, 15.0, 5.0, 4.0, 4.0]
    kp, kd_near = compute_p3_gains(
        base_kp_6=base_kp,
        base_kd_6=base_kd,
        prev_kp_6=base_kp,
        prev_kd_6=kd_near_cfg,
        reach_r=0.15,
        period=1.0,
        enabled=True,
        r_min=0.18,
        r_max=0.36,
        kd_near=kd_near_cfg,
        kd_far=kd_far_cfg,
        kp_scale=[1.0] * 6,
        slew_per_s=100.0,
    )
    _, kd_far = compute_p3_gains(
        base_kp_6=base_kp,
        base_kd_6=base_kd,
        prev_kp_6=base_kp,
        prev_kd_6=kd_near_cfg,
        reach_r=0.40,
        period=1.0,
        enabled=True,
        r_min=0.18,
        r_max=0.36,
        kd_near=kd_near_cfg,
        kd_far=kd_far_cfg,
        kp_scale=[1.0] * 6,
        slew_per_s=100.0,
    )
    assert kd_near[0] == pytest.approx(4.6)
    assert kd_far[0] == pytest.approx(6.4)
    assert kp[1] == pytest.approx(216.0)


def test_p4_safety_supervisor_latches_on_overtorque_and_derates_thermal():
    _, ext_cfg = load_rs_mit_config(DEFAULT_RS_MIT_CONFIG_PATH)
    sup = SafetySupervisor(ext_cfg, control_hz=200.0)
    # 100C -> midpoint thermal derating between 90C (1.0) and 110C (0.40) => 0.70
    sup.update(
        q_cmd_6=[0.0] * 6,
        q_act_6=[0.0] * 6,
        tau_act_6=[0.0] * 6,
        t_mos_all=[100.0] * 7,
        valid_6=[True] * 6,
    )
    assert not sup.status()["fault"]
    assert sup.status()["thermal_scale"] == pytest.approx(0.70, abs=0.02)

    # Sustained tracking error > 12 deg for >= 80ms (20 ticks @ 200Hz) -> latch
    for _ in range(20):
        sup.update(
            q_cmd_6=[math.radians(20.0)] + [0.0] * 5,
            q_act_6=[0.0] * 6,
            tau_act_6=[0.0] * 6,
            t_mos_all=[40.0] * 7,
            valid_6=[True] * 6,
        )
    assert sup.status()["fault"]

    # Verify HardwareRobotBackend.get_state() propagates M6 fault & thermal_scale accurately
    from unittest.mock import MagicMock
    import numpy as np
    from rebot_palm_follow_grasp.servo_v14.robot_backend import HardwareRobotBackend

    mock_adapter = MagicMock()
    mock_adapter._q_target = np.zeros(6)
    mock_adapter.get_feedback_state.return_value = None
    mock_adapter.get_safety_status.return_value = sup.status()
    mock_adapter.get_mit_loop_stats.return_value = {}
    hw_bk = HardwareRobotBackend(adapter=mock_adapter)
    st = hw_bk.get_state(1.0)
    assert st.supervisor_latched is True

    sup.clear_fault()
    assert not sup.status()["fault"]


def test_os_level_can_exclusive_lock_blocks_second_master():
    c1 = ReBotRSMITController(config_path=DEFAULT_RS_MIT_CONFIG_PATH)
    c2 = ReBotRSMITController(config_path=DEFAULT_RS_MIT_CONFIG_PATH)
    c1.channel = "can_unit_test_lock"
    c2.channel = "can_unit_test_lock"
    try:
        c1._acquire_can_exclusive_lock()
        with pytest.raises(RuntimeError, match="已被另一个控制进程占用"):
            c2._acquire_can_exclusive_lock()
    finally:
        c1._release_can_exclusive_lock()
    c2._acquire_can_exclusive_lock()
    c2._release_can_exclusive_lock()


def test_gripper_set_deg_immediately_dispatches_channel_7():
    from types import SimpleNamespace
    from unittest.mock import MagicMock
    from rebot_palm_follow_grasp.rebot_adapter import RebotAdapter

    adapter = RebotAdapter.__new__(RebotAdapter)
    arm_mock = MagicMock()
    adapter.io = SimpleNamespace(arm=arm_mock, gripper_deg=0.0)

    adapter.set_gripper_deg(180.0)
    assert adapter.get_gripper_deg() == pytest.approx(180.0)
    arm_mock.set_joint_angle.assert_called_once_with(7, pytest.approx(180.0))

    # Clamps to soft limits (-100, 400)
    arm_mock.reset_mock()
    adapter.set_gripper_deg(999.0)
    assert adapter.get_gripper_deg() == pytest.approx(400.0)
    arm_mock.set_joint_angle.assert_called_once_with(7, pytest.approx(400.0))
