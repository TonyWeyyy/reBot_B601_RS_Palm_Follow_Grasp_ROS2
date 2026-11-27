"""Live ROS2 Humble end-to-end integration test (sim:=true, zero hardware needed)."""

from __future__ import annotations

import time

import numpy as np
import pytest
import rclpy
from rcl_interfaces.msg import Parameter as ParamMsg
from rcl_interfaces.msg import ParameterType, ParameterValue
from rcl_interfaces.srv import SetParameters
from rclpy.executors import SingleThreadedExecutor
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool
from std_srvs.srv import Trigger

from rebot_interfaces.msg import PalmTarget, ServoTelemetry
from rebot_interfaces.srv import SetControlMode
from rebot_palm_follow_grasp.mujoco_bridge_node import MuJoCoBridgeNode
from rebot_palm_follow_grasp.servo_node import ServoNode
from rebot_palm_follow_grasp.servo_v14.mujoco_bridge import (
    MuJoCoTeleopCmdPublisher,
    MuJoCoTwinReceiver,
)


def test_ros2_servo_and_mujoco_bridge_end_to_end():
    rclpy.init()
    servo_node = None
    bridge_node = None
    tester = None
    mj_rx = None
    mj_tx = None
    try:
        # Use non-default UDP ports so tests never collide with a running Studio instance
        state_port = 29870
        cmd_port = 29871

        servo_node = ServoNode.__new__(ServoNode)
        # Initialize with parameter overrides cleanly via CLI args
        rclpy.shutdown()
        rclpy.init(
            args=[
                "--ros-args",
                "-p", "sim:=true",
                "-p", "diag_enable:=false",
                "-p", "gripper_type:=soft_gripper",
                "-p", "camera_mount:=gemini305_v3",
                "-p", f"state_port:={state_port}",
                "-p", f"cmd_port:={cmd_port}",
            ]
        )
        servo_node = ServoNode()
        bridge_node = MuJoCoBridgeNode()
        tester = rclpy.create_node("integration_tester")

        mj_rx = MuJoCoTwinReceiver(port=state_port, stale_timeout_s=1.0)
        mj_tx = MuJoCoTeleopCmdPublisher(port=cmd_port, max_hz=100.0)

        sensor_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )
        reliable_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )

        telem_list: list[ServoTelemetry] = []
        js_list: list[JointState] = []
        tester.create_subscription(ServoTelemetry, "/servo_telemetry", telem_list.append, sensor_qos)
        tester.create_subscription(JointState, "/joint_states", js_list.append, reliable_qos)
        pub_palm = tester.create_publisher(PalmTarget, "/palm_target", sensor_qos)
        pub_enable = tester.create_publisher(Bool, "/follow_enable", reliable_qos)

        cli_mode = tester.create_client(SetControlMode, "/servo/set_mode")
        cli_hold = tester.create_client(Trigger, "/servo/hold")
        cli_params = tester.create_client(SetParameters, "/servo_node/set_parameters")

        exec_ = SingleThreadedExecutor()
        exec_.add_node(servo_node)
        exec_.add_node(bridge_node)
        exec_.add_node(tester)

        def spin_for(sec: float) -> None:
            t_end = time.monotonic() + sec
            while time.monotonic() < t_end:
                exec_.spin_once(timeout_sec=0.01)

        # 1. Enable visual servoing & stream synthetic palm observations + raw pinch_px (Option A)
        pub_enable.publish(Bool(data=True))
        for k in range(1, 25):
            pt = PalmTarget()
            pt.header.stamp = tester.get_clock().now().to_msg()
            pt.header.frame_id = "camera_color_optical_frame"
            pt.seq = k
            pt.meas_time_monotonic_s = time.monotonic()
            pt.position = [0.05, 0.0, 0.35]
            pt.visible = True
            pt.frozen = False
            pt.pinch_px = 40.0
            pt.pinch_px_valid = True
            pub_palm.publish(pt)
            spin_for(0.015)

        assert len(telem_list) >= 5, "Did not receive /servo_telemetry"
        assert len(js_list) >= 3, "Did not receive /joint_states"
        assert len(js_list[-1].name) == 8  # 6 arm + 2 prismatic gripper joints
        assert telem_list[-1].following is True
        assert telem_list[-1].is_sim is True

        # Verify UDP channel A bridged to MuJoCo receiver
        pkt = mj_rx.poll_latest()
        assert pkt is not None and len(pkt["q_act"]) == 6

        # 2. Online parameter red-line enforcement: max_vel=2.0 MUST be rejected!
        assert cli_params.wait_for_service(timeout_sec=2.0)
        req_bad = SetParameters.Request()
        req_bad.parameters = [
            ParamMsg(
                name="max_vel",
                value=ParameterValue(type=ParameterType.PARAMETER_DOUBLE, double_value=2.0),
            )
        ]
        fut = cli_params.call_async(req_bad)
        spin_for(0.2)
        assert fut.done() and not fut.result().results[0].successful

        # Valid parameter change max_vel=0.25 MUST succeed
        req_ok = SetParameters.Request()
        req_ok.parameters = [
            ParamMsg(
                name="max_vel",
                value=ParameterValue(type=ParameterType.PARAMETER_DOUBLE, double_value=0.25),
            )
        ]
        fut = cli_params.call_async(req_ok)
        spin_for(0.2)
        assert fut.done() and fut.result().results[0].successful

        # 3. Switch mode to MUJOCO_TELEOP and verify UDP channel B -> /teleop_target -> servo_node
        assert cli_mode.wait_for_service(timeout_sec=2.0)
        fut_m = cli_mode.call_async(SetControlMode.Request(mode="MUJOCO_TELEOP"))
        spin_for(0.2)
        assert fut_m.done() and fut_m.result().success and fut_m.result().active_mode == "MUJOCO_TELEOP"

        q_cur = list(servo_node.backend.get_state(time.monotonic()).q_act)
        q_target = list(q_cur)
        q_target[0] += float(np.deg2rad(2.0))
        for _ in range(12):
            mj_tx.publish(armed=True, mode="JOINT", q_des=q_target, max_speed_deg_s=20.0, force=True)
            spin_for(0.02)
        assert telem_list[-1].control_mode == "MUJOCO_TELEOP"
        assert telem_list[-1].teleop_armed is True

        # 4. Call /servo/hold service -> disarms cleanly
        fut_h = cli_hold.call_async(Trigger.Request())
        spin_for(0.15)
        assert fut_h.done() and fut_h.result().success

        # 5. Drop-proof shutdown returns SIM arm to zero/lower-safe-limit park pose
        servo_node.safe_shutdown()
        assert servo_node.backend.stopped is True
        expected_zero = np.clip(np.zeros(6), servo_node.backend.q_min, servo_node.backend.q_max)
        assert np.max(np.abs(servo_node.backend.q_cmd - expected_zero)) < 1e-6
    finally:
        if mj_rx is not None:
            mj_rx.close()
        if mj_tx is not None:
            mj_tx.close()
        if servo_node is not None:
            servo_node.safe_shutdown()
            servo_node.destroy_node()
        if bridge_node is not None:
            bridge_node.close()
            bridge_node.destroy_node()
        if tester is not None:
            tester.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
