#!/usr/bin/env python3
"""Lightweight built-in JointState publisher for standalone `rebot_description display.launch.py`.

Avoids requiring external apt `joint_state_publisher` just to preview URDF variants in RViz2.
"""

from __future__ import annotations

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import JointState


class DefaultJointStatePublisher(Node):
    def __init__(self) -> None:
        super().__init__("default_joint_state_publisher")
        self.declare_parameter("gripper_type", "soft_gripper")
        self.declare_parameter("rate_hz", 20.0)
        self.declare_parameter("home_joints", [-0.4313, 0.3445, 0.3691, 0.0938, 0.0018, -0.0015])
        self.declare_parameter("gripper_stroke_m", 0.04)

        self.gripper_type = str(self.get_parameter("gripper_type").value).strip().lower()
        self.home_joints = [float(x) for x in self.get_parameter("home_joints").value]
        self.stroke = float(self.get_parameter("gripper_stroke_m").value)
        rate = max(1.0, float(self.get_parameter("rate_hz").value))

        self.pub = self.create_publisher(JointState, "/joint_states", 10)
        self.timer = self.create_timer(1.0 / rate, self._tick)

    def _tick(self) -> None:
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        names = ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"]
        positions = list(self.home_joints[:6])
        if self.gripper_type != "none":
            names.extend(["gripper_joint1", "gripper_joint2"])
            positions.extend([self.stroke, self.stroke])
        msg.name = names
        msg.position = positions
        self.pub.publish(msg)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = DefaultJointStatePublisher()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
