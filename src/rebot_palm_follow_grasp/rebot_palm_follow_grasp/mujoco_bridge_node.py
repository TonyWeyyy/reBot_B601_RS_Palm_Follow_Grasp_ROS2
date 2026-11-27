#!/usr/bin/env python3
"""mujoco_bridge_node —— ROS2 Humble (Python 3.10) <-> MuJoCo Studio 4.0+ (Python 3.12) UDP 双向桥接

职责：
  - 通道 A（订阅 `/servo_telemetry` -> UDP 127.0.0.1:19870，100Hz）：
      实时转发真机或 SIM 关节角/指令角/速度/力矩/J7 夹爪/3D 手掌/MOS 温度/M6 状态/遥操作回执给 MuJoCo Studio。
  - 通道 B（监听 UDP 127.0.0.1:19871 -> 发布 `/teleop_target`，100Hz）：
      接收 MuJoCo Studio 关节滑块或 3D 目标球 IK 指令，经 NaN/Inf 与 250ms 看门狗过滤后发布给 `servo_node`。

安全与隔离：
  - 本节点不接触 SocketCAN，不导入 MuJoCo，不导入 Pinocchio；
  - 仅使用标准库 UDP 套接字，单帧发送 < 20µs，绝不阻塞控制环。
"""

from __future__ import annotations

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy

from rebot_interfaces.msg import ServoTelemetry, TeleopTarget

from .servo_v14.mujoco_bridge import (
    DEFAULT_MUJOCO_HOST,
    DEFAULT_MUJOCO_PORT,
    DEFAULT_TELEOP_CMD_PORT,
    MuJoCoTeleopCmdReceiver,
    MuJoCoTwinPublisher,
)


class MuJoCoBridgeNode(Node):
    """Pure ROS2 <-> MuJoCo Studio 4.0+ non-blocking UDP bridge."""

    def __init__(self) -> None:
        super().__init__("mujoco_bridge_node")

        P = self.declare_parameter
        P("host", DEFAULT_MUJOCO_HOST)
        P("state_port", DEFAULT_MUJOCO_PORT)
        P("cmd_port", DEFAULT_TELEOP_CMD_PORT)
        P("max_tx_hz", 100.0)
        P("rx_poll_hz", 100.0)
        P("watchdog_s", 0.25)
        P("enable_teleop_rx", True)

        host = str(self.get_parameter("host").value)
        state_port = int(self.get_parameter("state_port").value)
        cmd_port = int(self.get_parameter("cmd_port").value)
        max_tx_hz = float(self.get_parameter("max_tx_hz").value)
        rx_poll_hz = float(self.get_parameter("rx_poll_hz").value)
        watchdog_s = float(self.get_parameter("watchdog_s").value)
        self.enable_teleop_rx = bool(self.get_parameter("enable_teleop_rx").value)

        sensor_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )

        self.udp_tx = MuJoCoTwinPublisher(host=host, port=state_port, max_hz=max_tx_hz, enabled=True)
        self.udp_rx = (
            MuJoCoTeleopCmdReceiver(host=host, port=cmd_port, watchdog_s=watchdog_s)
            if self.enable_teleop_rx
            else None
        )
        if self.udp_rx is not None and self.udp_rx.bind_error:
            self.get_logger().warning(
                f"UDP 通道 B 绑定 {host}:{cmd_port} 失败（可能已有遥操作接收端）: {self.udp_rx.bind_error}"
            )

        self.sub_telem = self.create_subscription(
            ServoTelemetry, "/servo_telemetry", self._on_telemetry, sensor_qos
        )
        self.pub_teleop = self.create_publisher(TeleopTarget, "/teleop_target", sensor_qos)

        if self.udp_rx is not None:
            self.rx_timer = self.create_timer(1.0 / max(10.0, rx_poll_hz), self._poll_teleop_udp)
        else:
            self.rx_timer = None

        self.get_logger().info(
            f"mujoco_bridge_node 就绪: 状态 -> udp://{host}:{state_port} | "
            f"指令 <- udp://{host}:{cmd_port} (rx={'ON' if self.enable_teleop_rx else 'OFF'}, "
            f"watchdog={watchdog_s * 1000:.0f}ms)"
        )

    def _on_telemetry(self, msg: ServoTelemetry) -> None:
        is_teleop = msg.control_mode == "MUJOCO_TELEOP"
        if is_teleop:
            source = "sim_teleop" if msg.is_sim else "hw_teleop"
        else:
            source = "sim" if msg.is_sim else "hw"

        p_world = list(msg.p_world_est) if (msg.visible and msg.kf_valid) else None
        self.udp_tx.publish(
            q_act=list(msg.q_act),
            q_cmd=list(msg.q_cmd),
            dq_act=list(msg.dq_act),
            tau_act=list(msg.tau_act),
            gripper_deg=float(msg.gripper_deg),
            p_world=p_world,
            p_cam=None,
            visible=bool(msg.visible),
            following=bool(msg.following),
            mode=str(msg.teleop_mode if is_teleop else msg.fsm_mode),
            err_norm_m=float(msg.error_norm_m),
            track_err_deg=float(msg.tracking_err_max_deg),
            tmos_max=float(msg.t_mos_max_c),
            m6_fault=bool(msg.supervisor_latched),
            source=source,
            teleop_armed=bool(msg.teleop_armed),
            teleop_mode=str(msg.teleop_mode or "MONITOR"),
            teleop_reason=str(msg.teleop_reason),
            cmd_seq_ack=int(msg.teleop_cmd_seq_ack),
        )

    def _poll_teleop_udp(self) -> None:
        if self.udp_rx is None:
            return
        pkt = self.udp_rx.poll_latest()
        if pkt is None:
            return
        out = TeleopTarget()
        out.header.stamp = self.get_clock().now().to_msg()
        out.header.frame_id = "base_link"
        out.seq = int(pkt.get("seq", 0))
        out.armed = bool(pkt.get("armed", False))
        out.mode = str(pkt.get("mode", "HOLD")).upper()
        out.q_des = [float(x) for x in pkt["q_des"][:6]]
        out.gripper_deg = float(pkt.get("gripper_deg", 285.2))
        out.max_speed_deg_s = float(pkt.get("max_speed_deg_s", 25.0))
        out.clear_fault = bool(pkt.get("clear_fault", False))
        self.pub_teleop.publish(out)

    def close(self) -> None:
        try:
            self.udp_tx.close()
        except Exception:
            pass
        if self.udp_rx is not None:
            try:
                self.udp_rx.close()
            except Exception:
                pass


def main(args=None) -> None:
    rclpy.init(args=args)
    node = None
    try:
        node = MuJoCoBridgeNode()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.close()
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
