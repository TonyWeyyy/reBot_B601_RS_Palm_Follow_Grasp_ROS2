#!/usr/bin/env python3
"""servo_node —— reBot Arm B601-RS 统一实时控制与唯一 CAN 主机节点（ROS2 Humble, v14 + v15）

职责与架构：
  - **唯一 CAN 主机（Single CAN Master）**：全系统仅本节点持有 `HardwareRobotBackend`（200Hz RS MIT P0~P4，
    OS 级 `fcntl.flock` 排他锁保护 `can0`），或通过 `sim:=true` 无缝切换至 `DigitalTwinBackend`（200Hz 辨识动力学）。
  - **双模安全仲裁（`IDLE` / `VISUAL_SERVO` / `MUJOCO_TELEOP`）**：
      * `VISUAL_SERVO`（v14）：运行四层解耦 `ServoV14Pipeline`（WorldTargetEstimator → 8 态 ServoFSM →
        WorldPBVSController → 不可绕过 SafetyShield）+ 选项 A `PinchGripperMapper`（实时速度冻结 + 初始角 seed）；
      * `MUJOCO_TELEOP`（v15）：运行 `SafeTeleopController`（5 道不可绕过安全防线：8° 对齐门控、分轴限速斜坡、
        0.42m 软硬墙 + Z≥0.05m 桌面净空、250ms 失联看门狗 + M6 联锁、J7 限速通道）；
      * 模式切换强制先 `backend.hold()` 并复位状态机/解除遥操作武装。
  - **专用 100Hz 实时控制线程**：独立于 `rclpy` 回调执行器，避免 GIL/定时器抖动。
  - **原生 ROS2 生态集成**：发布 `/servo_telemetry`（100Hz）、`/joint_states`（50Hz 驱动 `robot_state_publisher` & RViz2）、
    `/servo_status`（10Hz JSON）、`/servo/markers`（10Hz RViz2 软墙与目标标记）与 `tf2` 动态 `palm_target`；
    提供 `/servo/set_mode`、`/servo/clear_fault`、`/servo/return_home`、`/servo/hold` 服务及在线调参红线校验。

硬件安全红线（不可违背）：
  1. 启动必须先完成全部 URDF / 限位 / YAML / 手眼外参校验，再使能 CAN；
  2. 任意退出路径（`q` 键、Ctrl+C、SIGTERM、节点异常）必须执行：
     停 100Hz 线程 → 刷盘日志 → `backend.hold()` → `backend.stop()`（smoothstep 缓慢回零到位后失能）；
  3. 回零途中第 2 次 Ctrl+C 立即中止回零并失能。
"""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime
import json
import math
import os
import signal
import threading
import time
from typing import Optional

import numpy as np
import yaml

from geometry_msgs.msg import Point, TransformStamped
from rcl_interfaces.msg import SetParametersResult
import rclpy
from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool, String
from std_srvs.srv import Trigger
from tf2_ros import TransformBroadcaster
from visualization_msgs.msg import Marker, MarkerArray

from rebot_interfaces.msg import PalmTarget, ServoTelemetry, TeleopTarget
from rebot_interfaces.srv import SetControlMode

from .camera_factory import get_camera_profile, resolve_camera_mount_for_type
from .paths import resolve_config_file
from .servo_diagnostics import DiagnosticRecorder
from .servo_v14.config import V14Config, load_v14_config, validate_v14_config
from .servo_v14.gripper_mapper import PinchGripperMapper
from .servo_v14.pipeline import ServoV14Pipeline
from .servo_v14.robot_backend import DigitalTwinBackend, HardwareRobotBackend, RobotBackend
from .servo_v14.teleop_bridge import (
    SafeTeleopConfig,
    SafeTeleopController,
    TeleopCommand,
    TeleopStepResult,
)
from .servo_v14.types import FSMMode, Observation, RobotState, ShieldedCommand

VALID_CONTROL_MODES = ("IDLE", "VISUAL_SERVO", "MUJOCO_TELEOP")
DEFAULT_HOME_JOINTS = np.array([-0.4313, 0.3445, 0.3691, 0.0938, 0.0018, -0.0015], dtype=np.float64)


def _gripper_deg_to_prismatic_m(
    gripper_deg: float,
    closed_deg: float = 5.2,
    open_deg: float = 285.2,
    max_stroke_m: float = 0.05,
) -> float:
    span = max(1.0, float(open_deg) - float(closed_deg))
    ratio = float(np.clip((float(gripper_deg) - float(closed_deg)) / span, 0.0, 1.0))
    return ratio * float(max_stroke_m)


class ServoNode(Node):
    """reBot Arm B601-RS 统一实时控制与唯一 CAN 主机节点。"""

    def __init__(self) -> None:
        super().__init__("servo_node")

        # ── 1. 声明全部 ROS2 参数 ──────────────────────────────
        P = self.declare_parameter
        P("v14_cfg", "")
        P("rs_mit_cfg", "")
        P("grasp_cfg", "")
        P("home_pose_file", "")
        P("hand_eye_file", "")
        P("joint_offset_file", "")
        P("sim", False)
        P("control_mode", "VISUAL_SERVO")
        P("gripper_type", "soft_gripper")
        P("camera_type", "gemini305")
        P("camera_mount", "auto")
        P("custom_urdf", "")
        P("enable_follow", True)
        P("enable_gripper", True)
        P("move_to_home_on_start", True)
        P("diag_enable", True)
        P("diag_log_dir", "")
        # 高频覆盖参数（<0 表示沿用 v14.yaml 默认值；在线 ros2 param set 时强制过红线校验）
        P("distance", -1.0)
        P("gain", -1.0)
        P("gain_x", -1.0)
        P("max_vel", -1.0)
        # v15 遥操作安全参数
        P("teleop_max_speed_deg_s", 35.0)
        P("teleop_align_tol_deg", 8.0)
        P("teleop_watchdog_s", 0.25)
        # 发布频率控制
        P("joint_state_hz", 50.0)
        P("marker_hz", 10.0)
        P("status_hz", 10.0)

        # ── 2. 上电前全量配置/标定/红线预检（在碰 CAN 之前全部失败早退）──
        self.is_sim: bool = bool(self.get_parameter("sim").value)
        init_mode = str(self.get_parameter("control_mode").value).strip().upper()
        if init_mode not in VALID_CONTROL_MODES:
            raise ValueError(f"非法 control_mode={init_mode!r}，可选 {VALID_CONTROL_MODES}")
        self.control_mode: str = init_mode

        self.gripper_type: str = str(self.get_parameter("gripper_type").value).strip()
        self.camera_profile = get_camera_profile(
            str(self.get_parameter("camera_type").value).strip(),
            allow_probe=True,
        )
        self.camera_type: str = self.camera_profile.name
        self.camera_mount: str = resolve_camera_mount_for_type(
            str(self.get_parameter("camera_mount").value).strip(),
            self.camera_type,
        )
        self.custom_urdf: str = str(self.get_parameter("custom_urdf").value).strip()
        self.enable_follow: bool = bool(self.get_parameter("enable_follow").value)
        self.enable_gripper: bool = bool(self.get_parameter("enable_gripper").value)
        self.move_to_home_on_start: bool = bool(self.get_parameter("move_to_home_on_start").value)

        v14_path = resolve_config_file("v14.yaml", str(self.get_parameter("v14_cfg").value))
        if not v14_path:
            raise FileNotFoundError("未找到 config/v14.yaml")
        cfg = load_v14_config(v14_path)
        # 按所选相机同步默认跟随距离与深度有效区间（仍允许参数显式覆盖）
        cfg = replace(
            cfg,
            pbvs=replace(cfg.pbvs, distance=self.camera_profile.default_distance_m),
            depth=replace(
                cfg.depth,
                min_valid_m=self.camera_profile.depth_min_valid_m,
                max_valid_m=self.camera_profile.depth_max_valid_m,
            ),
        )
        self.cfg: V14Config = self._apply_param_overrides(cfg)

        grasp_path = resolve_config_file("grasp.yaml", str(self.get_parameter("grasp_cfg").value))
        grasp_cfg = {}
        if grasp_path:
            with open(grasp_path, "r", encoding="utf-8") as stream:
                grasp_cfg = yaml.safe_load(stream) or {}
        self.gripper_mapper = PinchGripperMapper(grasp_cfg)
        self.enable_gripper = self.enable_gripper and self.gripper_mapper.enabled

        self.home_joints = self._load_home_joints(str(self.get_parameter("home_pose_file").value))
        self.T_tcp_camera = self._load_hand_eye(str(self.get_parameter("hand_eye_file").value))
        self.joint_offset_path = resolve_config_file(
            "joint_offset.json", str(self.get_parameter("joint_offset_file").value)
        )
        self.rs_mit_path = resolve_config_file(
            "rs_mit.yaml", str(self.get_parameter("rs_mit_cfg").value)
        )

        # 校验 v15 遥操作安全参数
        hard_speed_cap = float(np.clip(float(self.get_parameter("teleop_max_speed_deg_s").value), 5.0, 60.0))
        align_tol = float(self.get_parameter("teleop_align_tol_deg").value)
        self.teleop_watchdog_s = max(0.05, float(self.get_parameter("teleop_watchdog_s").value))
        self.teleop_cfg = SafeTeleopConfig(
            align_tol_deg=align_tol,
            hard_max_speed_deg_s=hard_speed_cap,
            gripper_min_deg=self.gripper_mapper.closed_deg,
            gripper_max_deg=self.gripper_mapper.open_deg,
        ).validate()

        # ── 3. 同步状态锁与停机保护标志 ─────────────────────────
        self._lock = threading.Lock()
        self._shutdown_lock = threading.Lock()
        self._shutdown_done = False
        self._stop_event = threading.Event()
        self._returning_to_zero = False

        self._following = False
        self._latest_obs = Observation(
            seq=0,
            meas_time_s=0.0,
            host_time_s=0.0,
            visible=False,
            frozen=False,
            p_cam=None,
        )
        self._latest_pinch_px: Optional[float] = None
        self._latest_pinch_seq: int = 0
        self._last_consumed_pinch_seq: int = 0
        self._latest_teleop_cmd: Optional[TeleopCommand] = None
        self._latest_teleop_rx_s: float = 0.0
        self._des_gripper_deg: float = self.gripper_mapper.open_deg
        self._pending_home_return: bool = False

        # ── 4. 全部离线校验通过 -> 初始化机械臂后端（SIM 或 真机 CAN）──
        self.backend: RobotBackend
        if self.is_sim:
            self.backend = DigitalTwinBackend(
                sim_cfg=self.cfg.sim,
                q_init=self.home_joints,
                gripper_type=self.gripper_type,
                camera_type=self.camera_type,
                camera_mount=self.camera_mount,
                custom_urdf=self.custom_urdf,
                joint_offset_path=self.joint_offset_path,
            )
            self.get_logger().info(
                f"[SIM] 200Hz 数字孪生后端就绪 (camera={self.camera_type}, "
                f"gripper={self.gripper_type}, camera_mount={self.camera_mount})"
            )
        else:
            self.backend = HardwareRobotBackend(
                gripper_type=self.gripper_type,
                camera_type=self.camera_type,
                camera_mount=self.camera_mount,
                custom_urdf=self.custom_urdf,
                rs_config_path=self.rs_mit_path,
                joint_offset_path=self.joint_offset_path,
                install_signal_handlers=False,
            )
            self.get_logger().info(
                f"[HW] B601-RS 200Hz MIT 真机后端就绪 (camera={self.camera_type}, "
                f"gripper={self.gripper_type}, camera_mount={self.camera_mount})"
            )

        # 同步 L2 分关节速度上限
        self.backend.set_joint_speed_limits(np.asarray(self.cfg.safety.max_vel_joints, dtype=np.float64))

        # 启动平滑移动至 HOME 并初始化夹爪起点
        if self.move_to_home_on_start:
            self.get_logger().info(
                f"平滑移动至示教 HOME: {np.round(self.home_joints, 3).tolist()} rad (20°/s)"
            )
            self.backend.move_to_joints(self.home_joints, speed_deg_s=20.0, wait=True)

        if self.enable_gripper:
            cur_g = float(self.backend.get_gripper_deg())
            self.gripper_mapper.seed(cur_g)
            self._des_gripper_deg = cur_g
        else:
            # 禁用夹爪时主动张开至全开角，避免手指遮挡 Gemini 305 视野
            self.backend.set_gripper_deg(self.gripper_mapper.open_deg)
            self._des_gripper_deg = self.gripper_mapper.open_deg

        # 初始化 v14 四层流水线 & v15 遥操作安全控制器
        self.pipeline = ServoV14Pipeline(
            cfg=self.cfg,
            backend=self.backend,
            T_tcp_camera=self.T_tcp_camera,
        )
        self.pipeline.lock_current_orientation()

        self.teleop_ctrl = SafeTeleopController(
            cfg=self.teleop_cfg,
            backend=self.backend,
        )

        # 可选非阻塞高频 CSV 诊断记录器
        self.diag: Optional[DiagnosticRecorder] = None
        if bool(self.get_parameter("diag_enable").value) and self.cfg.camera.diag_enable:
            log_dir = str(self.get_parameter("diag_log_dir").value).strip() or os.path.join(os.getcwd(), "logs")
            os.makedirs(log_dir, exist_ok=True)
            log_path = os.path.join(
                log_dir, f"servo_v14_ros2_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
            )
            self.diag = DiagnosticRecorder(log_path, queue_size=self.cfg.camera.diag_queue_size)
            self.diag.start()
            self.get_logger().info(f"高频诊断 CSV 日志: {log_path}")

        # ── 5. ROS2 订阅、发布、服务与在线参数回调 ──────────────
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

        self.sub_palm = self.create_subscription(
            PalmTarget, "/palm_target", self._on_palm_target, sensor_qos
        )
        self.sub_enable = self.create_subscription(
            Bool, "/follow_enable", self._on_follow_enable, reliable_qos
        )
        self.sub_teleop = self.create_subscription(
            TeleopTarget, "/teleop_target", self._on_teleop_target, sensor_qos
        )

        self.pub_telem = self.create_publisher(ServoTelemetry, "/servo_telemetry", sensor_qos)
        self.pub_status = self.create_publisher(String, "/servo_status", reliable_qos)
        self.pub_joints = self.create_publisher(JointState, "/joint_states", reliable_qos)
        self.pub_markers = self.create_publisher(MarkerArray, "/servo/markers", reliable_qos)
        self.tf_broadcaster = TransformBroadcaster(self)

        self.srv_mode = self.create_service(SetControlMode, "/servo/set_mode", self._srv_set_mode)
        self.srv_clear = self.create_service(Trigger, "/servo/clear_fault", self._srv_clear_fault)
        self.srv_home = self.create_service(Trigger, "/servo/return_home", self._srv_return_home)
        self.srv_hold = self.create_service(Trigger, "/servo/hold", self._srv_hold)

        self.add_on_set_parameters_callback(self._on_params_changed)

        self._joint_state_period_s = 1.0 / max(1.0, float(self.get_parameter("joint_state_hz").value))
        self._marker_period_s = 1.0 / max(0.5, float(self.get_parameter("marker_hz").value))
        self._status_period_s = 1.0 / max(0.5, float(self.get_parameter("status_hz").value))

        # ── 6. 启动独立 100Hz 实时伺服控制线程 ───────────────────
        self._ctrl_thread = threading.Thread(
            target=self._control_loop,
            name="ros2-b601-servo-100hz",
            daemon=True,
        )
        self._ctrl_thread.start()

        self.get_logger().info(
            f"servo_node 就绪 | mode={self.control_mode} | sim={self.is_sim} | "
            f"follow={'ON' if self.enable_follow else 'OFF'} | gripper={'ON' if self.enable_gripper else 'OFF'} | "
            f"distance={self.cfg.pbvs.distance:.2f}m | max_vel={self.cfg.safety.max_vel:.2f}m/s | "
            f"max_r={self.cfg.safety.workspace_max_radius:.2f}m"
        )

    # ── 配置与标定加载 ────────────────────────────────────────
    def _apply_param_overrides(self, cfg: V14Config) -> V14Config:
        pbvs = cfg.pbvs
        safety = cfg.safety
        dist = float(self.get_parameter("distance").value)
        if dist > 0.0:
            pbvs = replace(pbvs, distance=dist)
        gain = float(self.get_parameter("gain").value)
        if gain > 0.0:
            pbvs = replace(pbvs, gain=gain)
        gain_x = float(self.get_parameter("gain_x").value)
        if gain_x > 0.0:
            pbvs = replace(pbvs, gain_x=gain_x)
        max_vel = float(self.get_parameter("max_vel").value)
        if max_vel > 0.0:
            safety = replace(safety, max_vel=max_vel)
        return validate_v14_config(replace(cfg, pbvs=pbvs, safety=safety))

    def _load_home_joints(self, explicit_path: str) -> np.ndarray:
        path = resolve_config_file("home_pose.json", explicit_path=explicit_path)
        if path:
            with open(path, "r", encoding="utf-8") as stream:
                raw = json.load(stream)
            q = np.asarray(raw["home_joint_pos"], dtype=np.float64)
            if q.shape == (6,) and np.all(np.isfinite(q)):
                return q
        return DEFAULT_HOME_JOINTS.copy()

    def _load_hand_eye(self, explicit_path: str) -> np.ndarray:
        fname = self.camera_profile.hand_eye_filename
        path = resolve_config_file(fname, explicit_path=explicit_path)
        if not path:
            raise FileNotFoundError(
                f"未找到 {self.camera_profile.display_name} 手眼标定文件 {fname}，"
                "请先运行 tools/handeye_joint_calib.py"
            )
        with open(path, "r", encoding="utf-8") as stream:
            raw = json.load(stream)
        T = np.asarray(raw["T_tcp_camera"], dtype=np.float64)
        if T.shape != (4, 4) or not np.all(np.isfinite(T)):
            raise ValueError(f"{fname} 中 T_tcp_camera 矩阵格式无效: {path}")
        if raw.get("calibrated") is False:
            self.get_logger().warning(
                f"当前 {fname} 为理论占位外参 (calibrated=false)，真机跟随前请重新标定！"
            )
        else:
            self.get_logger().info(
                f"已加载 {self.camera_profile.display_name} 手眼外参: {os.path.basename(path)} "
                f"(spread={raw.get('residual_spread_cm', 'N/A')}cm)"
            )
        return T

    # ── ROS2 话题回调 ─────────────────────────────────────────
    def _on_palm_target(self, msg: PalmTarget) -> None:
        now = time.monotonic()
        meas_t = float(msg.meas_time_monotonic_s)
        # 若跨机运行导致 monotonic 时钟不对齐，自动回退到本地接收时刻
        if not math.isfinite(meas_t) or meas_t <= 0.0 or abs(now - meas_t) > 2.0:
            meas_t = now

        p_cam = (
            np.array([float(msg.position[0]), float(msg.position[1]), float(msg.position[2])], dtype=np.float64)
            if msg.visible
            else None
        )
        if p_cam is not None and not np.all(np.isfinite(p_cam)):
            p_cam = None

        obs = Observation(
            seq=int(msg.seq),
            meas_time_s=meas_t,
            host_time_s=now,
            visible=bool(msg.visible and p_cam is not None),
            frozen=bool(msg.frozen),
            p_cam=p_cam,
            processing_s=float(msg.processing_s),
            hw_time_used=bool(msg.hw_time_used),
        )
        with self._lock:
            self._latest_obs = obs
            if msg.pinch_px_valid and math.isfinite(float(msg.pinch_px)):
                self._latest_pinch_px = float(msg.pinch_px)
                self._latest_pinch_seq += 1

    def _on_follow_enable(self, msg: Bool) -> None:
        enable = bool(msg.data)
        with self._lock:
            if self.control_mode != "VISUAL_SERVO" and enable:
                self.get_logger().warning(
                    f"当前处于 {self.control_mode} 模式，忽略 /follow_enable=true（请先切至 VISUAL_SERVO）"
                )
                return
            self._following = enable

        if enable:
            cleared = self.backend.clear_safety_fault()
            if cleared:
                self.get_logger().info("已清除 M6 安全监督软停机锁存")
            self.backend.hold()
            with self._lock:
                self.pipeline.reset(keep_pose_history=True)
                self.pipeline.lock_current_orientation()
            self.get_logger().info("视觉伺服跟随启动")
        else:
            self.backend.hold()
            self.get_logger().info("视觉伺服跟随暂停（保持当前位姿）")

    def _on_teleop_target(self, msg: TeleopTarget) -> None:
        q_arr = np.asarray(msg.q_des, dtype=np.float64)
        if q_arr.shape != (6,) or not np.all(np.isfinite(q_arr)):
            return
        cmd = TeleopCommand(
            seq=int(msg.seq),
            armed=bool(msg.armed),
            mode=str(msg.mode or "HOLD").strip().upper(),
            q_des=q_arr,
            gripper_deg=float(msg.gripper_deg) if math.isfinite(float(msg.gripper_deg)) else 285.2,
            max_speed_deg_s=float(msg.max_speed_deg_s) if math.isfinite(float(msg.max_speed_deg_s)) else 25.0,
            clear_fault=bool(msg.clear_fault),
        )
        with self._lock:
            self._latest_teleop_cmd = cmd
            self._latest_teleop_rx_s = time.monotonic()

    # ── ROS2 服务与在线调参（带安全红线校验）───────────────────
    def _srv_set_mode(self, req: SetControlMode.Request, resp: SetControlMode.Response):
        target = str(req.mode or "").strip().upper()
        if target not in VALID_CONTROL_MODES:
            resp.success = False
            resp.active_mode = self.control_mode
            resp.message = f"非法模式 {target!r}，可选 {VALID_CONTROL_MODES}"
            return resp
        with self._lock:
            self._following = False
            self.control_mode = target
            self._latest_teleop_cmd = None
            self.teleop_ctrl.reset()
            self.pipeline.reset(keep_pose_history=True)
        self.backend.hold()
        if target == "VISUAL_SERVO":
            self.pipeline.lock_current_orientation()
        self.get_logger().info(f"安全切换控制模式 -> {target}（已先 hold 并解除武装）")
        resp.success = True
        resp.active_mode = self.control_mode
        resp.message = f"Switched to {target}"
        return resp

    def _srv_clear_fault(self, _req: Trigger.Request, resp: Trigger.Response):
        was = self.backend.clear_safety_fault()
        resp.success = True
        resp.message = "M6 fault latch cleared" if was else "No active M6 fault latch"
        self.get_logger().info(resp.message)
        return resp

    def _srv_return_home(self, _req: Trigger.Request, resp: Trigger.Response):
        with self._lock:
            self._following = False
            self._pending_home_return = True
        resp.success = True
        resp.message = "Scheduled smooth return to HOME (20 deg/s)"
        self.get_logger().info(resp.message)
        return resp

    def _srv_hold(self, _req: Trigger.Request, resp: Trigger.Response):
        with self._lock:
            self._following = False
            self.teleop_ctrl.reset()
        self.backend.hold()
        resp.success = True
        resp.message = "Holding current joint pose (disarmed)"
        self.get_logger().info(resp.message)
        return resp

    def _on_params_changed(self, params) -> SetParametersResult:
        pbvs = self.cfg.pbvs
        safety = self.cfg.safety
        new_follow = self.enable_follow
        new_gripper = self.enable_gripper
        changed_cfg = False

        for p in params:
            if p.name == "distance" and float(p.value) > 0.0:
                pbvs = replace(pbvs, distance=float(p.value))
                changed_cfg = True
            elif p.name == "gain" and float(p.value) > 0.0:
                pbvs = replace(pbvs, gain=float(p.value))
                changed_cfg = True
            elif p.name == "gain_x" and float(p.value) > 0.0:
                pbvs = replace(pbvs, gain_x=float(p.value))
                changed_cfg = True
            elif p.name == "max_vel" and float(p.value) > 0.0:
                safety = replace(safety, max_vel=float(p.value))
                changed_cfg = True
            elif p.name == "enable_follow":
                new_follow = bool(p.value)
            elif p.name == "enable_gripper":
                new_gripper = bool(p.value) and self.gripper_mapper.enabled

        if changed_cfg:
            try:
                new_cfg = validate_v14_config(replace(self.cfg, pbvs=pbvs, safety=safety))
            except Exception as exc:
                self.get_logger().error(f"拒绝不安全参数修改: {exc}")
                return SetParametersResult(successful=False, reason=str(exc))
            with self._lock:
                self.cfg = new_cfg
                self.pipeline.cfg = new_cfg
                self.pipeline.controller.pbvs_cfg = new_cfg.pbvs
                self.pipeline.controller.safety_cfg = new_cfg.safety
                self.pipeline.shield.cfg = new_cfg.safety

        self.enable_follow = new_follow
        self.enable_gripper = new_gripper
        return SetParametersResult(successful=True)

    # ── 100Hz 专用实时控制循环 ─────────────────────────────────
    def _control_loop(self) -> None:
        dt_nom = self.cfg.ctrl_dt_s
        next_tick = time.perf_counter()
        last_t = time.monotonic()
        last_js_pub = 0.0
        last_marker_pub = 0.0
        last_status_pub = 0.0

        while not self._stop_event.is_set():
            now = time.monotonic()
            dt = max(1e-4, min(0.05, now - last_t))
            last_t = now

            with self._lock:
                mode = self.control_mode
                following = self._following
                obs = self._latest_obs
                pinch_px = self._latest_pinch_px
                pinch_seq = self._latest_pinch_seq
                teleop_cmd = self._latest_teleop_cmd
                teleop_rx_s = self._latest_teleop_rx_s
                do_home = self._pending_home_return
                if do_home:
                    self._pending_home_return = False

            if do_home:
                self.backend.hold()
                self.backend.move_to_joints(self.home_joints, speed_deg_s=20.0, wait=True)
                with self._lock:
                    self.pipeline.reset(keep_pose_history=False)
                    self.pipeline.lock_current_orientation(self.home_joints)
                    self.teleop_ctrl.reset()
                next_tick = time.perf_counter()
                last_t = time.monotonic()
                continue

            robot_state: RobotState = self.backend.get_state(now)
            tcp_pos_cmd, _ = self.backend.fk_only(robot_state.q_cmd)

            telem_msg = ServoTelemetry()
            telem_msg.header.stamp = self.get_clock().now().to_msg()
            telem_msg.header.frame_id = "base_link"
            telem_msg.control_mode = mode
            telem_msg.is_sim = bool(self.is_sim)
            telem_msg.t_mos_max_c = float(robot_state.t_mos_max_c)
            telem_msg.thermal_speed_scale = float(robot_state.thermal_speed_scale)
            telem_msg.supervisor_latched = bool(robot_state.supervisor_latched)
            telem_msg.supervisor_reason = str(robot_state.supervisor_reason)
            telem_msg.mit_period_p99_ms = float(robot_state.mit_period_p99_ms)
            telem_msg.can_fail_total = int(robot_state.can_fail_total)
            telem_msg.tau_ff = [float(x) for x in robot_state.tau_ff_nm]
            telem_msg.tcp_xyz = [float(x) for x in tcp_pos_cmd]

            p_world_vis: Optional[np.ndarray] = None

            if mode == "VISUAL_SERVO":
                if self.enable_follow:
                    shielded, telem = self.pipeline.step(
                        obs=obs,
                        robot_state=robot_state,
                        dt_s=dt,
                        following_enabled=following,
                        apply_to_backend=True,
                    )
                    if shielded.trigger_return_home:
                        self.get_logger().warning("越出硬工作空间 >5cm，缓慢自动回 HOME！")
                        with self._lock:
                            self._following = False
                        self.backend.hold()
                        self.backend.move_to_joints(self.home_joints, speed_deg_s=15.0, wait=True)
                        with self._lock:
                            self.pipeline.reset(keep_pose_history=False)
                            self.pipeline.lock_current_orientation(self.home_joints)
                        following = False

                    arm_joint_speed = float(telem.joint_speed_max)
                    if self.diag is not None:
                        self.diag.log(self.pipeline.telemetry_to_diag_row(telem, robot_state, following))

                    telem_msg.fsm_mode = telem.mode.value
                    telem_msg.following = bool(following)
                    telem_msg.visible = bool(telem.visible)
                    telem_msg.frozen = bool(telem.frozen)
                    telem_msg.kf_valid = bool(telem.kf_valid)
                    telem_msg.q_cmd = [float(x) for x in telem.q_cmd]
                    telem_msg.dq_cmd = [float(x) for x in telem.dq_cmd]
                    telem_msg.q_act = [float(x) for x in telem.q_act]
                    telem_msg.dq_act = [float(x) for x in telem.dq_act]
                    telem_msg.tau_act = [float(x) for x in telem.tau_act]
                    telem_msg.error_cam = [float(x) for x in telem.error_cam]
                    telem_msg.error_norm_m = float(telem.error_norm_m)
                    telem_msg.p_world_est = [float(x) for x in telem.p_world_est]
                    telem_msg.v_world_est = [float(x) for x in telem.v_world_est]
                    telem_msg.tracking_err_max_deg = float(telem.tracking_err_max_deg)
                    telem_msg.joint_speed_max = arm_joint_speed
                    telem_msg.obs_age_ms = float(telem.obs_age_ms)
                    telem_msg.lead_ms = float(telem.lead_ms)
                    telem_msg.ctrl_work_ms = float(telem.ctrl_work_ms)
                    telem_msg.shield_flags = str(telem.shield_flags)
                    if telem.visible and telem.kf_valid:
                        p_world_vis = telem.p_world_est.copy()
                else:
                    arm_joint_speed = 0.0
                    telem_msg.fsm_mode = FSMMode.IDLE.value
                    telem_msg.following = False
                    telem_msg.visible = bool(obs.visible)
                    telem_msg.frozen = bool(obs.frozen)
                    telem_msg.q_cmd = [float(x) for x in robot_state.q_cmd]
                    telem_msg.dq_cmd = [0.0] * 6
                    telem_msg.q_act = [float(x) for x in robot_state.q_act]
                    telem_msg.dq_act = [float(x) for x in robot_state.dq_act]
                    telem_msg.tau_act = [float(x) for x in robot_state.tau_act]
                    telem_msg.tracking_err_max_deg = float(
                        np.max(np.abs(np.rad2deg(robot_state.q_cmd - robot_state.q_act)))
                    )

                # 选项 A：夹爪捏合滤波 + 实时关节速度冻结统一在 servo_node 执行
                if self.enable_gripper and pinch_seq != self._last_consumed_pinch_seq:
                    self._last_consumed_pinch_seq = pinch_seq
                    g_deg = self.gripper_mapper.update(pinch_px, now, arm_joint_speed)
                    if g_deg is not None:
                        self.backend.set_gripper_deg(g_deg)
                        self._des_gripper_deg = g_deg

            elif mode == "MUJOCO_TELEOP":
                active_cmd = (
                    teleop_cmd
                    if (teleop_cmd is not None and (now - teleop_rx_s) <= self.teleop_watchdog_s)
                    else None
                )
                if active_cmd is not None and active_cmd.clear_fault:
                    if self.backend.clear_safety_fault():
                        self.get_logger().info("[v15] 已通过 MuJoCo 指令清除 M6 锁存")

                res: TeleopStepResult = self.teleop_ctrl.step(
                    cmd=active_cmd,
                    robot_state=robot_state,
                    dt_s=dt,
                    apply_to_backend=False,
                )
                if res.trigger_return_home:
                    self.get_logger().warning("[v15] 越出硬工作空间 >5cm，自动安全回 HOME！")
                    self.backend.hold()
                    self.backend.move_to_joints(self.home_joints, speed_deg_s=15.0, wait=True)
                    self.teleop_ctrl.reset()
                else:
                    sh = ShieldedCommand(
                        q_cmd_next=res.q_cmd_next,
                        dq_cmd_safe=res.dq_cmd_safe,
                        dq_ff_safe=res.dq_ff_safe,
                        reach_radius_m=res.reach_radius_m,
                        trigger_return_home=False,
                        soft_wall_active=res.soft_wall_active,
                        limit_cushion_active=res.limit_clamped,
                        singularity_active=False,
                        speed_clamped=False,
                        manipulability=1.0,
                        shield_reason=res.reason,
                    )
                    if res.armed:
                        self.backend.apply_command(sh, dt)
                    elif res.reason in ("WATCHDOG_TIMEOUT", "M6_FAULT"):
                        self.backend.hold()

                    if self.enable_gripper and res.gripper_deg_cmd is not None:
                        self.backend.set_gripper_deg(res.gripper_deg_cmd)
                        self._des_gripper_deg = float(res.gripper_deg_cmd)

                telem_msg.fsm_mode = res.mode
                telem_msg.following = bool(res.armed)
                telem_msg.q_cmd = [float(x) for x in res.q_cmd_next]
                telem_msg.dq_cmd = [float(x) for x in res.dq_cmd_safe]
                telem_msg.q_act = [float(x) for x in robot_state.q_act]
                telem_msg.dq_act = [float(x) for x in robot_state.dq_act]
                telem_msg.tau_act = [float(x) for x in robot_state.tau_act]
                telem_msg.tracking_err_max_deg = float(res.tracking_err_max_deg)
                telem_msg.joint_speed_max = float(np.max(np.abs(res.dq_cmd_safe)))
                telem_msg.shield_flags = str(res.reason)
                telem_msg.teleop_armed = bool(res.armed)
                telem_msg.teleop_mode = str(res.mode)
                telem_msg.teleop_reason = str(res.reason)
                telem_msg.align_err_deg = float(res.align_err_deg)
                telem_msg.teleop_cmd_seq_ack = int(res.cmd_seq_ack)

            else:  # IDLE
                telem_msg.fsm_mode = FSMMode.IDLE.value
                telem_msg.q_cmd = [float(x) for x in robot_state.q_cmd]
                telem_msg.dq_cmd = [0.0] * 6
                telem_msg.q_act = [float(x) for x in robot_state.q_act]
                telem_msg.dq_act = [float(x) for x in robot_state.dq_act]
                telem_msg.tau_act = [float(x) for x in robot_state.tau_act]
                telem_msg.tracking_err_max_deg = float(
                    np.max(np.abs(np.rad2deg(robot_state.q_cmd - robot_state.q_act)))
                )

            cur_gripper_deg = float(self.backend.get_gripper_deg())
            telem_msg.gripper_deg = cur_gripper_deg
            telem_msg.des_gripper_deg = float(self._des_gripper_deg)

            if rclpy.ok():
                try:
                    self.pub_telem.publish(telem_msg)
                except Exception:
                    pass

                if (now - last_js_pub) >= self._joint_state_period_s:
                    last_js_pub = now
                    self._publish_joint_states(robot_state, cur_gripper_deg, telem_msg.header.stamp)
                    if p_world_vis is not None:
                        self._broadcast_palm_tf(p_world_vis, telem_msg.header.stamp)

                if (now - last_marker_pub) >= self._marker_period_s:
                    last_marker_pub = now
                    self._publish_markers(tcp_pos_cmd, p_world_vis, telem_msg.header.stamp)

                if (now - last_status_pub) >= self._status_period_s:
                    last_status_pub = now
                    st = String()
                    st.data = json.dumps(
                        {
                            "mode": telem_msg.control_mode,
                            "fsm": telem_msg.fsm_mode,
                            "following": telem_msg.following,
                            "sim": telem_msg.is_sim,
                            "err_m": round(telem_msg.error_norm_m, 4),
                            "joint_speed": round(telem_msg.joint_speed_max, 3),
                            "track_err_deg": round(telem_msg.tracking_err_max_deg, 2),
                            "t_mos": round(telem_msg.t_mos_max_c, 1),
                            "m6": telem_msg.supervisor_latched,
                            "gripper_deg": round(cur_gripper_deg, 1),
                            "tcp": [round(float(x), 4) for x in tcp_pos_cmd],
                        },
                        separators=(",", ":"),
                    )
                    try:
                        self.pub_status.publish(st)
                    except Exception:
                        pass

            next_tick += dt_nom
            sleep_s = next_tick - time.perf_counter()
            if sleep_s > 0.0:
                time.sleep(sleep_s)
            else:
                next_tick = time.perf_counter()

    def _publish_joint_states(self, state: RobotState, gripper_deg: float, stamp) -> None:
        js = JointState()
        js.header.stamp = stamp
        q_vis = np.asarray(state.q_act, dtype=np.float64) + self.backend.joint_offset
        names = ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"]
        positions = [float(x) for x in q_vis]
        velocities = [float(x) for x in state.dq_act]
        efforts = [float(x) for x in state.tau_act]
        if self.gripper_type.strip().lower() != "none":
            stroke = _gripper_deg_to_prismatic_m(
                gripper_deg,
                closed_deg=self.gripper_mapper.closed_deg,
                open_deg=self.gripper_mapper.open_deg,
            )
            names.extend(["gripper_joint1", "gripper_joint2"])
            positions.extend([stroke, stroke])
            velocities.extend([0.0, 0.0])
            efforts.extend([0.0, 0.0])
        js.name = names
        js.position = positions
        js.velocity = velocities
        js.effort = efforts
        try:
            self.pub_joints.publish(js)
        except Exception:
            pass

    def _broadcast_palm_tf(self, p_world: np.ndarray, stamp) -> None:
        tf_msg = TransformStamped()
        tf_msg.header.stamp = stamp
        tf_msg.header.frame_id = "base_link"
        tf_msg.child_frame_id = "palm_target"
        tf_msg.transform.translation.x = float(p_world[0])
        tf_msg.transform.translation.y = float(p_world[1])
        tf_msg.transform.translation.z = float(p_world[2])
        tf_msg.transform.rotation.w = 1.0
        try:
            self.tf_broadcaster.sendTransform(tf_msg)
        except Exception:
            pass

    def _publish_markers(self, tcp_pos: np.ndarray, p_world: Optional[np.ndarray], stamp) -> None:
        arr = MarkerArray()

        # 1. 0.42m 水平工作空间安全软墙环
        ring = Marker()
        ring.header.stamp = stamp
        ring.header.frame_id = "base_link"
        ring.ns = "safety_wall"
        ring.id = 0
        ring.type = Marker.LINE_STRIP
        ring.action = Marker.ADD
        ring.scale.x = 0.004
        ring.color.r = 1.0
        ring.color.g = 0.65
        ring.color.b = 0.1
        ring.color.a = 0.85
        r_wall = float(self.cfg.safety.workspace_max_radius)
        z_wall = float(self.cfg.safety.workspace_min[2])
        for k in range(65):
            ang = 2.0 * math.pi * k / 64.0
            ring.points.append(Point(x=r_wall * math.cos(ang), y=r_wall * math.sin(ang), z=z_wall))
        arr.markers.append(ring)

        # 2. TCP 当前指令标记
        tcp_m = Marker()
        tcp_m.header.stamp = stamp
        tcp_m.header.frame_id = "base_link"
        tcp_m.ns = "tcp_cmd"
        tcp_m.id = 1
        tcp_m.type = Marker.SPHERE
        tcp_m.action = Marker.ADD
        tcp_m.pose.position.x = float(tcp_pos[0])
        tcp_m.pose.position.y = float(tcp_pos[1])
        tcp_m.pose.position.z = float(tcp_pos[2])
        tcp_m.pose.orientation.w = 1.0
        tcp_m.scale.x = tcp_m.scale.y = tcp_m.scale.z = 0.018
        tcp_m.color.r = 0.1
        tcp_m.color.g = 0.85
        tcp_m.color.b = 0.95
        tcp_m.color.a = 0.85
        arr.markers.append(tcp_m)

        # 3. 掌心估计目标球
        palm_m = Marker()
        palm_m.header.stamp = stamp
        palm_m.header.frame_id = "base_link"
        palm_m.ns = "palm_target"
        palm_m.id = 2
        palm_m.type = Marker.SPHERE
        if p_world is not None:
            palm_m.action = Marker.ADD
            palm_m.pose.position.x = float(p_world[0])
            palm_m.pose.position.y = float(p_world[1])
            palm_m.pose.position.z = float(p_world[2])
            palm_m.pose.orientation.w = 1.0
            palm_m.scale.x = palm_m.scale.y = palm_m.scale.z = 0.036
            palm_m.color.r = 0.15
            palm_m.color.g = 0.95
            palm_m.color.b = 0.35
            palm_m.color.a = 0.9
        else:
            palm_m.action = Marker.DELETE
        arr.markers.append(palm_m)

        try:
            self.pub_markers.publish(arr)
        except Exception:
            pass

    # ── 统一 drop-proof 安全停机红线 ─────────────────────────
    def abort_return_to_zero(self) -> None:
        self.backend.abort_return_to_zero()

    def safe_shutdown(self) -> None:
        """幂等安全退出链：停 100Hz 线程 → 刷盘日志 → hold() → 缓慢回零到位 → 失能。"""
        with self._shutdown_lock:
            if self._shutdown_done:
                return
            self._shutdown_done = True
            self._returning_to_zero = True

        print("\n[servo_node] 启动统一安全退出链（停伺服 -> 保持 -> 缓慢回零 -> 到位失能）...")
        self._stop_event.set()
        if self._ctrl_thread.is_alive():
            self._ctrl_thread.join(timeout=2.0)

        if self.diag is not None:
            try:
                self.diag.stop()
            except Exception:
                pass

        try:
            self.backend.hold()
        except Exception:
            pass

        try:
            self.backend.stop()
        except Exception as exc:
            print(f"[servo_node] backend.stop() 异常: {exc}")

        self._returning_to_zero = False
        print("[servo_node] 安全停机流程完成")


def main(args=None) -> None:
    rclpy.init(args=args)
    node: Optional[ServoNode] = None
    executor = SingleThreadedExecutor()
    stop_requested = threading.Event()
    sig_count = {"n": 0}

    def _sig_handler(signum, frame):
        # 严格异步信号安全：不在信号处理器内调用 rclpy.shutdown()，避免 rcl_wait 死锁导致 SIGTERM 升级
        sig_count["n"] += 1
        if sig_count["n"] == 1:
            stop_requested.set()
            if node is not None:
                node._stop_event.set()
        else:
            print("\n[servo_node] 收到第 2 次中断信号，紧急中止回零！", flush=True)
            if node is not None:
                node.abort_return_to_zero()

    signal.signal(signal.SIGINT, _sig_handler)
    signal.signal(signal.SIGTERM, _sig_handler)

    try:
        node = ServoNode()
        executor.add_node(node)
        while rclpy.ok() and not stop_requested.is_set():
            executor.spin_once(timeout_sec=0.05)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.safe_shutdown()
            try:
                executor.remove_node(node)
                node.destroy_node()
            except Exception:
                pass
        try:
            executor.shutdown()
        except Exception:
            pass
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
