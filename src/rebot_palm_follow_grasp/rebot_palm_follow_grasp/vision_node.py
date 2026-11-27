#!/usr/bin/env python3
"""vision_node —— Orbbec Gemini 305 + MediaPipe ROI/LK + 4层深度保护链 + OpenCV HUD（ROS2 版）

职责（与 v14.0 感知管线逐一对应）：
  - Gemini305Camera（848×480@60fps、HW D2C、动态 depth_scale、强置零畸变、latest_only）
  - PalmDetector（迟滞 ROI 裁剪）+ LKPalmBridge（掉检光流顶帧）+ PalmTracker
  - DepthProtectionChain（7×7→14×14→21×21、跳变剔除、5 帧一致重获、限速+One Euro、深度冻结）
  - 选项 A：提取原始 2D 捏合像素 `pinch_px` 随 `/palm_target` 发布，由持有机械臂的 `servo_node`
    统一执行 `PinchGripperMapper`（One Euro 滤波 + 运动速度冻结 + 初始角度 seed），杜绝跨节点状态撕裂
  - 键盘 `g`/`Space` 发布 `/follow_enable`（Bool）；`q`/`Esc` 触发节点退出并联动 launch 让 `servo_node` 安全回零
  - 订阅 `/servo_telemetry`（ServoTelemetry）实时绘制 FSM / 误差 / 温度 / M6 故障 HUD

安全设计：
  - 本节点绝不打开 CAN；退出时调用 `os._exit(0)` 规避 MediaPipe/OpenCV 析构挂死。
"""

from __future__ import annotations

import os
import signal
import sys
import threading
import time
import traceback
from dataclasses import replace
from typing import Optional

import cv2
import numpy as np

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import Bool

from rebot_interfaces.msg import PalmTarget, ServoTelemetry

from .camera_factory import create_camera, get_camera_profile
from .palm_detection import (
    LKPalmBridge,
    PalmDetector,
    PalmTracker,
    draw_landmarks,
    draw_palm,
    pinch_distance_px,
    pixel_to_3d,
)
from .paths import resolve_config_file
from .servo_timing import CameraTimestampCalibrator
from .servo_v14.config import load_v14_config, validate_v14_config
from .servo_v14.depth_guard import DepthProtectionChain


class VisionNode(Node):
    """Orbbec Gemini 305 视觉感知与 HUD 节点。"""

    def __init__(self) -> None:
        super().__init__("vision_node")

        P = self.declare_parameter
        P("v14_cfg", "")
        P("camera_type", "gemini305")
        P("headless", False)
        P("fps", -1)
        P("distance", -1.0)
        P("detector_backend", "")
        P("color_exposure_ms", -1.0)
        P("enable_keyboard_global", True)

        v14_path = resolve_config_file("v14.yaml", str(self.get_parameter("v14_cfg").value))
        if not v14_path:
            raise FileNotFoundError("未找到 config/v14.yaml")
        cfg = load_v14_config(v14_path)

        req_cam_type = str(self.get_parameter("camera_type").value).strip()
        cam_profile = get_camera_profile(req_cam_type, allow_probe=True)
        self.camera_profile = cam_profile

        cam_cfg = replace(
            cfg.camera,
            width=cam_profile.width,
            height=cam_profile.height,
        )
        depth_cfg = replace(
            cfg.depth,
            min_valid_m=cam_profile.depth_min_valid_m,
            max_valid_m=cam_profile.depth_max_valid_m,
        )
        pbvs_cfg = replace(cfg.pbvs, distance=cam_profile.default_distance_m)

        fps_ovr = int(self.get_parameter("fps").value)
        if fps_ovr > 0:
            cam_cfg = replace(cam_cfg, fps=fps_ovr)
        dist_ovr = float(self.get_parameter("distance").value)
        if dist_ovr > 0.0:
            pbvs_cfg = replace(pbvs_cfg, distance=dist_ovr)
        be_ovr = str(self.get_parameter("detector_backend").value).strip().lower()
        if be_ovr in ("auto", "cpu", "gpu"):
            cam_cfg = replace(cam_cfg, detector_backend=be_ovr)
        exp_ovr = float(self.get_parameter("color_exposure_ms").value)
        if exp_ovr >= 0.0:
            cam_cfg = replace(cam_cfg, color_exposure_ms=exp_ovr)

        self.cfg = validate_v14_config(replace(cfg, camera=cam_cfg, depth=depth_cfg, pbvs=pbvs_cfg))
        self.headless = bool(self.get_parameter("headless").value)
        self.enable_keyboard_global = bool(self.get_parameter("enable_keyboard_global").value)

        # QoS: 视觉观测走 BestEffort depth=1（只保留最新帧，零排队延迟）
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

        self.pub_target = self.create_publisher(PalmTarget, "/palm_target", sensor_qos)
        self.pub_enable = self.create_publisher(Bool, "/follow_enable", reliable_qos)
        self.sub_telem = self.create_subscription(
            ServoTelemetry, "/servo_telemetry", self._on_telemetry, sensor_qos
        )

        self._lock = threading.Lock()
        self._following = False
        self._last_toggle_s = 0.0
        self._last_telem: Optional[ServoTelemetry] = None
        self._stop_event = threading.Event()

        # 按 camera_type 创建并启动 Gemini 305 或 Gemini 2 相机
        self.camera_profile, self.camera = create_camera(
            self.camera_profile.name,
            width=self.cfg.camera.width,
            height=self.cfg.camera.height,
            fps=self.cfg.camera.fps,
            color_exposure_ms=self.cfg.camera.color_exposure_ms,
            force_zero_distortion=self.cfg.camera.force_zero_distortion,
        )

        self.detector = PalmDetector(
            backend=self.cfg.camera.detector_backend,
            roi_enable=self.cfg.camera.roi_crop_enable,
            roi_scale=self.cfg.camera.roi_crop_scale,
        )
        self.lk_bridge = LKPalmBridge(
            enable=self.cfg.camera.hybrid_track_enable,
            max_frames=self.cfg.camera.hybrid_max_frames,
            box_half=self.cfg.camera.hybrid_box_half,
            max_step_px=self.cfg.camera.hybrid_max_step_px,
        )
        self.tracker = PalmTracker()
        self.depth_guard = DepthProtectionChain(
            self.cfg.depth, target_distance_m=self.cfg.pbvs.distance
        )
        self.ts_cal = CameraTimestampCalibrator(
            max_transport_s=self.cfg.camera.hw_max_transport_s
        )

        self._kb_listener = None
        if self.enable_keyboard_global and not self.headless:
            self._start_global_keyboard()

        self.get_logger().info(
            f"vision_node 就绪: {self.camera_profile.display_name} "
            f"{self.camera.width}x{self.camera.height}@{self.cfg.camera.fps}fps | "
            f"MediaPipe={self.detector.backend} | distance={self.cfg.pbvs.distance:.2f}m | "
            f"depth=[{self.cfg.depth.min_valid_m:.2f},{self.cfg.depth.max_valid_m:.2f}]m | "
            f"headless={self.headless}"
        )

    def _on_telemetry(self, msg: ServoTelemetry) -> None:
        with self._lock:
            self._last_telem = msg
            self._following = bool(msg.following)

    def _toggle_following(self) -> None:
        now = time.monotonic()
        with self._lock:
            if now - self._last_toggle_s < 0.25:
                return
            self._last_toggle_s = now
            new_state = not self._following
            self._following = new_state
        msg = Bool()
        msg.data = new_state
        self.pub_enable.publish(msg)
        self.get_logger().info(f"发布 /follow_enable = {new_state}")

    def _start_global_keyboard(self) -> None:
        try:
            from pynput import keyboard as pynput_kb

            def on_press(key):
                if key == pynput_kb.Key.esc:
                    self._stop_event.set()
                    return False
                if key == pynput_kb.Key.space:
                    self._toggle_following()
                    return None
                ch = getattr(key, "char", None)
                if ch in ("g", "G"):
                    self._toggle_following()
                elif ch in ("q", "Q"):
                    self._stop_event.set()
                    return False
                return None

            self._kb_listener = pynput_kb.Listener(on_press=on_press)
            self._kb_listener.start()
        except Exception:
            self._kb_listener = None

    def run_loop(self) -> None:
        """60Hz 主视觉循环（同时以非阻塞方式泵送 rclpy 回调）。"""
        seq = 0
        lost_streak = 0
        win_name = f"reBot B601-RS + {self.camera_profile.display_name} (ROS2 v14)"
        fps_t0 = time.monotonic()
        fps_cnt = 0
        disp_fps = 0.0

        while not self._stop_event.is_set() and rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.0)

            t0 = time.perf_counter()
            color_img, depth_img, depth_scale = self.camera.get_frames(latest_only=True)
            host_t = time.monotonic()
            if color_img is None:
                time.sleep(0.002)
                continue

            fps_cnt += 1
            if host_t - fps_t0 >= 1.0:
                disp_fps = fps_cnt / (host_t - fps_t0)
                fps_cnt = 0
                fps_t0 = host_t

            hw_ts_raw, _ = self.camera.get_last_frame_timing()
            hw_ts = hw_ts_raw if self.cfg.camera.hw_timestamp_enable else None
            meas_t, hw_used = self.ts_cal.update(hw_ts, host_t)

            u_det, v_det, landmarks = self.detector.detect(color_img)
            proc_s = time.perf_counter() - t0

            det_uv = (u_det, v_det) if u_det is not None else None
            out_u, out_v, src = self.lk_bridge.update(color_img, det_uv)
            track = self.tracker.update((out_u, out_v) if out_u is not None else None)

            # 选项 A：仅在新鲜 MediaPipe 检测帧提取原始 2D 捏合像素，滤波与运动冻结统一由 servo_node 执行
            pinch_px = 0.0
            pinch_px_valid = False
            pinch_pts = None
            if landmarks is not None and src == "det":
                p_px, p4, p8 = pinch_distance_px(landmarks, color_img.shape)
                if p_px is not None and np.isfinite(p_px):
                    pinch_px = float(p_px)
                    pinch_px_valid = True
                    pinch_pts = (p4, p8)

            msg = PalmTarget()
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.header.frame_id = "camera_color_optical_frame"
            msg.meas_time_monotonic_s = float(meas_t)
            msg.processing_s = float(proc_s)
            msg.hw_time_used = bool(hw_used)
            msg.bridged = bool(src == "lk")
            msg.pinch_px = float(pinch_px)
            msg.pinch_px_valid = bool(pinch_px_valid)
            msg.pinch_deg = 0.0
            msg.pinch_valid = False

            if track is not None and track["lost"] == 0:
                lost_streak = 0
                u, v = int(track["u"]), int(track["v"])
                eff_scale = depth_scale if depth_scale is not None else (self.camera.depth_scale or 0.001)
                raw_z = self.depth_guard.extract_raw_depth(depth_img, u, v, eff_scale)
                d_res = self.depth_guard.update(raw_z, host_t)
                if d_res.valid:
                    p_cam = pixel_to_3d(
                        u, v, d_res.z_m,
                        self.camera.fx, self.camera.fy, self.camera.cx, self.camera.cy,
                    )
                    track["x3d"], track["y3d"], track["z3d"] = float(p_cam[0]), float(p_cam[1]), float(p_cam[2])
                    seq += 1
                    msg.seq = int(seq)
                    msg.position = [float(p_cam[0]), float(p_cam[1]), float(p_cam[2])]
                    msg.visible = True
                    msg.frozen = bool(d_res.frozen)
                    msg.lost = 0
                else:
                    msg.seq = int(seq)
                    msg.position = [0.0, 0.0, 0.0]
                    msg.visible = False
                    msg.frozen = False
                    msg.lost = int(lost_streak)
            else:
                lost_streak += 1
                if lost_streak >= 30:
                    self.depth_guard.reset()
                msg.seq = int(seq)
                msg.position = [0.0, 0.0, 0.0]
                msg.visible = False
                msg.frozen = False
                msg.lost = int(lost_streak)

            self.pub_target.publish(msg)

            if not self.headless:
                vis = color_img.copy()
                if landmarks is not None:
                    draw_landmarks(vis, landmarks)
                if track is not None and track["lost"] == 0:
                    draw_palm(vis, track, int(round(self.camera.cx)), int(round(self.camera.cy)))
                if pinch_pts is not None:
                    p4, p8 = pinch_pts
                    if p4 is not None and p8 is not None:
                        cv2.line(vis, (int(p4[0]), int(p4[1])), (int(p8[0]), int(p8[1])), (0, 220, 255), 2)

                with self._lock:
                    telem = self._last_telem
                    following = self._following

                mode_txt = telem.fsm_mode if telem is not None else ("FOLLOW" if following else "NO_SERVO")
                err_cm = (telem.error_norm_m * 100.0) if telem is not None else 0.0
                tmos = telem.t_mos_max_c if telem is not None else 0.0
                g_deg = telem.gripper_deg if telem is not None else 0.0
                m6 = bool(telem.supervisor_latched) if telem is not None else False
                sim_tag = " [SIM]" if (telem is not None and telem.is_sim) else ""

                banner_color = (0, 0, 255) if m6 else ((0, 220, 0) if following else (0, 180, 255))
                cv2.putText(
                    vis,
                    f"MODE:{mode_txt}{sim_tag} | FPS:{disp_fps:.0f} | ERR:{err_cm:.1f}cm | J7:{g_deg:.0f}deg | MOS:{tmos:.0f}C",
                    (10, 26),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.56,
                    banner_color,
                    2,
                )
                if m6 and telem is not None:
                    cv2.putText(
                        vis,
                        f"M6 FAULT HOLD ({telem.supervisor_reason}) - Press g/Space to clear",
                        (10, 54),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (0, 0, 255),
                        2,
                    )
                else:
                    z_txt = f"z={msg.position[2]:.3f}m" if msg.visible else "NO_PALM"
                    frz_txt = " [FROZEN]" if msg.frozen else ""
                    lk_txt = " [LK]" if msg.bridged else ""
                    cv2.putText(
                        vis,
                        f"{z_txt}{frz_txt}{lk_txt} | pinch={pinch_px:.0f}px | g/Space:Toggle  q/Esc:SafeExit",
                        (10, 52),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.50,
                        (230, 230, 230),
                        1,
                    )
                cv2.imshow(win_name, vis)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    self._stop_event.set()
                    break
                if key in (ord("g"), ord("G"), ord(" ")):
                    self._toggle_following()

    def shutdown(self) -> None:
        self._stop_event.set()
        try:
            msg = Bool()
            msg.data = False
            self.pub_enable.publish(msg)
        except Exception:
            pass
        if self._kb_listener is not None:
            try:
                self._kb_listener.stop()
            except Exception:
                pass
        try:
            self.camera.stop()
        except Exception:
            pass
        if not self.headless:
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass


def main(args=None) -> None:
    rclpy.init(args=args)
    node: Optional[VisionNode] = None
    exit_code = 0

    def _sig_handler(signum, frame):
        if node is not None:
            node._stop_event.set()

    signal.signal(signal.SIGINT, _sig_handler)
    signal.signal(signal.SIGTERM, _sig_handler)

    try:
        node = VisionNode()
        node.run_loop()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except Exception:
        exit_code = 1
        traceback.print_exc(file=sys.stderr)
        sys.stderr.flush()
    finally:
        if node is not None:
            node.shutdown()
        sys.stdout.flush()
        sys.stderr.flush()
        # MediaPipe/OpenCV 析构可能挂死；vision_node 不持有机械臂，直接带状态码退出
        os._exit(exit_code)


if __name__ == "__main__":
    main()
