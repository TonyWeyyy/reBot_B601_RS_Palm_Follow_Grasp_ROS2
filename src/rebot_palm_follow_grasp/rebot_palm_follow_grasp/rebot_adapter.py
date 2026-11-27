#!/usr/bin/env python3
"""reBot Arm B601-RS hardware adapter (ROS2 Humble, Pinocchio-free).

Wraps the standalone 200Hz RobStride MIT controller (`rs_controller.ReBotRSMITController`)
and our verified pure-NumPy `URDFKinematicsDynamics` engine (machine-precision parity
with Pinocchio, zero ROS2/Boost/eigenpy ABI conflict):

Safety & architectural invariants:
  1. Pre-flight validation BEFORE enabling CAN: parses URDF, computes joint limits,
     loads `rs_mit.yaml` and `joint_offset.json` BEFORE opening SocketCAN `can0`.
  2. Single CAN Master on `can0`: all 7 motors (J1~J6 arm + J7 gripper) share one
     `ReBotRSMITController` guarded by an OS-level `fcntl.flock` exclusive lock.
  3. Unit & offset boundary: underlying SDK uses degrees (7 channels); this adapter
     exposes radians / meters / Nm (6 arm joints). `joint_offset.json` is applied
     ONLY to FK / Jacobian / gravity torque, never to commanded SDK angles.
  4. Selectable URDF variants: supports `gripper_type` (`soft_gripper` / `rigid` /
     `none`), `camera_mount` (`gemini305_v3` / `none`), and `custom_urdf`.
  5. Drop-proof shutdown red line: `stop()` ALWAYS runs `return_to_zero=True, wait=True`.
"""

from __future__ import annotations

import json
import os
import time
from typing import Optional, Sequence, Tuple

import numpy as np

from .camera_factory import get_camera_profile
from .paths import resolve_config_file, resolve_urdf_file
from .rs_controller import (
    DEFAULT_RS_MIT_CONFIG_PATH,
    ReBotRSMITController,
    load_rs_mit_config,
)
from .urdf_kinematics import URDFKinematicsDynamics

B601_RS_JOINT_NAMES = ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"]

# Soft joint margin (rad): shrink URDF hard limits inward by 10 deg on both ends
JOINT_LIMIT_MARGIN = np.deg2rad(10.0)

# Per-joint speed envelopes (rad/s): load-bearing J2/J3 MUST NEVER exceed 2.0 rad/s
MAX_JOINT_SPEED = np.array([2.0, 2.0, 2.0, 2.0, 2.0, 2.0], dtype=np.float64)
HARD_MAX_JOINT_SPEED = np.array([2.5, 2.0, 2.0, 3.0, 3.0, 2.5], dtype=np.float64)

# J7 gripper (RS00) limits
GRIPPER_SPEED_DEG_S = 500.0
GRIPPER_SOFT_LIMIT_DEG = (-100.0, 400.0)

CTRL_DT = 0.02


def load_joint_offset_rad(joint_offset_path: Optional[str] = None) -> np.ndarray:
    """Load 6-axis FK-only joint offset (rad) from `joint_offset.json`."""
    path = resolve_config_file("joint_offset.json", explicit_path=joint_offset_path or "")
    if path and os.path.isfile(path):
        try:
            with open(path, encoding="utf-8") as stream:
                raw = json.load(stream)
            off = raw.get("joint_offset_rad") or raw.get("offsets_rad") or raw.get("joint_offset")
            if off is not None and len(off) == 6:
                arr = np.asarray(off, dtype=np.float64)
                if np.all(np.isfinite(arr)):
                    return arr
        except Exception:
            pass
    return np.zeros(6, dtype=np.float64)


# Module-level cached default for compatibility with legacy tools
JOINT_OFFSET = load_joint_offset_rad()


def _resolve_urdf_xml_or_path(
    *,
    urdf_path: Optional[str] = None,
    gripper_type: str = "soft_gripper",
    camera_mount: str = "gemini305_v3",
    custom_urdf: str = "",
) -> Tuple[Optional[str], Optional[str]]:
    """Return `(urdf_path, xml_string)` for `URDFKinematicsDynamics`."""
    if urdf_path:
        ap = os.path.abspath(os.path.expanduser(urdf_path))
        if not os.path.isfile(ap):
            raise FileNotFoundError(f"URDF not found: {ap}")
        return ap, None

    norm = str(gripper_type or "soft_gripper").strip().lower()
    if norm == "none" and not custom_urdf:
        # Compose bare-arm URDF XML (without gripper links) so gravity model matches hardware
        try:
            from rebot_description.urdf_builder import compose_robot_urdf

            xml = compose_robot_urdf(
                gripper_type="none",
                camera_mount="none",
                mesh_scheme="absolute",
                include_camera_inertial=False,
            )
            return None, xml
        except Exception:
            pass

    _, resolved = resolve_urdf_file(gripper_type=gripper_type, custom_urdf=custom_urdf)
    return resolved, None


class _ArmIO:
    """Isolated `ReBotRSMITController` wrapper (Single CAN Master on `can0`, 7 channels in deg)."""

    def __init__(
        self,
        rs_config_path: str = DEFAULT_RS_MIT_CONFIG_PATH,
        *,
        install_signal_handlers: bool = False,
        controller_factory=None,
    ) -> None:
        self.arm = ReBotRSMITController(
            config_path=rs_config_path,
            controller_factory=controller_factory,
        )
        self.ext_cfg = dict(self.arm.ext_cfg)
        self.ext_info = {
            "active": bool(self.ext_cfg.get("enable", True)),
            "phase": self.arm.EXT_PHASE if self.ext_cfg.get("enable", True) else None,
            "reason": "ok" if self.ext_cfg.get("enable", True) else "mit_ext.enable=false",
            "cfg": dict(self.ext_cfg),
        }
        self.arm.start(
            enable_esc=False,
            install_signal_handlers=install_signal_handlers,
        )
        self.arm.set_max_speeds(np.rad2deg(MAX_JOINT_SPEED).tolist() + [GRIPPER_SPEED_DEG_S])
        try:
            self.gripper_deg = float(self.arm.read_joint_angles()[6])
        except Exception:
            self.gripper_deg = 0.0

    def send_joint_positions_deg(self, q_deg_7) -> None:
        self.arm.set_joint_angles(q_deg_7)

    def send_joint_mit_targets_deg(self, q_deg_7, dq_deg_s_7) -> None:
        self.arm.set_joint_mit_targets(q_deg_7, dq_deg_s_7)

    def read_joint_positions_deg(self) -> np.ndarray:
        return np.array(self.arm.read_joint_angles()[:6], dtype=np.float64)

    def feedback_snapshot(self):
        try:
            return self.arm.get_feedback_snapshot()
        except Exception:
            return None

    def loop_stats(self):
        try:
            return self.arm.get_loop_stats()
        except Exception:
            return None

    def abort_return_to_zero(self) -> None:
        try:
            self.arm.abort_return_event.set()
        except Exception:
            pass

    def stop(self) -> None:
        """Drop-proof shutdown: smoothstep return-to-zero -> settle -> disable (NEVER return_to_zero=False)."""
        try:
            self.arm.stop(return_to_zero=True, wait=True)
        except Exception:
            pass


class RebotAdapter:
    """High-level B601-RS adapter (radians / meters / Nm, 6 arm joints + J7 gripper)."""

    def __init__(
        self,
        urdf_path: Optional[str] = None,
        joint_names: Sequence[str] = B601_RS_JOINT_NAMES,
        rs_config_path: Optional[str] = None,
        *,
        gripper_type: str = "soft_gripper",
        camera_type: str = "gemini305",
        camera_mount: str = "auto",
        custom_urdf: str = "",
        joint_offset_path: Optional[str] = None,
        install_signal_handlers: bool = False,
        controller_factory=None,
    ) -> None:
        # ── Step 1: Pre-flight config, URDF, limits & gravity validation BEFORE CAN ──
        self.joint_names = list(joint_names)
        self.motor_count = 6
        self.gripper_type = str(gripper_type or "soft_gripper")
        cam_profile = get_camera_profile(camera_type, allow_probe=False)
        self.camera_type = cam_profile.name
        mount_raw = str(camera_mount or "auto").strip()
        self.camera_mount = cam_profile.default_camera_mount if mount_raw.lower() in ("", "auto") else mount_raw

        resolved_rs_cfg = (
            resolve_config_file("rs_mit.yaml", explicit_path=rs_config_path or "")
            or DEFAULT_RS_MIT_CONFIG_PATH
        )
        _, ext_cfg = load_rs_mit_config(resolved_rs_cfg)

        self.joint_offset = load_joint_offset_rad(joint_offset_path)
        print(
            f"[RebotAdapter] 关节零位修正 (deg): "
            f"{np.rad2deg(self.joint_offset).round(2).tolist()}"
        )

        # Select wrist gravity payload by active camera type (0 when camera_mount='none')
        mount_active = self.camera_mount.strip().lower() not in ("", "none", "off", "false")
        if not mount_active:
            payload_m = 0.0
            payload_com = np.zeros(3, dtype=np.float64)
        elif self.camera_type == "gemini2":
            payload_m = float(cam_profile.payload_mass_kg)
            payload_com = np.asarray(cam_profile.payload_com_link6_m, dtype=np.float64)
        else:
            payload_m = float(ext_cfg.get("gravity_payload_mass_kg", cam_profile.payload_mass_kg))
            payload_com = np.asarray(
                ext_cfg.get("gravity_payload_com_link6_m", cam_profile.payload_com_link6_m),
                dtype=np.float64,
            )

        resolved_urdf_path, resolved_xml = _resolve_urdf_xml_or_path(
            urdf_path=urdf_path,
            gripper_type=self.gripper_type,
            camera_mount=self.camera_mount,
            custom_urdf=custom_urdf,
        )

        # Base kinematics/gravity model (no wrist payload) and full gravity model (with payload)
        self.kin = URDFKinematicsDynamics(
            resolved_urdf_path,
            self.joint_names,
            xml_string=resolved_xml,
            payload_mass_kg=0.0,
        )
        self._grav_kin = URDFKinematicsDynamics(
            resolved_urdf_path,
            self.joint_names,
            xml_string=resolved_xml,
            payload_mass_kg=payload_m,
            payload_com_last_link_m=payload_com,
        )

        self.q_min = self.kin.lower_limit + JOINT_LIMIT_MARGIN
        self.q_max = self.kin.upper_limit - JOINT_LIMIT_MARGIN
        if not np.all(self.q_min < self.q_max):
            raise ValueError(
                f"Invalid soft joint limits after margin: q_min={self.q_min}, q_max={self.q_max}"
            )

        print(
            f"[RebotAdapter] URDF 运动学/重力模型就绪 (gripper={self.gripper_type}, "
            f"camera_mount={self.camera_mount}, payload={payload_m:.3f}kg, "
            f"total_mass={self._grav_kin.total_mass_kg():.3f}kg)"
        )

        # ── Step 2: All offline checks passed -> NOW open CAN and enable motors ──
        self.io = _ArmIO(
            rs_config_path=resolved_rs_cfg,
            install_signal_handlers=install_signal_handlers,
            controller_factory=controller_factory,
        )

        q_now = self.get_current_pos()
        self._q_target = q_now.copy()
        self._last_cmd_time = time.time()
        self._max_joint_speed = MAX_JOINT_SPEED.copy()

        # Register thread-safe pure-NumPy static gravity callback for 200Hz MIT thread
        self.io.arm.set_gravity_torque_fn(self._gravity_torque_callback)

    def set_joint_speed_limits(self, limits_rad) -> np.ndarray:
        arr = np.asarray(limits_rad, dtype=np.float64)
        if arr.ndim == 0:
            arr = np.full(6, float(arr), dtype=np.float64)
        if arr.shape != (6,) or not np.all(np.isfinite(arr)) or np.any(arr <= 0.0):
            raise ValueError("分关节速度上限必须为 6 维有限正数向量")
        clamped = np.clip(arr, 0.1, HARD_MAX_JOINT_SPEED)
        self._max_joint_speed = clamped.copy()
        self.io.arm.set_max_speeds(np.rad2deg(self._max_joint_speed).tolist() + [GRIPPER_SPEED_DEG_S])
        return self._max_joint_speed.copy()

    # ── State reading ────────────────────────────────────────
    def get_current_pos(self) -> np.ndarray:
        return np.deg2rad(self.io.read_joint_positions_deg())

    def get_command_pos(self) -> np.ndarray:
        return np.deg2rad(np.array(self.io.arm.get_command_angles()[:6], dtype=np.float64))

    def mit_ext_info(self) -> dict:
        return dict(getattr(self.io, "ext_info", {"active": False}))

    def get_mit_loop_stats(self):
        return self.io.loop_stats()

    def get_mit_gains(self) -> tuple[np.ndarray, np.ndarray]:
        motors = self.io.arm.config.motors[:6]
        return (
            np.array([float(m.kp) for m in motors], dtype=np.float64),
            np.array([float(m.kd) for m in motors], dtype=np.float64),
        )

    def get_feedback_state(self, max_age_s: Optional[float] = None):
        snap = self.io.feedback_snapshot()
        if snap is None:
            return None
        if max_age_s is None:
            max_age_s = float(self.io.ext_cfg.get("feedback_max_age_s", 0.05))
        q = np.asarray(snap["q"][:6], dtype=np.float64)
        dq = np.asarray(snap["dq"][:6], dtype=np.float64)
        tau = np.asarray(snap["tau"][:6], dtype=np.float64)
        q_cmd = np.asarray(snap["cmd"][:6], dtype=np.float64)
        age_s = float(snap["age_s"])
        valid = bool(
            all(snap["valid"][:6])
            and np.all(np.isfinite(q))
            and np.all(np.isfinite(dq))
            and np.all(np.isfinite(tau))
            and 0.0 <= age_s <= max_age_s
        )
        return {
            "q": q,
            "dq": dq,
            "tau": tau,
            "q_cmd": q_cmd,
            "t_mos": np.asarray(snap["t_mos"], dtype=np.float64),
            "age_s": age_s,
            "age_ms": age_s * 1000.0,
            "seq": int(snap["seq"]),
            "valid": valid,
        }

    def get_current_pos_cached(self, max_age_s: Optional[float] = None) -> Optional[np.ndarray]:
        if not self.io.ext_cfg.get("feedback_trusted", False):
            return None
        state = self.get_feedback_state(max_age_s)
        if state is None or not state["valid"]:
            return None
        return state["q"].copy()

    def start_feedback_recording(self) -> None:
        self.io.arm.start_recording()

    def stop_feedback_recording(self) -> dict[str, np.ndarray]:
        rows = self.io.arm.stop_recording()
        if not rows:
            empty = np.zeros((0, 6))
            return {"t": np.zeros(0), "q_cmd": empty, "q": empty, "dq": empty, "tau": empty}
        t = np.array([r[0] for r in rows], dtype=np.float64)
        return {
            "t": t - t[0],
            "q_cmd": np.array([r[1][:6] for r in rows], dtype=np.float64),
            "q": np.array([r[2][:6] for r in rows], dtype=np.float64),
            "dq": np.array([r[3][:6] for r in rows], dtype=np.float64),
            "tau": np.array([r[4][:6] for r in rows], dtype=np.float64),
        }

    # ── Motion commands ──────────────────────────────────────
    def set_joint_targets_direct(self, q_rad, dq_rad=None) -> np.ndarray:
        q = np.asarray(q_rad, dtype=np.float64)
        if q.shape != (6,) or not np.all(np.isfinite(q)):
            raise ValueError("关节目标必须为 6 维有限向量")
        q_clipped = np.clip(q, self.q_min, self.q_max)
        self._q_target = q_clipped
        self._last_cmd_time = time.time()
        q_deg = np.rad2deg(self._q_target).tolist() + [self._gripper_keep_deg()]
        if dq_rad is None:
            self.io.send_joint_positions_deg(q_deg)
        else:
            dq = np.asarray(dq_rad, dtype=np.float64)
            if dq.shape != (6,) or not np.all(np.isfinite(dq)):
                raise ValueError("前馈速度必须为 6 维有限向量")
            dq = np.clip(dq, -HARD_MAX_JOINT_SPEED, HARD_MAX_JOINT_SPEED)
            hit_lo = (q <= self.q_min) & (dq < 0.0)
            hit_hi = (q >= self.q_max) & (dq > 0.0)
            dq = np.where(hit_lo | hit_hi, 0.0, dq)
            dq_deg_s = np.rad2deg(dq).tolist() + [0.0]
            self.io.send_joint_mit_targets_deg(q_deg, dq_deg_s)
        return self._q_target.copy()

    def override_joint_speed_limits(self, limits_rad) -> np.ndarray:
        arr = np.asarray(limits_rad, dtype=np.float64)
        if arr.shape != (6,) or not np.all(np.isfinite(arr)) or np.any(arr <= 0.0):
            raise ValueError("限速必须为 6 维有限正数向量")
        clamped = np.clip(arr, 0.01, HARD_MAX_JOINT_SPEED)
        self.io.arm.set_max_speeds(np.rad2deg(clamped).tolist() + [GRIPPER_SPEED_DEG_S])
        return clamped

    def restore_joint_speed_limits(self) -> None:
        self.io.arm.set_max_speeds(np.rad2deg(self._max_joint_speed).tolist() + [GRIPPER_SPEED_DEG_S])

    def joint_vel_cmd(self, dq_rad) -> None:
        now = time.time()
        dt = min(max(now - self._last_cmd_time, 1e-3), 3 * CTRL_DT)
        self._last_cmd_time = now

        dq_send = np.zeros(6, dtype=np.float64)
        if dq_rad is not None:
            dq = np.asarray(dq_rad, dtype=np.float64)
            lim = self._max_joint_speed
            ratios = np.abs(dq) / lim
            max_ratio = float(np.max(ratios)) if dq.size else 0.0
            if max_ratio > 1.0:
                dq = dq / max_ratio
            dq = np.clip(dq, -lim, lim)
            q_next = self._q_target + dq * dt
            hit_lo = (q_next <= self.q_min) & (dq < 0.0)
            hit_hi = (q_next >= self.q_max) & (dq > 0.0)
            dq_send = np.where(hit_lo | hit_hi, 0.0, dq)
            self._q_target = np.clip(q_next, self.q_min, self.q_max)

        q_deg = np.rad2deg(self._q_target).tolist() + [self._gripper_keep_deg()]
        dq_deg_s = np.rad2deg(dq_send).tolist() + [0.0]
        self.io.send_joint_mit_targets_deg(q_deg, dq_deg_s)

    def hold(self) -> None:
        self._q_target = self.get_command_pos().copy()
        self._last_cmd_time = time.time()
        q_deg = np.rad2deg(self._q_target).tolist() + [self._gripper_keep_deg()]
        self.io.send_joint_positions_deg(q_deg)

    def move_to_joints(
        self,
        q_rad,
        speed_deg_s: float = 20.0,
        wait: bool = True,
        timeout: float = 15.0,
    ) -> None:
        self._q_target = np.clip(np.asarray(q_rad, dtype=np.float64), self.q_min, self.q_max)
        self.io.arm.set_max_speeds([speed_deg_s] * 6 + [GRIPPER_SPEED_DEG_S])
        q_deg = np.rad2deg(self._q_target).tolist() + [self._gripper_keep_deg()]
        self.io.send_joint_positions_deg(q_deg)
        if wait:
            t0 = time.time()
            while time.time() - t0 < timeout:
                if np.max(np.abs(self.get_command_pos() - self._q_target)) < np.deg2rad(1.0):
                    q_act = self.get_current_pos_cached()
                    if q_act is None:
                        q_act = self.get_current_pos()
                    if np.max(np.abs(q_act - self._q_target)) < np.deg2rad(2.0):
                        break
                time.sleep(0.1)
        self.io.arm.set_max_speeds(np.rad2deg(self._max_joint_speed).tolist() + [GRIPPER_SPEED_DEG_S])
        self._last_cmd_time = time.time()

    def abort_return_to_zero(self) -> None:
        self.io.abort_return_to_zero()

    def stop(self) -> None:
        self.io.stop()

    def _gripper_keep_deg(self) -> float:
        return self.io.gripper_deg

    # ── J7 gripper control ───────────────────────────────────
    def set_gripper_deg(self, deg: float) -> None:
        lo, hi = GRIPPER_SOFT_LIMIT_DEG
        clipped = float(np.clip(deg, lo, hi))
        self.io.gripper_deg = clipped
        # 立即原子更新单 CAN 主机第 7 通道（不改动 J1~J6 目标/MIT 速度模式），
        # 确保 enable_follow:=false、暂停态、以及启动自动张开时夹爪均立即响应！
        self.io.arm.set_joint_angle(7, clipped)

    def get_gripper_deg(self) -> float:
        return float(self.io.gripper_deg)

    # ── Pure-NumPy kinematics & static gravity ───────────────
    def _apply_offset(self, q_rad) -> np.ndarray:
        return np.asarray(q_rad, dtype=np.float64) + self.joint_offset

    def fk_only(self, q_rad) -> Tuple[np.ndarray, np.ndarray]:
        return self.kin.fk(self._apply_offset(q_rad))

    def fk_and_jacobian(self, q_rad) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        return self.kin.fk_and_jacobian(self._apply_offset(q_rad))

    def forward_kinematics(self) -> dict[str, np.ndarray]:
        pos, rot = self.fk_only(self.get_current_pos())
        return {"position": pos, "rotation": rot}

    def gravity_torque(self, q_rad, include_payload: bool = False) -> np.ndarray:
        q_off = self._apply_offset(q_rad)
        if include_payload:
            return self._grav_kin.gravity_torque(q_off)
        return self.kin.gravity_torque(q_off)

    def _gravity_torque_callback(self, q_rad) -> list[float]:
        # Pure-NumPy URDFKinematicsDynamics is stateless and thread-safe for 200Hz MIT
        tau = self._grav_kin.gravity_torque(self._apply_offset(q_rad))
        return [float(x) for x in tau]

    def set_reach_radius(self, reach_r_m: float) -> None:
        self.io.arm.set_reach_radius(reach_r_m)

    def get_safety_status(self):
        try:
            return self.io.arm.get_safety_status()
        except Exception:
            return None

    def clear_safety_fault(self) -> None:
        self.io.arm.clear_safety_fault()
