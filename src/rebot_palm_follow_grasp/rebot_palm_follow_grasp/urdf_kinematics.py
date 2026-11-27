#!/usr/bin/env python3
"""Pure-NumPy URDF kinematics, geometric Jacobian, and exact static gravity engine.

Designed specifically for ROS2 Humble + Seeed reBot Arm B601-RS so that
`servo_node` and calibration tools never load Pinocchio/eigenpy/Boost inside
an `rclpy` process (avoiding ROS2 Humble NumPy/Boost ABI segfaults).

Mathematical parity with Pinocchio:
  - FK:       T_child = T_parent * T_origin * Rotation(axis, q)
  - Jacobian: LOCAL_WORLD_ALIGNED at last joint origin (link6 frame)
              Jv_i = z_world_i x (p_tcp - p_joint_i),  Jw_i = z_world_i
  - Gravity:  Exact generalized gravity torque g(q) = pin.computeGeneralizedGravity
              summed over every link inertial in the actuated chain AND all
              rigidly/zero-held descendant links (e.g. gripper_end, gripper_left,
              gripper_right) plus optional wrist camera payload mass/CoM on link6:
              tau_i = -z_world_i . sum_{k >= i} ((c_world_k - p_joint_i) x (m_k * g))
  - Thread-safety: 100% stateless after __init__; safe for concurrent 100Hz servo
              and 200Hz MIT gravity callback calls without locks.
"""

from __future__ import annotations

import os
import xml.etree.ElementTree as ET
from typing import Optional, Sequence, Tuple

import numpy as np

DEFAULT_GRAVITY = np.array([0.0, 0.0, -9.81], dtype=np.float64)


def _floats(text: Optional[str], count: int, default: Sequence[float]) -> np.ndarray:
    if text is None:
        return np.asarray(default, dtype=np.float64)
    values = np.fromstring(text, sep=" ", dtype=np.float64)
    if values.size != count or not np.all(np.isfinite(values)):
        raise ValueError(f"URDF numeric attribute must have {count} finite values, got: {text!r}")
    return values


def rpy_to_matrix(rpy: Sequence[float]) -> np.ndarray:
    """URDF fixed-axis XYZ roll-pitch-yaw: R = Rz(yaw) @ Ry(pitch) @ Rx(roll)."""
    roll, pitch, yaw = np.asarray(rpy, dtype=np.float64)
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=np.float64,
    )


def axis_angle_to_matrix(axis: np.ndarray, angle: float) -> np.ndarray:
    """Rodrigues rotation matrix around unit axis `axis` by `angle` (rad)."""
    x, y, z = float(axis[0]), float(axis[1]), float(axis[2])
    c = float(np.cos(angle))
    s = float(np.sin(angle))
    K = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + s * K + (1.0 - c) * (K @ K)


def make_transform(rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = rotation
    T[:3, 3] = translation
    return T


class URDFKinematics:
    """Pure-NumPy URDF serial-chain FK, LOCAL_WORLD_ALIGNED Jacobian, and static gravity g(q)."""

    def __init__(
        self,
        urdf_path: Optional[str],
        joint_names: Sequence[str],
        *,
        xml_string: Optional[str] = None,
        payload_mass_kg: float = 0.0,
        payload_com_last_link_m: Sequence[float] = (0.0, 0.0, 0.0),
        gravity: Sequence[float] = (0.0, 0.0, -9.81),
    ) -> None:
        self.joint_names = list(joint_names)
        if not self.joint_names:
            raise ValueError("joint_names cannot be empty")

        if xml_string is not None:
            self.urdf_path = "<xml_string>"
            root = ET.fromstring(xml_string)
        else:
            if not urdf_path:
                raise ValueError("Either urdf_path or xml_string must be provided")
            self.urdf_path = os.path.abspath(os.path.expanduser(urdf_path))
            if not os.path.isfile(self.urdf_path):
                raise FileNotFoundError(f"URDF not found: {self.urdf_path}")
            root = ET.parse(self.urdf_path).getroot()

        xml_links = {el.get("name"): el for el in root.findall("link") if el.get("name")}
        xml_joints_list = root.findall("joint")
        xml_joints = {j.get("name"): j for j in xml_joints_list if j.get("name")}
        if len(xml_joints) != len(xml_joints_list):
            raise ValueError("URDF contains duplicate or unnamed joints")

        self._origins: list[np.ndarray] = []
        self._origin_R: list[np.ndarray] = []
        self._origin_t: list[np.ndarray] = []
        self._axes: list[np.ndarray] = []
        self._child_links: list[str] = []
        lower: list[float] = []
        upper: list[float] = []
        parent_link: Optional[str] = None

        for name in self.joint_names:
            joint = xml_joints.get(name)
            if joint is None:
                raise ValueError(f"Joint {name!r} not found in URDF")
            if joint.get("type") not in ("revolute", "continuous"):
                raise ValueError(
                    f"Joint {name!r} has type {joint.get('type')!r}; expected revolute/continuous"
                )
            parent = joint.find("parent")
            child = joint.find("child")
            if parent is None or child is None:
                raise ValueError(f"Joint {name!r} missing parent/child link")
            if parent_link is not None and parent.get("link") != parent_link:
                raise ValueError(
                    f"Joint {name!r} parent={parent.get('link')!r} does not chain from {parent_link!r}"
                )

            origin = joint.find("origin")
            xyz = _floats(None if origin is None else origin.get("xyz"), 3, (0.0, 0.0, 0.0))
            rpy = _floats(None if origin is None else origin.get("rpy"), 3, (0.0, 0.0, 0.0))
            R_o = rpy_to_matrix(rpy)
            self._origin_R.append(R_o)
            self._origin_t.append(xyz)
            self._origins.append(make_transform(R_o, xyz))

            axis_el = joint.find("axis")
            axis = _floats(None if axis_el is None else axis_el.get("xyz"), 3, (1.0, 0.0, 0.0))
            norm = float(np.linalg.norm(axis))
            if norm < 1e-12:
                raise ValueError(f"Joint {name!r} has zero axis vector")
            self._axes.append(axis / norm)

            limit = joint.find("limit")
            if joint.get("type") == "continuous":
                lower.append(-np.inf)
                upper.append(np.inf)
            elif limit is None:
                raise ValueError(f"Revolute joint {name!r} missing <limit>")
            else:
                lo, hi = float(limit.get("lower")), float(limit.get("upper"))
                if not np.isfinite([lo, hi]).all() or lo >= hi:
                    raise ValueError(f"Invalid limits for {name!r}: [{lo}, {hi}]")
                lower.append(lo)
                upper.append(hi)

            child_name = child.get("link")
            if not child_name:
                raise ValueError(f"Joint {name!r} has empty child link name")
            self._child_links.append(child_name)
            parent_link = child_name

        self.lower_limit = np.asarray(lower, dtype=np.float64)
        self.upper_limit = np.asarray(upper, dtype=np.float64)
        self.gravity_vec = np.asarray(gravity, dtype=np.float64).reshape(3)

        # Build parent -> child joints adjacency to collect all descendant link inertials
        children_of: dict[str, list[ET.Element]] = {}
        for j in xml_joints_list:
            p_el = j.find("parent")
            if p_el is not None and p_el.get("link"):
                children_of.setdefault(p_el.get("link"), []).append(j)

        actuated_set = set(self.joint_names)
        # List of (actuated_joint_idx, mass_kg, com_in_joint_frame_3)
        self._inertial_bodies: list[Tuple[int, float, np.ndarray]] = []

        def _collect_subtree(link_name: str, chain_idx: int, T_rel: np.ndarray) -> None:
            link_el = xml_links.get(link_name)
            if link_el is not None:
                iner = link_el.find("inertial")
                if iner is not None:
                    mass_el = iner.find("mass")
                    mass = float(mass_el.get("value", "0.0")) if mass_el is not None else 0.0
                    if np.isfinite(mass) and mass > 1e-9:
                        orig = iner.find("origin")
                        c_xyz = _floats(
                            None if orig is None else orig.get("xyz"), 3, (0.0, 0.0, 0.0)
                        )
                        c_in_joint = T_rel[:3, 3] + T_rel[:3, :3] @ c_xyz
                        self._inertial_bodies.append((chain_idx, mass, c_in_joint))

            for child_j in children_of.get(link_name, ()):
                j_name = child_j.get("name")
                if j_name in actuated_set:
                    continue
                c_el = child_j.find("child")
                if c_el is None or not c_el.get("link"):
                    continue
                orig = child_j.find("origin")
                j_xyz = _floats(None if orig is None else orig.get("xyz"), 3, (0.0, 0.0, 0.0))
                j_rpy = _floats(None if orig is None else orig.get("rpy"), 3, (0.0, 0.0, 0.0))
                T_child = T_rel @ make_transform(rpy_to_matrix(j_rpy), j_xyz)
                _collect_subtree(c_el.get("link"), chain_idx, T_child)

        for idx, child_link in enumerate(self._child_links):
            _collect_subtree(child_link, idx, np.eye(4, dtype=np.float64))

        # Optional wrist payload (e.g. 0.095 kg Gemini 305 + 相机壳3.0 on link6)
        self.payload_mass_kg = float(payload_mass_kg)
        self.payload_com_last_link_m = np.asarray(payload_com_last_link_m, dtype=np.float64).reshape(3)
        if np.isfinite(self.payload_mass_kg) and self.payload_mass_kg > 1e-9:
            self._inertial_bodies.append(
                (len(self.joint_names) - 1, self.payload_mass_kg, self.payload_com_last_link_m.copy())
            )

    @property
    def n_joints(self) -> int:
        return len(self.joint_names)

    def _validate_q(self, q: Sequence[float]) -> np.ndarray:
        arr = np.asarray(q, dtype=np.float64)
        if arr.shape != (self.n_joints,) or not np.all(np.isfinite(arr)):
            raise ValueError(f"q must be a finite {self.n_joints}-vector, got shape={arr.shape}")
        return arr

    def _forward_frames(self, q: np.ndarray) -> Tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
        """Forward pass computing each actuated joint's world `(p_i, R_i)` and rotation axis `z_i`."""
        p_cur = np.zeros(3, dtype=np.float64)
        R_cur = np.eye(3, dtype=np.float64)
        p_list: list[np.ndarray] = []
        R_list: list[np.ndarray] = []
        z_list: list[np.ndarray] = []
        for i in range(self.n_joints):
            p_cur = p_cur + R_cur @ self._origin_t[i]
            R_joint0 = R_cur @ self._origin_R[i]
            z_w = R_joint0 @ self._axes[i]
            R_cur = R_joint0 @ axis_angle_to_matrix(self._axes[i], float(q[i]))
            p_list.append(p_cur)
            R_list.append(R_cur)
            z_list.append(z_w)
        return p_list, R_list, z_list

    def fk(self, q: Sequence[float]) -> Tuple[np.ndarray, np.ndarray]:
        """Compute end-link (last joint frame) `(pos_3, rot_3x3)` in base_link frame."""
        q_arr = self._validate_q(q)
        p_list, R_list, _ = self._forward_frames(q_arr)
        return p_list[-1].copy(), R_list[-1].copy()

    def fk_and_jacobian(self, q: Sequence[float]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute `(pos_3, rot_3x3, J_6xN)` where J is LOCAL_WORLD_ALIGNED at the last joint."""
        q_arr = self._validate_q(q)
        p_list, R_list, z_list = self._forward_frames(q_arr)
        p_end = p_list[-1]
        R_end = R_list[-1]
        J = np.zeros((6, self.n_joints), dtype=np.float64)
        for i in range(self.n_joints):
            J[:3, i] = np.cross(z_list[i], p_end - p_list[i])
            J[3:, i] = z_list[i]
        return p_end.copy(), R_end.copy(), J

    def gravity_torque(self, q: Sequence[float]) -> np.ndarray:
        """Compute exact generalized static gravity compensation torque g(q) (Nm)."""
        q_arr = self._validate_q(q)
        p_list, R_list, z_list = self._forward_frames(q_arr)
        g_vec = self.gravity_vec
        tau = np.zeros(self.n_joints, dtype=np.float64)
        for link_idx, mass, com_local in self._inertial_bodies:
            c_w = p_list[link_idx] + R_list[link_idx] @ com_local
            f_g = mass * g_vec
            for i in range(link_idx + 1):
                # Torque needed to oppose gravity: tau_i = -z_i . ((c_w - p_i) x m*g)
                tau[i] -= float(np.dot(z_list[i], np.cross(c_w - p_list[i], f_g)))
        return tau

    def total_mass_kg(self) -> float:
        """Return total modeled moving mass (links + gripper + wrist payload)."""
        return float(sum(m for _, m, _ in self._inertial_bodies))


# Alias for clarity in v14+ code
URDFKinematicsDynamics = URDFKinematics
