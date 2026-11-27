"""Unit tests for modular URDF builder and pure-NumPy FK/Jacobian/Gravity engine."""

from __future__ import annotations

import json
import os
import subprocess
import sys

import numpy as np
import pytest

from rebot_description import compose_robot_urdf, resolve_base_urdf_path
from rebot_palm_follow_grasp.rebot_adapter import B601_RS_JOINT_NAMES
from rebot_palm_follow_grasp.urdf_kinematics import URDFKinematicsDynamics


@pytest.mark.parametrize("gripper_type", ["soft_gripper", "rigid", "standard", "none"])
@pytest.mark.parametrize("camera_mount", ["gemini305_v3", "gemini2", "none"])
def test_modular_urdf_combinations_valid_and_loadable(gripper_type: str, camera_mount: str):
    xml = compose_robot_urdf(
        gripper_type=gripper_type,
        camera_mount=camera_mount,
        mesh_scheme="package",
    )
    assert "<robot" in xml
    if camera_mount == "gemini305_v3":
        assert "camera_color_optical_frame" in xml
        assert "gemini305_mount_v3.stl" in xml
    elif camera_mount == "gemini2":
        assert "camera_color_optical_frame" in xml
        assert "gemini2_housing" in xml
    else:
        assert "camera_color_optical_frame" not in xml

    if gripper_type == "none":
        assert "gripper_end" not in xml
    elif gripper_type == "soft_gripper":
        assert "soft_gripper_finger.STL" in xml
    else:
        assert "pla_left.STL" in xml

    kin = URDFKinematicsDynamics(
        None,
        B601_RS_JOINT_NAMES,
        xml_string=xml,
        payload_mass_kg=0.095 if camera_mount != "none" else 0.0,
        payload_com_last_link_m=(0.063, -0.010, 0.079),
    )
    q = np.array([-0.4, 0.6, 0.8, 0.2, -0.3, 0.5], dtype=np.float64)
    p, R, J = kin.fk_and_jacobian(q)
    g = kin.gravity_torque(q)
    assert p.shape == (3,) and np.all(np.isfinite(p))
    assert R.shape == (3, 3) and np.allclose(R @ R.T, np.eye(3), atol=1e-12)
    assert J.shape == (6, 6) and np.all(np.isfinite(J))
    assert g.shape == (6,) and np.all(np.isfinite(g))


@pytest.mark.parametrize("gripper_type", ["soft_gripper", "rigid"])
def test_jacobian_and_gravity_match_finite_differences(gripper_type: str):
    _, urdf_path = resolve_base_urdf_path(gripper_type=gripper_type)
    kin = URDFKinematicsDynamics(
        urdf_path,
        B601_RS_JOINT_NAMES,
        payload_mass_kg=0.095,
        payload_com_last_link_m=(0.063, -0.010, 0.079),
    )
    q = np.array([-0.35, 0.72, 0.91, -0.25, 0.40, -0.60], dtype=np.float64)
    p0, R0, J = kin.fk_and_jacobian(q)
    eps = 1e-6

    # Verify linear & angular Jacobian columns via central finite differences
    J_fd = np.zeros((6, 6), dtype=np.float64)
    for i in range(6):
        dq = np.zeros(6)
        dq[i] = eps
        p_plus, R_plus = kin.fk(q + dq)
        p_minus, R_minus = kin.fk(q - dq)
        J_fd[:3, i] = (p_plus - p_minus) / (2.0 * eps)
        dR = (R_plus - R_minus) / (2.0 * eps)
        skew = dR @ R0.T
        J_fd[3:, i] = np.array([skew[2, 1], skew[0, 2], skew[1, 0]])
    assert np.max(np.abs(J - J_fd)) < 1e-6

    # Verify g(q) = dU/dq via central finite differences on gravitational potential energy U(q)
    def potential_energy(qv: np.ndarray) -> float:
        p_list, R_list, _ = kin._forward_frames(qv)
        u = 0.0
        for link_idx, mass, com_local in kin._inertial_bodies:
            c_w = p_list[link_idx] + R_list[link_idx] @ com_local
            u -= float(mass * np.dot(kin.gravity_vec, c_w))
        return u

    g_analytic = kin.gravity_torque(q)
    g_fd = np.zeros(6, dtype=np.float64)
    for i in range(6):
        dq = np.zeros(6)
        dq[i] = eps
        g_fd[i] = (potential_energy(q + dq) - potential_energy(q - dq)) / (2.0 * eps)
    assert np.max(np.abs(g_analytic - g_fd)) < 1e-6


def test_pinocchio_machine_precision_parity_if_installed():
    """Run Pinocchio parity check in a clean non-ROS subprocess (avoids ROS2 ABI collision)."""
    _, urdf_path = resolve_base_urdf_path(gripper_type="soft_gripper")
    env = dict(os.environ)
    for var in ("PYTHONPATH", "LD_LIBRARY_PATH"):
        if var in env:
            parts = [p for p in env[var].split(":") if p and "/opt/ros" not in p]
            env[var] = ":".join(parts)

    probe = (
        "import json, numpy as np, pinocchio as pin\n"
        f"m = pin.buildModelFromUrdf({urdf_path!r})\n"
        "jid = m.getJointId('joint6')\n"
        "m.appendBodyToJoint(jid, pin.Inertia(0.095, np.array([0.063, -0.010, 0.079]), np.zeros((3,3))), pin.SE3.Identity())\n"
        "d = m.createData()\n"
        "names = ['joint1','joint2','joint3','joint4','joint5','joint6']\n"
        "iq = [m.joints[m.getJointId(n)].idx_q for n in names]\n"
        "iv = [m.joints[m.getJointId(n)].idx_v for n in names]\n"
        "q = np.array([-0.4, 0.7, 0.9, -0.2, 0.3, -0.5])\n"
        "qf = np.zeros(m.nq)\n"
        "for i, k in enumerate(iq): qf[k] = q[i]\n"
        "pin.forwardKinematics(m, d, qf); pin.computeJointJacobians(m, d, qf)\n"
        "J = pin.getJointJacobian(m, d, jid, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)[:, iv]\n"
        "g = pin.computeGeneralizedGravity(m, d, qf)[iv]\n"
        "print(json.dumps({'p': d.oMi[jid].translation.tolist(), 'J': J.tolist(), 'g': g.tolist()}))\n"
    )
    proc = subprocess.run(["/usr/bin/python3", "-c", probe], env=env, capture_output=True, text=True)
    if proc.returncode != 0:
        pytest.skip("Pinocchio not available in clean non-ROS python; finite-diff tests cover parity")

    ref = json.loads(proc.stdout.strip())
    kin = URDFKinematicsDynamics(
        urdf_path,
        B601_RS_JOINT_NAMES,
        payload_mass_kg=0.095,
        payload_com_last_link_m=(0.063, -0.010, 0.079),
    )
    q = np.array([-0.4, 0.7, 0.9, -0.2, 0.3, -0.5])
    p, _, J = kin.fk_and_jacobian(q)
    g = kin.gravity_torque(q)
    assert np.max(np.abs(p - np.array(ref["p"]))) < 1e-12
    assert np.max(np.abs(J - np.array(ref["J"]))) < 1e-12
    assert np.max(np.abs(g - np.array(ref["g"]))) < 1e-12
