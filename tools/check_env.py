#!/usr/bin/env python3
"""ROS2 Humble + B601-RS + Orbbec Gemini 305 environment and asset self-check."""

from __future__ import annotations

import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _sub in ("src/rebot_palm_follow_grasp", "src/rebot_description"):
    _p = os.path.join(ROOT, _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _check_import(mod_name: str, label: str, required: bool = True) -> bool:
    try:
        __import__(mod_name)
        print(f"  [OK]   {label} ({mod_name})")
        return True
    except Exception as exc:
        tag = "[FAIL]" if required else "[WARN]"
        print(f"  {tag} {label} ({mod_name}): {exc}")
        return not required


def main() -> int:
    print("=" * 68)
    print("reBot Arm B601-RS + Orbbec Gemini 305 (ROS2 Humble) 环境与资产自检")
    print("=" * 68)
    print(f"Python: {sys.version.split()[0]} ({sys.executable})")

    ok = True
    print("\n1. 核心 Python / ROS2 依赖:")
    for mod, label, req in [
        ("rclpy", "ROS2 Humble rclpy", True),
        ("numpy", "NumPy", True),
        ("yaml", "PyYAML", True),
        ("cv2", "OpenCV", True),
        ("mediapipe", "MediaPipe", True),
        ("scipy", "SciPy (标定优化)", True),
        ("pyorbbecsdk", "Orbbec SDK v2 (Gemini 305)", False),
        ("motorbridge", "RobStride motorbridge (SocketCAN)", False),
        ("rebot_interfaces.msg", "rebot_interfaces 消息包", False),
        ("rebot_description", "rebot_description URDF 包", True),
        ("rebot_palm_follow_grasp", "rebot_palm_follow_grasp 主包", True),
    ]:
        ok &= _check_import(mod, label, req)

    print("\n2. 内置资产与标定文件:")
    cfg_dir = os.path.join(ROOT, "src", "rebot_palm_follow_grasp", "config")
    desc_dir = os.path.join(ROOT, "src", "rebot_description")
    for rel in [
        os.path.join(desc_dir, "urdf", "ReBot_Arm_RS.urdf"),
        os.path.join(desc_dir, "urdf", "ReBot_Arm_RS_soft_gripper.urdf"),
        os.path.join(desc_dir, "meshes", "visual", "gemini305_mount_v3.stl"),
        os.path.join(cfg_dir, "v14.yaml"),
        os.path.join(cfg_dir, "rs_mit.yaml"),
        os.path.join(cfg_dir, "grasp.yaml"),
        os.path.join(cfg_dir, "ros2_params.yaml"),
        os.path.join(cfg_dir, "hand_eye_calibration.json"),
        os.path.join(cfg_dir, "hand_eye_calibration_gemini2.json"),
        os.path.join(cfg_dir, "home_pose.json"),
        os.path.join(cfg_dir, "joint_offset.json"),
        os.path.join(cfg_dir, "hand_landmarker.task"),
    ]:
        exists = os.path.isfile(rel)
        print(f"  [{'OK' if exists else 'FAIL'}] {os.path.relpath(rel, ROOT)}")
        ok &= exists

    he_path = os.path.join(cfg_dir, "hand_eye_calibration.json")
    if os.path.isfile(he_path):
        raw = json.loads(open(he_path, encoding="utf-8").read())
        cal = raw.get("calibrated", True)
        spread = raw.get("residual_spread_cm", "N/A")
        ts = raw.get("timestamp", "N/A")
        print(f"  [INFO] 手眼标定状态: calibrated={cal}, residual_spread_cm={spread}, timestamp={ts}")

    print("\n3. 模块化 URDF 组合与纯 NumPy 运动学/静重力校验:")
    try:
        from rebot_description import compose_robot_urdf
        from rebot_palm_follow_grasp.urdf_kinematics import URDFKinematicsDynamics
        from rebot_palm_follow_grasp.rebot_adapter import B601_RS_JOINT_NAMES
        import numpy as np

        for g in ("soft_gripper", "rigid", "none"):
            for c in ("gemini305_v3", "gemini2", "none"):
                xml = compose_robot_urdf(gripper_type=g, camera_mount=c, mesh_scheme="package")
                payload = 0.0 if c == "none" else (0.320 if c == "gemini2" else 0.095)
                kin = URDFKinematicsDynamics(
                    None,
                    B601_RS_JOINT_NAMES,
                    xml_string=xml,
                    payload_mass_kg=payload,
                    payload_com_last_link_m=(0.056, -0.011, 0.095) if c == "gemini2" else (0.063, -0.010, 0.079),
                )
                tau = kin.gravity_torque(np.array([0.0, 0.8, 0.8, 0.0, 0.0, 0.0]))
                assert np.all(np.isfinite(tau))
        print("  [OK]   全部 9 组 (gripper_type × camera_mount) URDF 与纯 NumPy FK/J/重力均通过")
    except Exception as exc:
        print(f"  [FAIL] URDF/运动学校验失败: {exc}")
        ok = False

    print("\n4. SocketCAN can0 状态:")
    res = subprocess.run(["ip", "link", "show", "can0"], capture_output=True, text=True)
    if res.returncode == 0:
        first_line = res.stdout.splitlines()[0] if res.stdout else ""
        print(f"  [OK]   {first_line}")
    else:
        print("  [WARN] can0 未检测到（离线 sim:=true 不受影响；真机前请运行 sudo ./tools/install_udev.sh）")

    print("\n" + ("=" * 68))
    print("自检结果:", "全部通过 ✓" if ok else "存在失败项 ✗")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
