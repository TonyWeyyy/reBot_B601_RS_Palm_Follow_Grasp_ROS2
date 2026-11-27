#!/usr/bin/env python3
"""Modular URDF composer for Seeed reBot Arm B601-RS.

Supports independent runtime selection of:
  - gripper_type: "soft_gripper" | "rigid" ("standard") | "none"
  - camera_mount: "gemini305_v3" | "none" | <path to custom .stl/.dae mesh>
  - custom_urdf : optional path to an external URDF file (overrides base)

Produces valid URDF XML without requiring external `xacro`, with either
`package://rebot_description/meshes/...` URIs (for ROS2 robot_state_publisher / RViz2)
or resolved absolute paths (for local parsers / MuJoCo).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import xml.etree.ElementTree as ET
from typing import Optional, Sequence

import numpy as np

GRIPPER_TYPES = ("soft_gripper", "rigid", "standard", "none")
CAMERA_MOUNTS = ("gemini305_v3", "gemini2", "none")

# Nominal 0-degree forward-facing hand-eye transform (link6 -> camera_color_optical_frame)
DEFAULT_T_TCP_CAM = np.array(
    [
        [0.0, -1.0, 0.0, 0.055],
        [1.0, 0.0, 0.0, 0.000],
        [0.0, 0.0, 1.0, 0.075],
        [0.0, 0.0, 0.0, 1.000],
    ],
    dtype=np.float64,
)

_GRIPPER_LINKS = {"gripper_end", "gripper_left", "gripper_right"}


def get_description_share_dir() -> str:
    """Resolve `rebot_description` share directory (ament share > source tree)."""
    env_dir = os.environ.get("REBOT_DESCRIPTION_DIR")
    if env_dir and os.path.isdir(env_dir):
        return os.path.abspath(env_dir)

    try:
        from ament_index_python.packages import get_package_share_directory

        share = get_package_share_directory("rebot_description")
        if os.path.isdir(os.path.join(share, "urdf")):
            return os.path.abspath(share)
    except Exception:
        pass

    here = os.path.dirname(os.path.abspath(__file__))
    for candidate in (
        os.path.abspath(os.path.join(here, "..")),
        os.path.abspath(os.path.join(here, "..", "..", "rebot_description")),
    ):
        if os.path.isdir(os.path.join(candidate, "urdf")):
            return candidate
    raise FileNotFoundError("Cannot locate rebot_description urdf/ directory")


def normalize_gripper_type(gripper_type: str) -> str:
    """Normalize gripper alias (`standard` -> `rigid`)."""
    val = str(gripper_type or "soft_gripper").strip().lower()
    if val == "standard":
        return "rigid"
    if val not in ("soft_gripper", "rigid", "none"):
        raise ValueError(
            f"Unsupported gripper_type={gripper_type!r}; expected one of {GRIPPER_TYPES}"
        )
    return val


def resolve_base_urdf_path(
    gripper_type: str = "soft_gripper",
    custom_urdf: str = "",
) -> tuple[str, str]:
    """Return `(normalized_variant, urdf_abs_path)`."""
    if custom_urdf:
        ap = os.path.abspath(os.path.expanduser(custom_urdf))
        if not os.path.isfile(ap):
            raise FileNotFoundError(f"Custom URDF not found: {ap}")
        return "custom", ap

    norm = normalize_gripper_type(gripper_type)
    share = get_description_share_dir()
    if norm == "soft_gripper":
        path = os.path.join(share, "urdf", "ReBot_Arm_RS_soft_gripper.urdf")
    else:
        path = os.path.join(share, "urdf", "ReBot_Arm_RS.urdf")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Base URDF not found: {path}")
    return norm, path


def _rotmat_to_rpy(R: np.ndarray) -> tuple[float, float, float]:
    """Convert 3x3 rotation matrix to URDF fixed-axis XYZ (roll, pitch, yaw)."""
    R = np.asarray(R, dtype=np.float64)
    sy = -float(np.clip(R[2, 0], -1.0, 1.0))
    pitch = math.asin(sy)
    if abs(math.cos(pitch)) > 1e-6:
        roll = math.atan2(float(R[2, 1]), float(R[2, 2]))
        yaw = math.atan2(float(R[1, 0]), float(R[0, 0]))
    else:
        roll = math.atan2(-float(R[1, 2]), float(R[1, 1]))
        yaw = 0.0
    return roll, pitch, yaw


def _load_hand_eye_matrix(
    T_tcp_camera: Optional[np.ndarray] = None,
    hand_eye_path: str = "",
) -> np.ndarray:
    if T_tcp_camera is not None:
        T = np.asarray(T_tcp_camera, dtype=np.float64)
        if T.shape == (4, 4) and np.all(np.isfinite(T)):
            return T
    if hand_eye_path and os.path.isfile(hand_eye_path):
        try:
            with open(hand_eye_path, "r", encoding="utf-8") as stream:
                raw = json.load(stream)
            T = np.asarray(raw["T_tcp_camera"], dtype=np.float64)
            if T.shape == (4, 4) and np.all(np.isfinite(T)):
                return T
        except Exception:
            pass
    return DEFAULT_T_TCP_CAM.copy()


def _mesh_uri(rel_mesh_path: str, share_dir: str, mesh_scheme: str) -> str:
    rel = rel_mesh_path.replace("\\", "/")
    if rel.startswith("../meshes/"):
        sub = rel[len("../meshes/") :]
    elif rel.startswith("meshes/"):
        sub = rel[len("meshes/") :]
    elif rel.startswith("package://") or os.path.isabs(rel):
        return rel
    else:
        sub = rel

    if mesh_scheme == "package":
        return f"package://rebot_description/meshes/{sub}"
    return os.path.abspath(os.path.join(share_dir, "meshes", sub))


def _ensure_material(root: ET.Element, name: str, rgba: str) -> None:
    for mat in root.findall("material"):
        if mat.get("name") == name:
            return
    mat = ET.Element("material", name=name)
    ET.SubElement(mat, "color", rgba=rgba)
    root.insert(0, mat)


def _strip_gripper(root: ET.Element) -> None:
    """Remove gripper links and joints for bare-flange (`gripper_type='none'`) mode."""
    for link in list(root.findall("link")):
        if link.get("name") in _GRIPPER_LINKS:
            root.remove(link)
    for joint in list(root.findall("joint")):
        parent = joint.find("parent")
        child = joint.find("child")
        p_name = parent.get("link") if parent is not None else ""
        c_name = child.get("link") if child is not None else ""
        if p_name in _GRIPPER_LINKS or c_name in _GRIPPER_LINKS:
            root.remove(joint)


def _attach_camera_mount(
    root: ET.Element,
    *,
    camera_mount: str,
    share_dir: str,
    mesh_scheme: str,
    T_tcp_camera: np.ndarray,
    include_camera_inertial: bool = False,
    camera_payload_mass_kg: float = 0.095,
) -> None:
    mount = str(camera_mount or "none").strip()
    if mount.lower() in ("", "none", "off", "false"):
        return

    # Verify parent link6 exists
    if not any(el.get("name") == "link6" for el in root.findall("link")):
        return

    _ensure_material(root, "rs_cam_mount_black", "0.14 0.16 0.18 1.0")
    _ensure_material(root, "rs_gemini305_body", "0.10 0.11 0.13 1.0")
    _ensure_material(root, "rs_gemini305_lens", "0.02 0.04 0.08 1.0")

    xyz = T_tcp_camera[:3, 3]
    rpy = _rotmat_to_rpy(T_tcp_camera[:3, :3])
    xyz_str = f"{xyz[0]:.6f} {xyz[1]:.6f} {xyz[2]:.6f}"
    rpy_str = f"{rpy[0]:.6f} {rpy[1]:.6f} {rpy[2]:.6f}"

    cam_link = ET.SubElement(root, "link", name="camera_color_optical_frame")
    if include_camera_inertial and camera_payload_mass_kg > 1e-6:
        iner = ET.SubElement(cam_link, "inertial")
        ET.SubElement(iner, "origin", xyz="0 0 0", rpy="0 0 0")
        ET.SubElement(iner, "mass", value=f"{camera_payload_mass_kg:.5f}")
        ET.SubElement(
            iner,
            "inertia",
            ixx="2e-5",
            ixy="0",
            ixz="0",
            iyy="2e-5",
            iyz="0",
            izz="2e-5",
        )

    if mount.lower() == "gemini305_v3":
        bracket_uri = _mesh_uri("visual/gemini305_mount_v3.stl", share_dir, mesh_scheme)
        # 3D-printed bracket (相机壳3.0.3MF): rotated 180 deg around Z, z=-0.025m
        vis_bracket = ET.SubElement(cam_link, "visual", name="gemini305_mount_v3")
        ET.SubElement(vis_bracket, "origin", xyz="0 0 -0.025", rpy="0 0 3.14159265")
        geom_b = ET.SubElement(vis_bracket, "geometry")
        ET.SubElement(geom_b, "mesh", filename=bracket_uri)
        ET.SubElement(vis_bracket, "material", name="rs_cam_mount_black")

        # Compact Orbbec Gemini 305 body (42 x 42 x 23 mm)
        vis_body = ET.SubElement(cam_link, "visual", name="gemini305_body")
        ET.SubElement(vis_body, "origin", xyz="0 0 -0.0115", rpy="0 0 0")
        geom_c = ET.SubElement(vis_body, "geometry")
        ET.SubElement(geom_c, "box", size="0.042 0.042 0.023")
        ET.SubElement(vis_body, "material", name="rs_gemini305_body")

        # Stereo lenses (18mm baseline along camera X)
        for idx, lx in enumerate((-0.009, 0.009)):
            vis_lens = ET.SubElement(cam_link, "visual", name=f"gemini305_lens_{idx}")
            ET.SubElement(vis_lens, "origin", xyz=f"{lx:.4f} 0 0.0005", rpy="0 0 0")
            geom_l = ET.SubElement(vis_lens, "geometry")
            ET.SubElement(geom_l, "cylinder", radius="0.004", length="0.002")
            ET.SubElement(vis_lens, "material", name="rs_gemini305_lens")
    elif mount.lower() == "gemini2":
        # Orbbec Gemini 2 aluminum housing (90 x 25 x 25 mm) + front glass visor + lenses
        vis_housing = ET.SubElement(cam_link, "visual", name="gemini2_housing")
        ET.SubElement(vis_housing, "origin", xyz="0 0 -0.014", rpy="0 0 0")
        geom_h = ET.SubElement(vis_housing, "geometry")
        ET.SubElement(geom_h, "box", size="0.090 0.025 0.025")
        ET.SubElement(vis_housing, "material", name="rs_gemini305_body")

        vis_visor = ET.SubElement(cam_link, "visual", name="gemini2_visor")
        ET.SubElement(vis_visor, "origin", xyz="0 0 -0.001", rpy="0 0 0")
        geom_v = ET.SubElement(vis_visor, "geometry")
        ET.SubElement(geom_v, "box", size="0.084 0.020 0.004")
        ET.SubElement(vis_visor, "material", name="rs_gemini305_lens")

        for idx, lx in enumerate((-0.025, 0.0, 0.025)):
            vis_lens = ET.SubElement(cam_link, "visual", name=f"gemini2_lens_{idx}")
            ET.SubElement(vis_lens, "origin", xyz=f"{lx:.4f} 0 0.0015", rpy="0 0 0")
            geom_l = ET.SubElement(vis_lens, "geometry")
            ET.SubElement(geom_l, "cylinder", radius="0.0045", length="0.002")
            ET.SubElement(vis_lens, "material", name="rs_cam_mount_black")
    else:
        # Custom STL/DAE mesh mount path
        custom_mesh = os.path.abspath(os.path.expanduser(mount))
        if not os.path.isfile(custom_mesh):
            raise FileNotFoundError(
                f"Unknown camera_mount={mount!r} (expected one of {CAMERA_MOUNTS} or an existing mesh path)"
            )
        mesh_uri = f"file://{custom_mesh}" if mesh_scheme == "package" else custom_mesh
        vis_custom = ET.SubElement(cam_link, "visual", name="custom_camera_mount")
        ET.SubElement(vis_custom, "origin", xyz="0 0 0", rpy="0 0 0")
        geom_m = ET.SubElement(vis_custom, "geometry")
        ET.SubElement(geom_m, "mesh", filename=mesh_uri)
        ET.SubElement(vis_custom, "material", name="rs_cam_mount_black")

    joint = ET.SubElement(root, "joint", name="link6_to_camera_mount", type="fixed")
    ET.SubElement(joint, "origin", xyz=xyz_str, rpy=rpy_str)
    ET.SubElement(joint, "parent", link="link6")
    ET.SubElement(joint, "child", link="camera_color_optical_frame")


def compose_robot_urdf(
    *,
    gripper_type: str = "soft_gripper",
    camera_mount: str = "gemini305_v3",
    custom_urdf: str = "",
    mesh_scheme: str = "package",
    T_tcp_camera: Optional[np.ndarray] = None,
    hand_eye_path: str = "",
    include_camera_inertial: bool = False,
    camera_payload_mass_kg: float = 0.095,
) -> str:
    """Compose complete B601-RS URDF XML with selectable gripper & camera mount.

    Note: `include_camera_inertial` defaults to `False` so dynamics/gravity models
    that add `gravity_payload_mass_kg` from `rs_mit.yaml` never double-count the camera.
    """
    share_dir = get_description_share_dir()
    variant, base_urdf_path = resolve_base_urdf_path(
        gripper_type=gripper_type,
        custom_urdf=custom_urdf,
    )
    tree = ET.parse(base_urdf_path)
    root = tree.getroot()

    if variant == "none":
        _strip_gripper(root)

    # Rewrite mesh filenames cleanly to package:// or absolute filesystem paths
    for mesh_el in root.iter("mesh"):
        fn = mesh_el.get("filename")
        if fn:
            mesh_el.set("filename", _mesh_uri(fn, share_dir, mesh_scheme))

    # Attach selectable camera mount unless using a self-contained custom URDF with camera_mount='none'
    T_cam = _load_hand_eye_matrix(T_tcp_camera=T_tcp_camera, hand_eye_path=hand_eye_path)
    _attach_camera_mount(
        root,
        camera_mount=camera_mount,
        share_dir=share_dir,
        mesh_scheme=mesh_scheme,
        T_tcp_camera=T_cam,
        include_camera_inertial=include_camera_inertial,
        camera_payload_mass_kg=camera_payload_mass_kg,
    )

    xml_str = ET.tostring(root, encoding="unicode")
    # Clean any stray CR characters
    xml_str = re.sub(r"\r\n?", "\n", xml_str)
    return '<?xml version="1.0" encoding="utf-8"?>\n' + xml_str


def cli_main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Compose modular B601-RS URDF XML")
    parser.add_argument("--gripper-type", default="soft_gripper", choices=GRIPPER_TYPES)
    parser.add_argument("--camera-mount", default="gemini305_v3")
    parser.add_argument("--custom-urdf", default="")
    parser.add_argument("--hand-eye", default="")
    parser.add_argument("--mesh-scheme", default="package", choices=("package", "absolute"))
    parser.add_argument("--output", default="", help="Optional output file path (stdout if empty)")
    args = parser.parse_args(argv)

    xml_str = compose_robot_urdf(
        gripper_type=args.gripper_type,
        camera_mount=args.camera_mount,
        custom_urdf=args.custom_urdf,
        mesh_scheme=args.mesh_scheme,
        hand_eye_path=args.hand_eye,
    )
    if args.output:
        with open(args.output, "w", encoding="utf-8") as stream:
            stream.write(xml_str)
    else:
        sys.stdout.write(xml_str)
    return 0


if __name__ == "__main__":
    raise SystemExit(cli_main())
