"""一键启动：v15 MuJoCo Studio <-> reBot Arm B601-RS 双向数字孪生遥操作（ROS2 Humble）

配合独立 3D 窗口使用：
  终端 1（Python 3.12 .venv_mujoco）：
      ./tools/launch_mujoco_twin.sh --native
  终端 2（ROS2 Humble Python 3.10）：
      ros2 launch rebot_palm_follow_grasp mujoco_teleop.launch.py sim:=true
      # 或真机低速安全验收：
      ros2 launch rebot_palm_follow_grasp mujoco_teleop.launch.py max_speed:=20.0
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction, SetEnvironmentVariable, Shutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from rebot_description.urdf_builder import compose_robot_urdf
from rebot_palm_follow_grasp.camera_factory import (
    get_camera_profile,
    resolve_camera_mount_for_type,
)


def _as_bool(val: str) -> bool:
    return str(val).strip().lower() in ("true", "1", "yes", "on")


def _build_actions(context, *args, **kwargs):
    share = get_package_share_directory("rebot_palm_follow_grasp")
    desc_share = get_package_share_directory("rebot_description")
    config_dir = os.path.join(share, "config")

    params_file = LaunchConfiguration("params_file").perform(context)
    sim = _as_bool(LaunchConfiguration("sim").perform(context))
    enable_gripper = _as_bool(LaunchConfiguration("enable_gripper").perform(context))
    enable_rviz = _as_bool(LaunchConfiguration("enable_rviz").perform(context))
    enable_rsp = _as_bool(LaunchConfiguration("enable_rsp").perform(context))
    max_speed = float(LaunchConfiguration("max_speed").perform(context))
    align_tol = float(LaunchConfiguration("align_tol").perform(context))
    watchdog_s = float(LaunchConfiguration("watchdog_s").perform(context))

    gripper_type = LaunchConfiguration("gripper_type").perform(context)
    cam_profile = get_camera_profile(
        LaunchConfiguration("camera_type").perform(context), allow_probe=True
    )
    camera_type = cam_profile.name
    camera_mount = resolve_camera_mount_for_type(
        LaunchConfiguration("camera_mount").perform(context), camera_type
    )
    custom_urdf = LaunchConfiguration("custom_urdf").perform(context)
    hand_eye_file = os.path.join(config_dir, cam_profile.hand_eye_filename)

    actions = [
        SetEnvironmentVariable("REBOT_PFG_CONFIG_DIR", config_dir),
    ]

    if enable_rsp or enable_rviz:
        robot_description = compose_robot_urdf(
            gripper_type=gripper_type,
            camera_mount=camera_mount,
            custom_urdf=custom_urdf,
            mesh_scheme="package",
            hand_eye_path=hand_eye_file,
        )
        actions.append(
            Node(
                package="robot_state_publisher",
                executable="robot_state_publisher",
                name="robot_state_publisher",
                output="screen",
                parameters=[{"robot_description": robot_description}],
            )
        )

    actions.append(
        Node(
            package="rebot_palm_follow_grasp",
            executable="servo_node",
            name="servo_node",
            output="screen",
            sigterm_timeout="15",
            sigkill_timeout="20",
            on_exit=Shutdown(reason="servo_node 已退出"),
            parameters=[
                params_file,
                {
                    "sim": sim,
                    "control_mode": "MUJOCO_TELEOP",
                    "gripper_type": gripper_type,
                    "camera_type": camera_type,
                    "camera_mount": camera_mount,
                    "custom_urdf": custom_urdf,
                    "enable_follow": False,
                    "enable_gripper": enable_gripper,
                    "diag_enable": False,
                    "teleop_max_speed_deg_s": max_speed,
                    "teleop_align_tol_deg": align_tol,
                    "teleop_watchdog_s": watchdog_s,
                },
            ],
        )
    )

    actions.append(
        Node(
            package="rebot_palm_follow_grasp",
            executable="mujoco_bridge_node",
            name="mujoco_bridge_node",
            output="screen",
            parameters=[
                params_file,
                {
                    "enable_teleop_rx": True,
                    "watchdog_s": watchdog_s,
                },
            ],
        )
    )

    if enable_rviz:
        rviz_cfg = os.path.join(desc_share, "rviz", "b601_rs.rviz")
        actions.append(
            Node(
                package="rviz2",
                executable="rviz2",
                name="rviz2",
                output="screen",
                arguments=["-d", rviz_cfg],
            )
        )

    return actions


def generate_launch_description():
    share = get_package_share_directory("rebot_palm_follow_grasp")
    default_params = os.path.join(share, "config", "ros2_params.yaml")

    return LaunchDescription(
        [
            DeclareLaunchArgument("params_file", default_value=default_params),
            DeclareLaunchArgument("sim", default_value="false", description="true = 离线 200Hz 数字孪生"),
            DeclareLaunchArgument("max_speed", default_value="35.0", description="真机单轴绝对限速上限 (°/s, 5~60)"),
            DeclareLaunchArgument("align_tol", default_value="8.0", description="解锁前允许的最大虚实偏差 (°)"),
            DeclareLaunchArgument("watchdog_s", default_value="0.25", description="MuJoCo 心跳看门狗超时 (s)"),
            DeclareLaunchArgument("enable_gripper", default_value="true", description="是否启用 J7 夹爪遥操作"),
            DeclareLaunchArgument("enable_rsp", default_value="true"),
            DeclareLaunchArgument("enable_rviz", default_value="false"),
            DeclareLaunchArgument("gripper_type", default_value="soft_gripper"),
            DeclareLaunchArgument(
                "camera_type",
                default_value="gemini305",
                description="相机型号: gemini305 | gemini2 | auto（联动重力载荷/手眼外参/URDF）",
            ),
            DeclareLaunchArgument("camera_mount", default_value="auto"),
            DeclareLaunchArgument("custom_urdf", default_value=""),
            OpaqueFunction(function=_build_actions),
        ]
    )
