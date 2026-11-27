"""Standalone RViz2 + robot_state_publisher display launch for Seeed reBot Arm B601-RS.

Examples:
  ros2 launch rebot_description display.launch.py
  ros2 launch rebot_description display.launch.py gripper_type:=rigid camera_mount:=gemini305_v3
  ros2 launch rebot_description display.launch.py gripper_type:=soft_gripper camera_mount:=none
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from rebot_description.urdf_builder import compose_robot_urdf


def _setup_nodes(context, *args, **kwargs):
    gripper_type = LaunchConfiguration("gripper_type").perform(context)
    camera_mount = LaunchConfiguration("camera_mount").perform(context)
    custom_urdf = LaunchConfiguration("custom_urdf").perform(context)
    hand_eye_file = LaunchConfiguration("hand_eye_file").perform(context)
    use_rviz = LaunchConfiguration("use_rviz").perform(context).lower() in ("true", "1", "yes")
    publish_default_joints = LaunchConfiguration("publish_default_joints").perform(context).lower() in (
        "true",
        "1",
        "yes",
    )

    if not hand_eye_file:
        try:
            he_name = (
                "hand_eye_calibration_gemini2.json"
                if camera_mount.strip().lower() == "gemini2"
                else "hand_eye_calibration.json"
            )
            cand = os.path.join(
                get_package_share_directory("rebot_palm_follow_grasp"),
                "config",
                he_name,
            )
            if os.path.isfile(cand):
                hand_eye_file = cand
        except Exception:
            pass

    robot_description = compose_robot_urdf(
        gripper_type=gripper_type,
        camera_mount=camera_mount,
        custom_urdf=custom_urdf,
        mesh_scheme="package",
        hand_eye_path=hand_eye_file,
    )

    nodes = [
        Node(
            package="robot_state_publisher",
            executable="robot_state_publisher",
            name="robot_state_publisher",
            output="screen",
            parameters=[{"robot_description": robot_description}],
        ),
    ]

    if publish_default_joints:
        nodes.append(
            Node(
                package="rebot_description",
                executable="default_joint_state_pub",
                name="default_joint_state_publisher",
                output="screen",
                parameters=[{"gripper_type": gripper_type}],
            )
        )

    if use_rviz:
        rviz_cfg = os.path.join(
            get_package_share_directory("rebot_description"), "rviz", "b601_rs.rviz"
        )
        nodes.append(
            Node(
                package="rviz2",
                executable="rviz2",
                name="rviz2",
                output="screen",
                arguments=["-d", rviz_cfg],
            )
        )
    return nodes


def generate_launch_description():
    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "gripper_type",
                default_value="soft_gripper",
                description="URDF gripper variant: soft_gripper | rigid | standard | none",
            ),
            DeclareLaunchArgument(
                "camera_mount",
                default_value="gemini305_v3",
                description="Camera mount variant: gemini305_v3 | gemini2 | none | <custom mesh path>",
            ),
            DeclareLaunchArgument(
                "custom_urdf",
                default_value="",
                description="Optional custom URDF absolute path override",
            ),
            DeclareLaunchArgument(
                "hand_eye_file",
                default_value="",
                description="Optional hand_eye_calibration.json path for camera TF placement",
            ),
            DeclareLaunchArgument(
                "use_rviz",
                default_value="true",
                description="Launch RViz2 window",
            ),
            DeclareLaunchArgument(
                "publish_default_joints",
                default_value="true",
                description="Publish default HOME /joint_states for standalone URDF preview",
            ),
            OpaqueFunction(function=_setup_nodes),
        ]
    )
