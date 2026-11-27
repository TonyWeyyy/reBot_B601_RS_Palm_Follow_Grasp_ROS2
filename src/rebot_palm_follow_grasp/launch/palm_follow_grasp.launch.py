"""一键启动：v14 视觉伺服 + 捏合抓取（ROS2 Humble）

常用用法：
  # 1. 真机完整模式（默认：柔性夹爪 + Gemini 305 相机壳3.0）
  ros2 launch rebot_palm_follow_grasp palm_follow_grasp.launch.py

  # 2. 离线数字孪生模式（不碰真机 CAN，推荐首次验证 + RViz2）
  ros2 launch rebot_palm_follow_grasp palm_follow_grasp.launch.py sim:=true enable_rviz:=true

  # 3. 纯视觉演练（不启动 servo_node，绝不碰机械臂）
  ros2 launch rebot_palm_follow_grasp palm_follow_grasp.launch.py enable_servo:=false

  # 4. 切换官方刚性夹爪 / 无摄像头支架 URDF
  ros2 launch rebot_palm_follow_grasp palm_follow_grasp.launch.py gripper_type:=rigid camera_mount:=gemini305_v3

  # 5. 切换 Orbbec Gemini 2 相机（自动联动 Gemini 2 驱动、0.40m、0.15~1.50m 深度、0.32kg 载荷、hand_eye_calibration_gemini2.json 与 URDF）
  ros2 launch rebot_palm_follow_grasp palm_follow_grasp.launch.py camera_type:=gemini2

  # 6. 低速仅跟随安全验收（首次真机推荐）
  ros2 launch rebot_palm_follow_grasp palm_follow_grasp.launch.py enable_gripper:=false gain:=1.5 max_vel:=0.15

安全红线：
  - servo_node 显式配置 sigterm_timeout="15" / sigkill_timeout="20"，
    防止 launch 默认 5s 超时在缓慢回零中途 SIGKILL 引发半空失能坠臂。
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
    enable_vision = _as_bool(LaunchConfiguration("enable_vision").perform(context))
    enable_servo = _as_bool(LaunchConfiguration("enable_servo").perform(context))
    enable_follow = _as_bool(LaunchConfiguration("enable_follow").perform(context))
    enable_gripper = _as_bool(LaunchConfiguration("enable_gripper").perform(context))
    headless = _as_bool(LaunchConfiguration("headless").perform(context))
    enable_mujoco_bridge = _as_bool(LaunchConfiguration("enable_mujoco_bridge").perform(context))
    enable_rviz = _as_bool(LaunchConfiguration("enable_rviz").perform(context))
    enable_rsp = _as_bool(LaunchConfiguration("enable_rsp").perform(context))

    gripper_type = LaunchConfiguration("gripper_type").perform(context)
    camera_type_raw = LaunchConfiguration("camera_type").perform(context)
    cam_profile = get_camera_profile(camera_type_raw, allow_probe=True)
    camera_type = cam_profile.name
    camera_mount = resolve_camera_mount_for_type(
        LaunchConfiguration("camera_mount").perform(context), camera_type
    )
    custom_urdf = LaunchConfiguration("custom_urdf").perform(context)

    distance = float(LaunchConfiguration("distance").perform(context))
    gain = float(LaunchConfiguration("gain").perform(context))
    gain_x = float(LaunchConfiguration("gain_x").perform(context))
    max_vel = float(LaunchConfiguration("max_vel").perform(context))
    fps = int(LaunchConfiguration("fps").perform(context))
    detector_backend = LaunchConfiguration("detector_backend").perform(context)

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

    if enable_vision:
        actions.append(
            Node(
                package="rebot_palm_follow_grasp",
                executable="vision_node",
                name="vision_node",
                output="screen",
                on_exit=Shutdown(reason="vision_node 已退出"),
                parameters=[
                    params_file,
                    {
                        "camera_type": camera_type,
                        "headless": headless,
                        "fps": fps,
                        "distance": distance,
                        "detector_backend": detector_backend,
                    },
                ],
            )
        )

    if enable_servo:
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
                        "control_mode": "VISUAL_SERVO",
                        "gripper_type": gripper_type,
                        "camera_type": camera_type,
                        "camera_mount": camera_mount,
                        "custom_urdf": custom_urdf,
                        "enable_follow": enable_follow,
                        "enable_gripper": enable_gripper,
                        "distance": distance,
                        "gain": gain,
                        "gain_x": gain_x,
                        "max_vel": max_vel,
                    },
                ],
            )
        )

    if enable_mujoco_bridge and enable_servo:
        actions.append(
            Node(
                package="rebot_palm_follow_grasp",
                executable="mujoco_bridge_node",
                name="mujoco_bridge_node",
                output="screen",
                parameters=[
                    params_file,
                    {
                        "enable_teleop_rx": False,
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
            DeclareLaunchArgument("enable_vision", default_value="true", description="是否启动 Gemini 305 视觉节点"),
            DeclareLaunchArgument("enable_servo", default_value="true", description="false = 纯视觉演练"),
            DeclareLaunchArgument("enable_follow", default_value="true", description="是否启用手臂视觉跟随"),
            DeclareLaunchArgument("enable_gripper", default_value="true", description="是否启用 J7 捏合夹爪"),
            DeclareLaunchArgument("headless", default_value="false", description="true = 无 OpenCV 窗口"),
            DeclareLaunchArgument("enable_mujoco_bridge", default_value="true", description="是否向 MuJoCo Studio 同步状态"),
            DeclareLaunchArgument("enable_rsp", default_value="true", description="是否启动 robot_state_publisher"),
            DeclareLaunchArgument("enable_rviz", default_value="false", description="是否打开 RViz2"),
            DeclareLaunchArgument(
                "gripper_type",
                default_value="soft_gripper",
                description="URDF 夹爪变体: soft_gripper | rigid | standard | none",
            ),
            DeclareLaunchArgument(
                "camera_type",
                default_value="gemini305",
                description="相机型号: gemini305 | gemini2 | auto（自动联动驱动/外参/深度/重力载荷/URDF）",
            ),
            DeclareLaunchArgument(
                "camera_mount",
                default_value="auto",
                description="摄像头支架变体: auto | gemini305_v3 | gemini2 | none | <custom mesh>",
            ),
            DeclareLaunchArgument("custom_urdf", default_value="", description="自定义 URDF 覆盖路径"),
            DeclareLaunchArgument("distance", default_value="-1.0", description="期望跟随距离 (m)，<0 沿用 v14.yaml"),
            DeclareLaunchArgument("gain", default_value="-1.0", description="Y/Z 增益，<0 沿用 v14.yaml"),
            DeclareLaunchArgument("gain_x", default_value="-1.0", description="X 增益，<0 沿用 v14.yaml"),
            DeclareLaunchArgument("max_vel", default_value="-1.0", description="末端线速度上限 (m/s, ≤0.85)"),
            DeclareLaunchArgument("fps", default_value="-1", description="相机帧率，<0 沿用 v14.yaml"),
            DeclareLaunchArgument("detector_backend", default_value="", description="auto | cpu | gpu"),
            OpaqueFunction(function=_build_actions),
        ]
    )
