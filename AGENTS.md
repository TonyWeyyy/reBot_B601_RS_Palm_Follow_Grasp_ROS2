# AGENTS.md

ROS2 Humble workspace for **Seeed reBot Arm B601-RS** (RobStride `RS06` × 3 + `RS00` × 4 on SocketCAN `can0`, `host_id=0xFD`) + **Orbbec Gemini 305** wrist RGB-D camera (`相机壳3.0`, 0° tilt, `848×480@60fps` HW D2C):
- **v14** 4-layer decoupled world-frame PBVS visual servoing + pinch grasping
- **v15** bidirectional MuJoCo Studio 4.0+ 3D digital twin & safe teleoperation
- **100% standalone & relocatable**: zero hardcoded host paths, zero external `rebot_control` dependency, and **zero Pinocchio dependency inside ROS2**.

## Workspace Layout (3 ROS2 Packages)

- `src/rebot_description` (`ament_python`) — Modular B601-RS URDFs, STL meshes, CAD sources, RViz2 config, and `rebot_description.urdf_builder.compose_robot_urdf()` supporting runtime selection of:
  - `gripper_type`: `soft_gripper` (default) | `rigid` (alias `standard`) | `none`
  - `camera_mount`: `auto` (tracks `camera_type`) | `gemini305_v3` | `gemini2` | `none` | `<custom .stl/.dae path>`
  - `custom_urdf`: optional external URDF path override
- Camera switching (`camera_type` launch arg & `camera_factory.py`): `gemini305` (default: `848×480@60fps`, `0.35m`, depth `0.07~1.20m`, `0.095kg` payload, `hand_eye_calibration.json`), `gemini2` (`640×480@60fps` Binned Sparse, `0.40m`, depth `0.15~1.50m`, `0.320kg` payload, `hand_eye_calibration_gemini2.json`), or `auto` (USB probe).
- `src/rebot_interfaces` (`ament_cmake`) — Strongly-typed ROS2 IDL:
  - `msg/PalmTarget.msg` (includes `seq`, `meas_time_monotonic_s`, raw `pinch_px`)
  - `msg/ServoTelemetry.msg` (100Hz structured v14 + v15 + MIT P0~P4 telemetry)
  - `msg/TeleopTarget.msg` (v15 MuJoCo teleop target)
  - `srv/SetControlMode.srv` (`IDLE` | `VISUAL_SERVO` | `MUJOCO_TELEOP`)
- `src/rebot_palm_follow_grasp` (`ament_python`) — Core ROS-agnostic libraries (`urdf_kinematics.py`, `rs_controller.py`, `rebot_adapter.py`, `gemini305_camera.py`, `palm_detection.py`, `servo_v14/`) + 3 ROS2 nodes (`vision_node`, `servo_node`, `mujoco_bridge_node`) + launch files + `config/` + `test/`.
- `mujoco_twin/` — Independent MuJoCo Studio 4.0+ 3D digital twin (runs in Python >= 3.11 `.venv_mujoco/` via `./tools/launch_mujoco_twin.sh`, bridged to ROS2 Python 3.10 via `mujoco_bridge_node` over localhost UDP `:19870`/`:19871`).
- `third_party/` — Bundled `motorbridge` & `pyorbbecsdk2` wheels + Orbbec udev rules (`99-obsensor-libusb.rules`).
- `tools/` — Calibration, gravity verification, sysid, diagnostics, udev setup, and `tools/check_env.py`.
- `build/`, `install/`, `log/` are gitignored generated artifacts; never commit them.

## Build, Verify & Run (System Python 3.10 + ROS2 Humble)

Always deactivate conda first and keep the workspace path pure ASCII:

```bash
conda deactivate 2>/dev/null || true
source /opt/ros/humble/setup.bash
colcon build
source install/setup.bash

# Offline environment check + full 24-test verification suite (zero hardware needed)
/usr/bin/python3 tools/check_env.py
/usr/bin/python3 -m pytest -v src/rebot_palm_follow_grasp/test/
```

Common launches:
```bash
# Offline 200Hz digital twin simulation + RViz2 (safe, zero CAN)
ros2 launch rebot_palm_follow_grasp palm_follow_grasp.launch.py sim:=true enable_rviz:=true

# Pure Gemini 305 vision smoke test (never touches arm)
ros2 launch rebot_palm_follow_grasp palm_follow_grasp.launch.py enable_servo:=false

# Real hardware v14 visual servoing + pinch grasping (default: soft_gripper + gemini305_v3)
ros2 launch rebot_palm_follow_grasp palm_follow_grasp.launch.py

# Switch official rigid gripper or remove camera mount URDF
ros2 launch rebot_palm_follow_grasp palm_follow_grasp.launch.py gripper_type:=rigid camera_mount:=gemini305_v3

# v15 bidirectional MuJoCo teleop (Terminal 1: ./tools/launch_mujoco_twin.sh --native)
ros2 launch rebot_palm_follow_grasp mujoco_teleop.launch.py sim:=true
ros2 launch rebot_palm_follow_grasp mujoco_teleop.launch.py max_speed:=20.0
```

## Critical Hardware & Safety Invariants (Non-Negotiable)

1. **NO Pinocchio inside ROS2**: `/opt/ros/humble` `ros-humble-pinocchio` segfaults (`EXIT=139`) with NumPy 2.x / `rclpy`. All ROS2 nodes and `tools/` use pure-NumPy `URDFKinematicsDynamics` (verified `< 1e-12 m` / `< 1e-12 Nm` parity against Pinocchio, 100% stateless & thread-safe).
2. **Single CAN Master on `can0`**: `servo_node` is the SOLE CAN owner (`HardwareRobotBackend` → `RebotAdapter` → `ReBotRSMITController`). Protected at OS level by non-blocking exclusive `fcntl.flock` on `/tmp/rebot_b601_rs_can0.lock`. Never open a second `motorbridge` process.
3. **Pre-Flight Check Before Enabling CAN**: `servo_node` and `RebotAdapter` validate `v14.yaml`, `rs_mit.yaml`, `grasp.yaml`, `hand_eye_calibration.json`, URDF, and soft limits BEFORE opening SocketCAN or enabling motors.
4. **Drop-Proof Shutdown Red Line**: Every exit path executes: stop 100Hz servo thread → flush CSV logs → `backend.hold()` → `backend.stop()` (`return_to_zero=True, wait=True`, smoothstep return to `[0]*6` with `cradle_zero_fade` → settle → `disable_all()` → release CAN `flock`). Launch files MUST keep `sigterm_timeout="15"` and `sigkill_timeout="20"` on `servo_node` so launch never `SIGKILL`s mid-homing. Second Ctrl+C during return-to-zero triggers emergency abort.
5. **Vision Node Exit**: `vision_node` owns no motors and intentionally calls `os._exit(0)` on exit to avoid MediaPipe/OpenCV cleanup hangs; launch `on_exit=Shutdown()` triggers `servo_node` graceful return-to-zero.
6. **Option A Gripper Architecture**: `vision_node` publishes raw 2D `pinch_px` on fresh MediaPipe frames; `servo_node` owns `PinchGripperMapper` (initial angle `seed()`, One Euro filter, real-time joint-speed motion freeze, deadband) and dispatches J7 via the single CAN controller's 7th channel.
7. **RS Joint Direction & Limits**: B601-RS `joint2`/`joint3` are positive `[0, +3.14]` rad; never mix B601-DM configs. `RS06` (J1~J3) peak 36 Nm (`tau_limit_nm=[18,28,28]`), `RS00` (J4~J7) peak 14 Nm (`tau_limit_nm=[10,10,10]`).
8. **Hard Control & Workspace Red Lines**: `workspace_max_radius <= 0.42 m` (`+5 cm` hard breach → slow return HOME), `max_vel <= 0.85 m/s`, `HARD_MAX_JOINT_SPEED = [2.5, 2.0, 2.0, 3.0, 3.0, 2.5] rad/s` (J2/J3 `<= 2.0 rad/s`). Online `ros2 param set` re-validates via `validate_v14_config()` and rejects unsafe values.
9. **Config Rebuild Rule**: `tools/` calibration scripts write into `src/rebot_palm_follow_grasp/config/`. Always run `colcon build` after recalibrating so `install/share/.../config/` updates.
