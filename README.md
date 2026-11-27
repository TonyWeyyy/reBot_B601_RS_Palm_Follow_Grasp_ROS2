# reBot Arm B601-RS + Orbbec Gemini 305 视觉伺服抓取与双向数字孪生（ROS2 Humble 版）

本仓库为 `rebot_B601_rs_palm_follow_grasp`（v14 + v15 / `feat/gemini305`）的 **ROS2 Humble 完整移植与安全加固版**，**100% 独立自包含**：零外部 `rebot_control` 仓库依赖、零硬编码宿主机路径、零 ROS2+Pinocchio ABI 冲突。

---

## 一、核心特性与架构亮点

1. **三包模块化 ROS2 工作区**：
   - `src/rebot_description`：内置官方刚性夹爪（`rigid`/`standard`）、改装柔性夹爪（`soft_gripper`）、无夹爪裸法兰（`none`）与可替换摄像头支架（`gemini305_v3` / `none` / 自定义 `.stl`）模块化 URDF 组合器，无需外部 `xacro`，同时驱动 `robot_state_publisher`、RViz2、运动学/重力模型与 MuJoCo 孪生。
   - `src/rebot_interfaces`：强类型自定义消息与服务（`PalmTarget.msg`、`ServoTelemetry.msg`、`TeleopTarget.msg`、`SetControlMode.srv`）。
   - `src/rebot_palm_follow_grasp`：v14 四层解耦视觉伺服（`servo_v14/`）+ B601-RS 200Hz MIT P0~P4 底层驱动（`rs_controller.py`）+ Gemini 305 60fps 采集层（`gemini305_camera.py`）+ 3 个 ROS2 节点（`vision_node`、`servo_node`、`mujoco_bridge_node`）。
2. **纯 NumPy URDF 运动学与精确静重力引擎**：
   - 彻底规避 ROS2 Humble（`rclpy`）与 Pinocchio/Boost/eigenpy 同进程加载段错误；
   - 动态解析所选 URDF 全部连杆与固定子连杆惯量 + `0.095 kg` Gemini 305 腕部载荷，与 Pinocchio 数值对拍误差 `< 1e-12 m` / `< 1e-12 Nm`，天然线程安全。
3. **单一 CAN 主机 + ROS2 级安全加固**：
   - 仅 `servo_node` 持有 `can0`，OS 级 `fcntl.flock` 排他锁杜绝双进程抢总线；
   - v14 视觉伺服与 v15 MuJoCo 遥操作在 `servo_node` 内经安全仲裁统一管理，支持 `sim:=true` 无缝切换 200Hz 离线数字孪生；
   - Launch 显式配置 `sigterm_timeout="15"` / `sigkill_timeout="20"`，保证大伸展姿态退出时完整走完「停伺服 → 原地保持 → smoothstep 缓慢回零（重力淡出）→ 到位失能」；
   - 选项 A 夹爪架构：`vision_node` 发布原始 2D `pinch_px`，`servo_node` 统一执行初始角 `seed()`、One Euro 滤波与手臂运动速度冻结。

---

## 二、快速编译与离线全量验证（无需硬件）

> 请先退出 conda，使用系统 `/usr/bin/python3`（3.10）和 `/opt/ros/humble`；工作区路径须为纯 ASCII。

```bash
conda deactivate 2>/dev/null || true
source /opt/ros/humble/setup.bash
colcon build
source install/setup.bash

# 1. 环境与内置资产自检
/usr/bin/python3 tools/check_env.py

# 2. 运行全部 24 项离线单元与 ROS2 端到端集成测试
/usr/bin/python3 -m pytest -v src/rebot_palm_follow_grasp/test/
```

---

## 三、日常运行指南

### 3.1 v14 手掌跟随 + 捏合抓取（`palm_follow_grasp.launch.py`）

```bash
source /opt/ros/humble/setup.bash && source install/setup.bash

# 1) 离线 200Hz 数字孪生 + RViz2（不碰真机 CAN）
ros2 launch rebot_palm_follow_grasp palm_follow_grasp.launch.py sim:=true enable_rviz:=true

# 2) 纯 Gemini 305 视觉演练（不启动 servo_node）
ros2 launch rebot_palm_follow_grasp palm_follow_grasp.launch.py enable_servo:=false

# 3) 真机低速安全验收（首次上电推荐）
ros2 launch rebot_palm_follow_grasp palm_follow_grasp.launch.py enable_gripper:=false gain:=1.5 max_vel:=0.15

# 4) 真机完整模式（默认：soft_gripper + gemini305_v3, distance=0.35m, 60fps）
ros2 launch rebot_palm_follow_grasp palm_follow_grasp.launch.py

# 5) 切换 Orbbec Gemini 2 相机（自动联动驱动、640×480@60 BS、0.40m、0.15~1.50m 深度、0.32kg 载荷、外参及 URDF）
ros2 launch rebot_palm_follow_grasp palm_follow_grasp.launch.py camera_type:=gemini2
# 或自动探测当前接入的 Orbbec 相机型号（305 / Gemini 2）：
ros2 launch rebot_palm_follow_grasp palm_follow_grasp.launch.py camera_type:=auto

# 6) 切换 URDF：官方刚性夹爪 / 无摄像头支架 / 自定义支架网格
ros2 launch rebot_palm_follow_grasp palm_follow_grasp.launch.py gripper_type:=rigid camera_mount:=gemini305_v3
ros2 launch rebot_palm_follow_grasp palm_follow_grasp.launch.py gripper_type:=soft_gripper camera_mount:=none
```

快捷键与话题控制：
- **`g` / `Space`**（或 `ros2 topic pub --once /follow_enable std_msgs/msg/Bool "{data: true}"`）：启停跟随（同步清除 M6 软保持锁存）
- **`q` / `Esc` / `Ctrl+C`**：统一安全回零退出（回零途中第 2 次 `Ctrl+C` 紧急中止）

### 3.2 v15 MuJoCo Studio 双向数字孪生遥操作（`mujoco_teleop.launch.py`）

```bash
# 终端 1：启动独立 Python 3.12 MuJoCo Studio 3D 窗口（支持窗口内热切双 URDF）
./tools/launch_mujoco_twin.sh --native

# 终端 2：启动 ROS2 双向安全遥操作（先用 sim:=true 演练，再真机 max_speed:=20.0 验收）
source /opt/ros/humble/setup.bash && source install/setup.bash
ros2 launch rebot_palm_follow_grasp mujoco_teleop.launch.py sim:=true
ros2 launch rebot_palm_follow_grasp mujoco_teleop.launch.py max_speed:=20.0
```

### 3.3 仅查看模块化 URDF 与 RViz2

```bash
ros2 launch rebot_description display.launch.py gripper_type:=soft_gripper camera_mount:=gemini305_v3
ros2 launch rebot_description display.launch.py gripper_type:=rigid camera_mount:=none
```

---

## 四、ROS2 常用话题、服务与在线调参

| 接口 | 类型 | 说明 |
|---|---|---|
| `/palm_target` | `rebot_interfaces/PalmTarget` | 60Hz 掌心 3D 坐标、单调时间戳与原始 2D `pinch_px` |
| `/servo_telemetry` | `rebot_interfaces/ServoTelemetry` | 100Hz 伺服/FSM/MIT/M6/遥操作完整结构化遥测 |
| `/teleop_target` | `rebot_interfaces/TeleopTarget` | v15 MuJoCo 遥操作目标指令 |
| `/joint_states` | `sensor_msgs/JointState` | 50Hz 6 轴 + 夹爪状态，驱动 `robot_state_publisher` & RViz2 |
| `/servo/set_mode` | `rebot_interfaces/SetControlMode` | 安全切换 `IDLE` / `VISUAL_SERVO` / `MUJOCO_TELEOP` |
| `/servo/clear_fault` | `std_srvs/Trigger` | 清除 200Hz M6 安全监督软停机锁存 |
| `/servo/return_home` | `std_srvs/Trigger` | 20°/s 平滑回到示教 HOME |
| `/servo/hold` | `std_srvs/Trigger` | 立即解除武装并原地保持（绝不失能） |

在线安全调参（自动经过 `validate_v14_config()` 红线校验，超限直接拒绝）：
```bash
ros2 param set /servo_node max_vel 0.25    # 通过
ros2 param set /servo_node max_vel 2.00    # 被红线校验拒绝 (>0.85 m/s)
```

---

## 五、真机分级安全验收 SOP

1. 确认底座稳固夹紧、`can0` 已 `UP`（`sudo ./tools/install_udev.sh`）、仅运行单一控制进程；
2. 纯视觉检查：`ros2 launch rebot_palm_follow_grasp palm_follow_grasp.launch.py enable_servo:=false`；
3. 静态重力前馈复核：`/usr/bin/python3 tools/p3_gravity_verify.py --pose home`；
4. 仅夹爪验收：`ros2 launch rebot_palm_follow_grasp palm_follow_grasp.launch.py enable_follow:=false`；
5. 低速跟随验收：`ros2 launch rebot_palm_follow_grasp palm_follow_grasp.launch.py enable_gripper:=false gain:=1.5 max_vel:=0.15`；
6. 完整模式运行，退出一律等待程序自动完成「保持 → 缓慢回零到位 → 失能」。
> 标定脚本（`tools/handeye_joint_calib.py`、`tools/teach_home.py`、`tools/gripper_j7_calibrate.py`）写入 `src/rebot_palm_follow_grasp/config/`，标定后请重新 `colcon build` 使安装目录生效。
