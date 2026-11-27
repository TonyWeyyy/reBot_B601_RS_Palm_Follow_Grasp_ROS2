# Structured 100Hz servo + low-level MIT + v15 teleop telemetry (servo_node -> HUD / MuJoCo bridge / rosbag2)
std_msgs/Header header

# Control mode: IDLE | VISUAL_SERVO | MUJOCO_TELEOP
string control_mode
# v14 FSM mode: IDLE | TRACKING | DOCKING | HOLDING | COASTING | LOST | FAULT_HOLD | RETURN_HOME
string fsm_mode
bool following
bool visible
bool frozen
bool kf_valid
bool is_sim

# 6-DOF joint states (rad, rad/s, Nm)
float64[6] q_cmd
float64[6] dq_cmd
float64[6] q_act
float64[6] dq_act
float64[6] tau_act
float64[6] tau_ff

# J7 gripper (deg)
float64 gripper_deg
float64 des_gripper_deg

# World/camera-frame tracking & target estimates (m, m/s)
float64[3] tcp_xyz
float64[3] error_cam
float64 error_norm_m
float64[3] p_world_est
float64[3] v_world_est

# Tracking & low-level RS MIT health / P4 M6 supervisor
float64 tracking_err_max_deg
float64 joint_speed_max
float64 t_mos_max_c
float64 thermal_speed_scale
bool supervisor_latched
string supervisor_reason
float64 mit_period_p99_ms
uint32 can_fail_total

# Timing & SafetyShield diagnostics
float64 obs_age_ms
float64 lead_ms
float64 ctrl_work_ms
string shield_flags

# v15 bidirectional MuJoCo teleop acknowledgement
bool teleop_armed
string teleop_mode
string teleop_reason
float64 align_err_deg
uint64 teleop_cmd_seq_ack
