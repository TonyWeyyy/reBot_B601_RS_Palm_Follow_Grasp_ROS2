# v15 MuJoCo Studio / external teleop target command (mujoco_bridge_node -> servo_node)
std_msgs/Header header

uint64 seq
bool armed
# JOINT | IK_3D | HOLD
string mode
float64[6] q_des
float64 gripper_deg
float64 max_speed_deg_s
bool clear_fault
