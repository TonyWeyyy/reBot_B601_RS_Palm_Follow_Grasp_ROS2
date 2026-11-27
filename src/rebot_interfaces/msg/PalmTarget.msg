# Palm target + raw 2D pinch state (vision_node -> servo_node)
std_msgs/Header header

# Monotonic observation sequence id (increments strictly on new camera frames)
uint64 seq
# Same-host CLOCK_MONOTONIC frame measurement timestamp (s) for exact obs_age_s
float64 meas_time_monotonic_s
# Vision pipeline inference latency (s)
float64 processing_s
# True if hardware camera timestamp calibration was used
bool hw_time_used

# Palm 3D position in camera optical frame (m); invalid when visible=false
float32[3] position
# Frame valid = detected or LK-bridged and depth passed protection chain
bool visible
# Depth-frozen frame (z is placeholder; estimator updates XY subspace only)
bool frozen
# Optical-flow bridged frame (MediaPipe miss filled by LK tracker)
bool bridged
# Consecutive lost frames count
int32 lost

# Raw 2D thumb-index pinch pixel distance (Option A: filtered & frozen in servo_node)
float64 pinch_px
bool pinch_px_valid

# Optional preview gripper target angle (degrees) for HUD/backward compatibility
float64 pinch_deg
bool pinch_valid
