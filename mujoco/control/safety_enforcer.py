import numpy as np

class SafetyEnforcer:
    def __init__(self):
        pass

    def apply(self, v_raw, w_raw, lidar):
        v_safe = v_raw
        w_safe = w_raw
        
        # 1. LiDAR emergency stop (< 0.4m)
        if lidar["emergency_stop"]:
            v_safe = 0.0
            # Spin to escape based on which side has more space
            w_safe = 1.0 if lidar["heading_nudge"] >= 0 else -1.0
            return v_safe, w_safe
            
        # 2. Speed scaling (0.4m -> 2.0m)
        v_safe *= lidar["speed_scale"]
        
        # 3. Heading drift scaling
        # Slow down forward speed when turning heavily to stay safe
        drift_scale = max(0.2, np.cos(np.clip(w_raw, -np.pi/2, np.pi/2)))
        v_safe *= drift_scale
        
        # 4. Wheel velocity clipping (capping v and w to sensible robot bounds)
        v_safe = np.clip(v_safe, 0.0, 1.2)
        w_safe = np.clip(w_safe, -2.5, 2.5)
        
        return v_safe, w_safe
