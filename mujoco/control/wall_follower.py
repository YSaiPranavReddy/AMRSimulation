import numpy as np

class PID:
    def __init__(self, kp, ki, kd, target):
        self.Kp = kp
        self.Ki = ki
        self.Kd = kd
        self.target = target
        self.prev_error = 0.0
        self.integral = 0.0
        self.integral_cap = 0.5
        
    def compute(self, current_val, dt):
        error = self.target - current_val
        self.integral += error * dt
        self.integral = max(-self.integral_cap, min(self.integral_cap, self.integral))
        derivative = (error - self.prev_error) / dt if dt > 0 else 0.0
        self.prev_error = error
        return self.Kp * error + self.Ki * self.integral + self.Kd * derivative
        
    def reset(self):
        self.prev_error = 0.0
        self.integral = 0.0

class WallFollower:
    def __init__(self, target_dist=0.5):
        self.target_dist = target_dist
        self.v_wall = 0.4
        self.pid = PID(1.2, 0.01, 0.8, target_dist)

    def _get_side_distance(self, lidar_scan, side):
        """Average 5 rays in the side sector for smooth PID input"""
        if side == "right":
            indices = [265, 270, 275, 280, 285]  # ~90° right
        else:
            indices = [75, 80, 85, 90, 95]       # ~90° left
            
        distances = [lidar_scan[i] for i in indices if lidar_scan[i] < 5.0]
        return np.mean(distances) if distances else 5.0

    def compute(self, lidar, which_side, dt):
        v = self.v_wall
        ranges = lidar["distances"]
        
        # Check a wider front cone to avoid hitting corners
        front_dist = min(np.min(ranges[0:46]), np.min(ranges[314:360]))
        
        # If obstacle is close in front, override PID and prioritize turning away
        if front_dist < 1.0:
            v = 0.15
            # If keeping wall on left, turn RIGHT (-w)
            w = -1.2 if which_side == "left" else 1.2
            return v, w
            
        # PID control for maintaining target distance from the wall
        side_dist = self._get_side_distance(ranges, which_side)
        omega_correction = self.pid.compute(side_dist, dt)
        
        # Positive error = too close -> steer away. 
        # If right wall -> steer left (+w)
        # If left wall -> steer right (-w)
        side_sign = 1 if which_side == "right" else -1
        w = side_sign * omega_correction
        
        # Smooth and cap
        w = np.clip(w, -1.5, 1.5)
            
        return v, w
