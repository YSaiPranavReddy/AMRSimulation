import numpy as np

class GoalBearingCalculator:
    def __init__(self, goal_x=6.5, goal_y=0.5, threshold=0.3):
        self.goal_x = goal_x
        self.goal_y = goal_y
        self.threshold = threshold
        
    def calculate(self, pose):
        # 4.1 Input: SLAM pose (x, y, theta)
        current_x, current_y, current_heading = pose
        
        # 4.2 Compute world-frame angle to goal
        dx = self.goal_x - current_x
        dy = self.goal_y - current_y
        alpha = np.arctan2(dy, dx)
        
        # 4.3 Compute robot-frame bearing to goal (normalized to [-pi, pi])
        bearing = alpha - current_heading
        # Normalize between -pi and pi
        bearing = (bearing + np.pi) % (2 * np.pi) - np.pi
        
        # 4.4 Compute distance to goal
        distance = np.hypot(dx, dy)
        
        # 4.6 Goal-reached check
        goal_reached = bool(distance < self.threshold)
        
        # 4.5 Output: bearing angle + distance + goal_reached flag
        return {
            "bearing_rad": float(bearing),
            "distance_m": float(distance),
            "goal_reached": goal_reached
        }

    def test(self, cx, cy, ctheta):
        res = self.calculate(cx, cy, ctheta)
        bearing_deg = np.degrees(res['bearing_rad'])
        print(f"\n--- Goal: ({self.goal_x}, {self.goal_y}) | Bot: ({cx}, {cy}) ---")
        print(f"Distance:  {res['distance_m']:.3f} m")
        print(f"Bearing:   {bearing_deg:.1f} (deg)")
        print(f"Reached:   {res['goal_reached']}")
        return res
