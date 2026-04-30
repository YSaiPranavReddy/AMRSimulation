import numpy as np

class Bug2StateMachine:
    def __init__(self, start_pos, goal_pos, wall_follower):
        self.start_pos = start_pos
        self.goal_pos = goal_pos
        self.wall_follower = wall_follower
        
        self.state = "GO_TO_GOAL"
        self.hit_point = None
        self.hit_dist_to_goal = 0.0
        self.which_side = "left"
        
        dx = goal_pos[0] - start_pos[0]
        dy = goal_pos[1] - start_pos[1]
        self.m_line_angle = np.arctan2(dy, dx)
        self.steps_no_progress = 0

    def update(self, pose, goal_info, lidar, dt):
        current_pos = (pose[0], pose[1])
        current_dist_to_goal = goal_info["distance_m"]
        bearing_to_goal = goal_info["bearing_rad"]
        fwd_dist = lidar["min_forward_dist"]
        
        # M-Line calculation
        dx = self.goal_pos[0] - current_pos[0]
        dy = self.goal_pos[1] - current_pos[1]
        global_bearing_to_goal = np.arctan2(dy, dx)
        angle_diff = (global_bearing_to_goal - self.m_line_angle + np.pi) % (2 * np.pi) - np.pi
        on_m_line = abs(angle_diff) < np.radians(10)
        
        if self.state == "GO_TO_GOAL":
            if fwd_dist < 1.5:
                self.state = "WALL_FOLLOW"
                self.hit_point = current_pos
                self.hit_dist_to_goal = current_dist_to_goal
                nudge = lidar["heading_nudge"]
                # If nudge >= 0, left side is clearer -> steer left -> obstacle goes to the right
                self.which_side = "right" if nudge >= 0 else "left"
                self.wall_follower.pid.reset()  # Reset PID on entry
                self.steps_no_progress = 0
                return self._compute_wall_follow(lidar, dt)
            else:
                v = 0.9
                w = np.clip(1.5 * bearing_to_goal, -1.5, 1.5)
                return v, w, self.state
                
        elif self.state == "WALL_FOLLOW":
            closer_than_hit = current_dist_to_goal < (self.hit_dist_to_goal - 0.15)
            
            if on_m_line and closer_than_hit and fwd_dist > 1.5:
                self.state = "GO_TO_GOAL"
                # Call update again to transition smoothly into GO_TO_GOAL action
                return self.update(pose, goal_info, lidar, dt)
            
            self.steps_no_progress += 1
            if self.steps_no_progress > 2000:
                self.state = "RECOVERY"
            
            return self._compute_wall_follow(lidar, dt)
            
        elif self.state == "RECOVERY":
            self.steps_no_progress -= 1
            if self.steps_no_progress <= 0:
                self.state = "GO_TO_GOAL"
            return 0.0, 1.0, self.state

        return 0.0, 0.0, self.state

    def _compute_wall_follow(self, lidar, dt):
        v, w = self.wall_follower.compute(lidar, self.which_side, dt)
        return v, w, self.state
