import numpy as np
import mujoco

class Odometry:
    def __init__(self, model, data, left_joint="left_wheel_joint", right_joint="right_wheel_joint", wheel_radius=0.0625, wheel_sep=0.295):
        self.model = model
        self.data = data
        
        self.left_joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, left_joint)
        self.right_joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, right_joint)
        
        # In MuJoCo, we use joint's degree-of-freedom address to index into data.qvel
        self.left_dof_adr = model.jnt_dofadr[self.left_joint_id]
        self.right_dof_adr = model.jnt_dofadr[self.right_joint_id]
        
        self.R = wheel_radius
        self.L = wheel_sep
        
        self.x = 0.0
        self.y = 0.0
        self.theta = 0.0
        self.last_time = data.time
        
    def reset_pose(self, x=0.0, y=0.0, theta=0.0):
        self.x = x
        self.y = y
        self.theta = theta
        self.last_time = self.data.time

    def update(self):
        """
        Reads wheel velocities from MuJoCo data.qvel, integrates the position 
        over the simulation timestep (dt), and returns the current speeds and fallback pose.
        """
        # Read wheel angular velocities (rad/s)
        left_rad_s = self.data.qvel[self.left_dof_adr]
        right_rad_s = self.data.qvel[self.right_dof_adr]
        
        # Diff drive forward kinematics
        v = (right_rad_s + left_rad_s) * self.R / 2.0
        w = (right_rad_s - left_rad_s) * self.R / self.L
        
        # Timestep delta
        dt = self.data.time - self.last_time
        self.last_time = self.data.time
        
        if dt > 0:
            # Integrate pose (using mid-point approximation for heading)
            mid_theta = self.theta + (w * dt / 2.0)
            self.x += v * np.cos(mid_theta) * dt
            self.y += v * np.sin(mid_theta) * dt
            self.theta += w * dt
            
            # Normalize heading rigidly between [-pi, pi]
            self.theta = (self.theta + np.pi) % (2 * np.pi) - np.pi
            
        return {
            "velocity": float(v),
            "angular_velocity": float(w),
            "pose_x": float(self.x),
            "pose_y": float(self.y),
            "pose_theta": float(self.theta)
        }
