import os
import time
import numpy as np
import mujoco
import mujoco.viewer
import matplotlib.pyplot as plt

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from perception.depth_cam import DepthCamera
from perception.lidar import Lidar
from perception.odometry import Odometry
from planning.goal_bearing import GoalBearingCalculator
from perception.slam_mapper import SLAMMapper

def main():
    # Load the scene with the AMR bot
    base_dir = os.path.dirname(os.path.abspath(__file__))
    xml_path = os.path.join(base_dir, "seraph_warehouse.xml")
        
    model = mujoco.MjModel.from_xml_path(xml_path)
    data = mujoco.MjData(model)
    
    # Create renderer for depth cam
    height, width = 480, 640
    renderer = mujoco.Renderer(model, height=height, width=width)
    
    depth_cam = DepthCamera(model, data, renderer, cam_name="front_camera", fov_y=60)
    lidar_sensor = Lidar(model, data, site_name="lidar_site", num_rays=360, max_range=5.0)
    odom = Odometry(model, data)
    slam_mapper = SLAMMapper(map_size_pixels=200, map_size_meters=10.0, inflation_radius=0.3)
    goal_bearing = GoalBearingCalculator(goal_x=8.5, goal_y=8.5)
    
    saved_rgb = None
    saved_depth = None
    
    # Launch the MuJoCo viewer
    print("Launching MuJoCo viewer. Close the viewer window to capture output.")
    
    last_print_time = 0
    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            mujoco.mj_step(model, data)
            viewer.sync()
            
            # --- PRIMARY PERCEPTION (LiDAR) ---
            scan_data = lidar_sensor.get_scan()
            lidar_forward = scan_data['min_forward_dist']
            lidar_side = scan_data['min_side_dist']
            
            # --- ODOMETRY ---
            odom_data = odom.update()
            
            # --- SLAM MAPPING ---
            slam_map, slam_pose, slam_inflated = slam_mapper.update(scan_data['distances'], odom_data)
            
            # --- PLANNING ---
            # ⚠️ Now uses SLAM pose instead of MuJoCo ground truth!
            target = goal_bearing.calculate(slam_pose)
            
            # --- EVENT-TRIGGERED CAMERA LOGIC (Encapsulated) ---
            cam_data = depth_cam.update(lidar_forward, lidar_side)
            
            if cam_data['event']:
                print(f"[CAM EVENT] -> {cam_data['event'].upper()}")
                
            if cam_data['is_active']:
                saved_rgb = cam_data['rgb_frame']
                saved_depth = cam_data['depth_frame']
            
            # Console Output Throttler
            if data.time - last_print_time > 0.5:
                status = f"State {cam_data['state_id']} (Cam ON)" if cam_data['is_active'] else "IDLE (Cam OFF)"
                print(f"Goal: {target['distance_m']:.2f}m | SLAM Pose: (x={slam_pose[0]:.2f}, y={slam_pose[1]:.2f}) | {status}")
                
                if cam_data['is_active'] and cam_data['obstacle_info']['dist'] is not None:
                    info = cam_data['obstacle_info']
                    print(f"   => Obs Dist: {info['dist']:.2f}m | Width: {info['width']:.2f}m | Side Clear: {info['side_clearance']}")
                    
                if target['goal_reached']:
                    print(">>> GOAL REACHED! <<<")
                last_print_time = data.time
            
            time.sleep(0.01)
            
    print("Viewer closed. Capturing and saving last triggered camera output...")
    
    if saved_rgb is not None:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        
        ax1.imshow(saved_rgb)
        ax1.set_title('Last Triggered RGB')
        ax1.axis('off')
        
        cax = ax2.imshow(saved_depth, cmap='plasma')
        fig.colorbar(cax, ax=ax2, label='Depth Buffer Value')
        ax2.set_title('Last Triggered Depth')
        ax2.axis('off')
        
        plt.tight_layout()
        plt.savefig('perception_camera_trigger.png')
        plt.close()
        print("Saved snapshot to 'perception_camera_trigger.png'")
    else:
        print("Camera was never triggered. No image saved.")

if __name__ == "__main__":
    main()
