import numpy as np

try:
    from breezyslam.algorithms import RMHC_SLAM
    from breezyslam.sensors import Laser
except ImportError:
    print("WARNING: BreezySLAM not found. Please pip install breezyslam")
    RMHC_SLAM, Laser = None, None

class SLAMMapper:
    def __init__(self, map_size_pixels=200, map_size_meters=10.0, inflation_radius=0.3):
        self.map_size_pixels = map_size_pixels
        self.map_size_meters = map_size_meters
        self.resolution = map_size_meters / map_size_pixels
        self.inflation_cells = int(inflation_radius / self.resolution)
        
        if Laser is not None:
            # Laser specs: 360 rays, 10Hz, 360 degrees field of view, 5000 mm max range
            self.laser = Laser(360, 10, 360, 5000)
            self.slam = RMHC_SLAM(self.laser, map_size_pixels, map_size_meters)
        else:
            self.slam = None

        self.last_map = np.zeros((self.map_size_pixels, self.map_size_pixels), dtype=np.uint8)
        self.last_inflated = np.zeros((self.map_size_pixels, self.map_size_pixels), dtype=np.uint8)
        self.last_pose = (0.0, 0.0, 0.0)

    def update(self, lidar_ranges, odometry_data):
        if self.slam is None:
            return self.last_map, self.last_pose, self.last_inflated
            
        # Convert LiDAR ranges (meters) to millimeters
        # Limit max range to 5000mm and clamp to ints
        ranges_mm = [int(min(r * 1000, 5000)) for r in lidar_ranges]
        
        # Convert odometry velocities: v (m/s -> mm/s), w (rad/s -> deg/s)
        # Note: BreezySLAM expects velocity if using odometry in RMHC_SLAM.update(scans) 
        # But looking at error it seems it only takes scan array or velocity. Let's just pass scan.
        # Actually BreezySLAM update() python binding is just: update(scans, velocities=None) in newer versions, or maybe it doesn't take kwargs
        
        # We will use positional argument for odometry if needed, or omit it. 
        # Let's try without kwargs to avoid TypeError.
        
        # update() takes (scans, odometry) where odometry is (velocity, angular_velocity) or similar.
        self.slam.update(ranges_mm) # Let's rely purely on scan matching first.
        
        # 1. Get Estimated Pose
        x_mm, y_mm, theta_deg = self.slam.getpos()
        self.last_pose = (x_mm / 1000.0, y_mm / 1000.0, np.radians(theta_deg))
        
        # 2. Get SLAM Map Grid
        map_bytes = bytearray(self.map_size_pixels * self.map_size_pixels)
        self.slam.getmap(map_bytes)
        
        # Reshape the bytearray into a 2D occupancy grid
        # BreezySLAM mapping: 0=free space, 127=unexplored, >=255=occupied obstacle
        grid_raw = np.array(map_bytes).reshape((self.map_size_pixels, self.map_size_pixels))
        slam_map = (grid_raw > 127).astype(np.uint8)
        self.last_map = slam_map
        
        # 3. Create Inflated Map for Safety / Planning
        inflated_map = self._dilate_grid(slam_map, self.inflation_cells)
        self.last_inflated = inflated_map
        
        return slam_map, self.last_pose, inflated_map

    def _dilate_grid(self, grid, radius):
        """Simplistic binary dilation mapping directly to numpy ops without Scipy"""
        if radius <= 0:
            return grid
        out_grid = np.copy(grid)
        occupied = np.argwhere(grid == 1)
        r_sq = radius ** 2
        
        for (cx, cy) in occupied:
            x_min = max(0, cx - radius)
            x_max = min(grid.shape[0], cx + radius + 1)
            y_min = max(0, cy - radius)
            y_max = min(grid.shape[1], cy + radius + 1)
            
            for i in range(x_min, x_max):
                for j in range(y_min, y_max):
                    if (i - cx)**2 + (j - cy)**2 <= r_sq:
                        out_grid[i, j] = 1
        return out_grid
