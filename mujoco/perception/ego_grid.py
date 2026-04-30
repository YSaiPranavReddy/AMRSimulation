import numpy as np

class EgoGrid:
    def __init__(self, size=6.0, resolution=0.1, inflation_radius=0.3):
        # 3.1 Define grid: 6m × 6m, 0.1m resolution (60×60 cells)
        self.size = size
        self.resolution = resolution
        self.cells = int(size / resolution)
        self.grid = np.zeros((self.cells, self.cells), dtype=np.uint8)
        self.origin = self.cells // 2
        # Grid indices inflation
        self.inflation_cells = int(inflation_radius / resolution)
        
    def update(self, obstacle_points):
        # 3.7 Grid resets and rebuilds every step (no memory)
        self.grid.fill(0)
        
        if len(obstacle_points) == 0:
            return self.grid

        # 3.3 Project each (x,y) point -> grid cell index
        # obstacle_points is typically (N, 2) arrays of x, y relative to robot
        ix = (obstacle_points[:, 0] / self.resolution).astype(int) + self.origin
        iy = (obstacle_points[:, 1] / self.resolution).astype(int) + self.origin
        
        # Filter points outside the grid bounds
        valid = (ix >= 0) & (ix < self.cells) & (iy >= 0) & (iy < self.cells)
        ix = ix[valid]
        iy = iy[valid]
        
        # 3.4 Mark cell as OCCUPIED
        self.grid[ix, iy] = 1
        
        # 3.5 Apply inflation: expand each occupied cell by 0.3m
        if self.inflation_cells > 0:
            self.grid = self._dilate_grid(self.grid, self.inflation_cells)
            
        # 3.6 All other cells = FREE (0)
        return self.grid

    def _dilate_grid(self, grid, radius):
        """Simple binary dilation to avoid requiring scipy dependency."""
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

    def show_ascii(self):
        """3.8 Test: Visualize grid as ASCII"""
        print("\n=== Ego Grid ===")
        # Print top to bottom, stepping by 2 to keep terminal size manageable
        for i in range(self.cells - 1, -1, -2):
            row_str = ""
            for j in range(0, self.cells, 2):
                row_str += "##" if self.grid[i, j] else ".."
            print(row_str)
        print("================\n")
