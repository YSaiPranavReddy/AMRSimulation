"""
planning/vfh_planner.py
=======================
Task 6 – VFH+ (Vector Field Histogram Plus) Local Planner

Inputs
------
  slam_map     : np.ndarray[uint8], shape (200, 200)
                 0 = free / unknown, 1 = occupied
                 Coordinate convention matches SLAMMapper:
                   row 0 = y=0 m, col 0 = x=0 m
                   resolution = map_size_meters / map_size_pixels (default 0.05 m/cell)
  pose         : (x_m, y_m, theta_rad)  – robot world-frame pose from SLAM
  goal_bearing : float [rad], robot-frame bearing to goal (from GoalBearingCalculator)

Algorithm (VFH+)
----------------
  1. Extract a robot-centred 6 × 6 m window from the SLAM map.
  2. Build a polar obstacle histogram (POH) with 72 sectors × 5°.
     Each cell within the window votes for the sector it falls in,
     weighted by its certainty value (0 or 1) and a distance-decay term.
  3. Threshold the POH → blocked / candidate sectors.
  4. Apply a Valley-Selection rule: find the candidate sector (or
     contiguous gap) whose centre angle is closest to goal_bearing.
  5. Compute P-controller commands (v, ω) from the heading error.

Returns
-------
  dict with keys:
    "v_desired"       : float [m/s]  – forward speed
    "omega_desired"   : float [rad/s]– angular speed  (positive = CCW / left)
    "selected_sector" : int          – winning sector index (0-71)
    "histogram"       : np.ndarray   – 72-element POH (for debug)
    "blocked_mask"    : np.ndarray   – 72-element bool array
    "steering_dir"    : str          – "goal" | "left" | "right" | "stop"
"""

import numpy as np


# ──────────────────────────────────────────────────────────────────────────────
# Tuneable constants
# ──────────────────────────────────────────────────────────────────────────────
NUM_SECTORS        = 72          # 360° / 5° per sector
SECTOR_DEG         = 360 / NUM_SECTORS   # 5.0 °
SECTOR_RAD         = np.radians(SECTOR_DEG)

WINDOW_RADIUS_M    = 3.0         # half-width of the local window (m)
# Full window = 6 × 6 m centred on robot

THRESHOLD_HIGH     = 2.0         # histogram count → sector is BLOCKED
THRESHOLD_LOW      = 1.0         # hysteresis: previously clear sectors stay
                                 # clear unless they exceed THRESHOLD_HIGH

MAX_SPEED_MS       = 0.5         # m/s  – maximum linear speed
MIN_SPEED_MS       = 0.08        # m/s  – minimum non-zero speed (in tight turns)

KP_OMEGA           = 1.8         # proportional gain for angular speed
MAX_OMEGA          = 1.2         # rad/s – angular speed cap
SLOW_DOWN_ANGLE    = np.radians(30)  # start slowing below this heading error

# Distance-decay weight: w(d) = (d_max - d)^2 / d_max^2
# Cells close to the robot contribute more strongly.
USE_DISTANCE_DECAY = True


# ──────────────────────────────────────────────────────────────────────────────
class VFHPlanner:
    """
    VFH+ local planner that reads from the persistent SLAM map.

    Parameters
    ----------
    map_size_meters : float
        Real-world extent of the SLAM map (default 10.0 m → 200 × 200 at 0.05 m/cell).
    map_size_pixels : int
        Pixel dimension of the square SLAM map (default 200).
    v_max : float
        Maximum forward speed (m/s).
    v_min : float
        Minimum forward speed when turning (m/s).
    kp_omega : float
        Proportional gain for heading error → ω.
    threshold_high : float
        Obstacle count above this → sector is blocked.
    threshold_low : float
        Hysteresis lower bound.
    """

    def __init__(
        self,
        map_size_meters: float = 10.0,
        map_size_pixels: int   = 200,
        v_max:      float = MAX_SPEED_MS,
        v_min:      float = MIN_SPEED_MS,
        kp_omega:   float = KP_OMEGA,
        threshold_high: float = THRESHOLD_HIGH,
        threshold_low:  float = THRESHOLD_LOW,
    ):
        self.map_size_meters  = map_size_meters
        self.map_size_pixels  = map_size_pixels
        self.resolution       = map_size_meters / map_size_pixels   # m / cell

        self.v_max            = v_max
        self.v_min            = v_min
        self.kp_omega         = kp_omega
        self.threshold_high   = threshold_high
        self.threshold_low    = threshold_low

        # Hysteresis state: remember which sectors were blocked last step
        self._prev_blocked = np.zeros(NUM_SECTORS, dtype=bool)

        # Pre-compute sector centre angles [rad] in robot frame
        # Sector 0 = straight ahead (0 rad), increasing CCW
        self._sector_angles = np.linspace(
            0.0, 2 * np.pi, NUM_SECTORS, endpoint=False
        )  # [0, 2π) mapped to [-π, π] during comparison

    # ──────────────────────────────────────────────────────────────────────────
    # Public API
    # ──────────────────────────────────────────────────────────────────────────

    def compute(
        self,
        slam_map:    np.ndarray,
        pose:        tuple,
        goal_bearing: float,
    ) -> dict:
        """
        Run one VFH+ planning step.

        Parameters
        ----------
        slam_map : np.ndarray, shape (map_size_pixels, map_size_pixels), dtype uint8
            Binary occupancy grid from SLAMMapper (0=free, 1=occupied).
        pose : (x_m, y_m, theta_rad)
            Robot world-frame pose as reported by SLAM / odometry.
        goal_bearing : float [rad]
            Robot-frame bearing to goal (from GoalBearingCalculator).

        Returns
        -------
        dict – see module docstring.
        """
        robot_x, robot_y, robot_theta = pose

        # ── Step 1: Extract robot-centred window ───────────────────────────
        window_cells, local_occ, col_offsets, row_offsets = \
            self._extract_window(slam_map, robot_x, robot_y)

        # ── Step 2: Build polar obstacle histogram ─────────────────────────
        histogram = self._build_histogram(
            local_occ, col_offsets, row_offsets, robot_theta
        )

        # ── Step 3: Threshold → blocked / candidate masks ─────────────────
        blocked = self._apply_threshold(histogram)

        # ── Step 4: Find best candidate sector (Valley Selection) ──────────
        selected = self._valley_select(blocked, goal_bearing)

        # ── Step 5: P-controller → (v, ω) ─────────────────────────────────
        v, omega, direction = self._compute_controls(selected, blocked, goal_bearing)

        return {
            "v_desired":       float(v),
            "omega_desired":   float(omega),
            "selected_sector": int(selected),
            "histogram":       histogram,
            "blocked_mask":    blocked,
            "steering_dir":    direction,
        }

    def compute_from_lidar(
        self,
        lidar_ranges: np.ndarray,
        pose:         tuple,
        goal_bearing: float,
    ) -> dict:
        """
        Build VFH polar histogram **directly from raw LiDAR ranges**.

        This bypasses the SLAM map entirely, giving immediate reactive avoidance
        from the current scan with no warm-up needed.  Use this when SLAM is
        disabled or in the early steps before the map is populated.

        Parameters
        ----------
        lidar_ranges : array-like, length N  [m]
            Per-ray distances from ``Lidar.get_scan()["distances"]``.
            Ray *i* is at angle ``2π·i/N`` in the robot frame
            (i=0 → straight ahead, increasing CCW).
        pose         : (x, y, theta) – only theta used internally by controllers
        goal_bearing : float [rad]   – robot-frame bearing to goal

        Returns
        -------
        Same dict as ``compute()``.
        """
        ranges   = np.asarray(lidar_ranges, dtype=float)
        num_rays = len(ranges)
        d_max    = WINDOW_RADIUS_M

        histogram = np.zeros(NUM_SECTORS, dtype=float)

        # Pre-compute sector index for every ray
        ray_angles = 2.0 * np.pi * np.arange(num_rays) / num_rays   # (N,)
        sectors    = (ray_angles / SECTOR_RAD).astype(int) % NUM_SECTORS  # (N,)

        # Only rays that hit something within the window contribute
        in_window  = (ranges > 0) & (ranges < d_max)

        if USE_DISTANCE_DECAY:
            weights = np.where(
                in_window,
                ((d_max - np.minimum(ranges, d_max)) ** 2) / (d_max ** 2),
                0.0,
            )
        else:
            weights = in_window.astype(float)

        np.add.at(histogram, sectors, weights)

        # Reuse the same threshold / valley / P-controller pipeline
        blocked  = self._apply_threshold(histogram)
        selected = self._valley_select(blocked, goal_bearing)
        v, omega, direction = self._compute_controls(selected, blocked, goal_bearing)

        return {
            "v_desired":       float(v),
            "omega_desired":   float(omega),
            "selected_sector": int(selected),
            "histogram":       histogram,
            "blocked_mask":    blocked,
            "steering_dir":    direction,
        }

    # ──────────────────────────────────────────────────────────────────────────
    # Internal helpers
    # ──────────────────────────────────────────────────────────────────────────

    def _world_to_map(self, x_m: float, y_m: float) -> tuple:
        """Convert world coordinates (m) to map pixel indices (row, col)."""
        col = int(x_m / self.resolution)
        row = int(y_m / self.resolution)
        return row, col

    def _extract_window(
        self,
        slam_map: np.ndarray,
        robot_x: float,
        robot_y: float,
    ):
        """
        Extract the 6×6 m sub-grid centred on the robot.

        Returns
        -------
        window_cells : int   – half-size in cells
        local_occ    : np.ndarray – binary occupancy sub-grid (clipped to map)
        col_offsets  : np.ndarray – integer column offsets from robot cell
        row_offsets  : np.ndarray – integer row offsets from robot cell
        """
        robot_row, robot_col = self._world_to_map(robot_x, robot_y)
        window_cells = int(WINDOW_RADIUS_M / self.resolution)  # cells from centre

        r_min = max(0, robot_row - window_cells)
        r_max = min(self.map_size_pixels, robot_row + window_cells + 1)
        c_min = max(0, robot_col - window_cells)
        c_max = min(self.map_size_pixels, robot_col + window_cells + 1)

        local_occ = slam_map[r_min:r_max, c_min:c_max]  # shape (H, W)

        # Offsets of each cell relative to robot cell (in cell units)
        rows = np.arange(r_min, r_max) - robot_row   # (H,)
        cols = np.arange(c_min, c_max) - robot_col   # (W,)

        return window_cells, local_occ, cols, rows

    def _build_histogram(
        self,
        local_occ:   np.ndarray,
        col_offsets: np.ndarray,
        row_offsets: np.ndarray,
        robot_theta: float,
    ) -> np.ndarray:
        """
        Build 72-sector polar obstacle histogram from the local occupancy window.

        Convention
        ----------
        - col_offsets  ↔  Δx in world frame  (east positive)
        - row_offsets  ↔  Δy in world frame  (north positive in standard coords;
          but SLAM row↑ = world-y↑, so rows are consistent with y-axis)
        - robot_theta  : world-frame heading of the robot (rad)

        Votes are accumulated in robot-frame: each occupied cell casts one vote
        (optionally distance-weighted) into the sector that corresponds to its
        relative bearing.
        """
        histogram = np.zeros(NUM_SECTORS, dtype=float)

        # Build meshgrid of (Δcol, Δrow) for every cell in the window
        # Δcol = Δx, Δrow = Δy  (SLAM map convention)
        dcol, drow = np.meshgrid(col_offsets, row_offsets)   # both (H, W)

        # Distance from robot to each cell (in cell units)
        dist_cells = np.sqrt(dcol**2 + drow**2)
        dist_m     = dist_cells * self.resolution

        # World-frame angle from robot to each cell
        world_angle = np.arctan2(drow.astype(float), dcol.astype(float))

        # Convert to robot-frame bearing
        rel_bearing = world_angle - robot_theta            # (H, W)

        # Wrap to [0, 2π) for sector indexing
        rel_bearing = rel_bearing % (2 * np.pi)

        # Sector index for each cell
        sector_idx = (rel_bearing / SECTOR_RAD).astype(int) % NUM_SECTORS  # (H, W)

        # Distance decay weight
        d_max = WINDOW_RADIUS_M
        if USE_DISTANCE_DECAY:
            weight = np.where(
                dist_m > 0,
                ((d_max - np.minimum(dist_m, d_max)) ** 2) / (d_max ** 2),
                0.0,
            )
        else:
            weight = np.ones_like(dist_m)

        # Accumulate: only occupied cells vote
        occ_mask = (local_occ > 0)
        np.add.at(histogram, sector_idx[occ_mask], weight[occ_mask])

        return histogram

    def _apply_threshold(self, histogram: np.ndarray) -> np.ndarray:
        """
        Apply hysteresis thresholding to produce a boolean blocked mask.

        Sector is blocked if:
          - histogram[s] >= threshold_high, OR
          - histogram[s] >= threshold_low AND it was blocked last step
        """
        blocked = (histogram >= self.threshold_high) | (
            (histogram >= self.threshold_low) & self._prev_blocked
        )
        self._prev_blocked = blocked.copy()
        return blocked

    def _valley_select(self, blocked: np.ndarray, goal_bearing: float) -> int:
        """
        Find the best candidate (unblocked) sector nearest to goal_bearing.

        Strategy
        --------
        1. If the sector directly aligned with goal_bearing is free → use it.
        2. Otherwise scan outward (alternating left / right) for the nearest
           free sector.  This implements a basic Valley-Selection pass.
        3. If ALL sectors are blocked → return the goal-aligned sector anyway
           (emergency: the robot will slow to a crawl and attempt to turn).

        Returns
        -------
        int  sector index [0, 71]
        """
        # Map goal_bearing (robot frame, [-π, π]) → sector index
        goal_bearing_wrapped = goal_bearing % (2 * np.pi)
        goal_sector = int(goal_bearing_wrapped / SECTOR_RAD) % NUM_SECTORS

        if not blocked[goal_sector]:
            return goal_sector

        # Scan outward alternately
        for delta in range(1, NUM_SECTORS // 2 + 1):
            left  = (goal_sector + delta) % NUM_SECTORS
            right = (goal_sector - delta) % NUM_SECTORS
            if not blocked[left]:
                return left
            if not blocked[right]:
                return right

        # All blocked → return goal sector (emergency)
        return goal_sector

    def _sector_to_robot_bearing(self, sector: int) -> float:
        """
        Convert sector index → signed robot-frame bearing in (-π, π].
        Sector 0 = 0 rad (straight ahead), increasing CCW.
        """
        angle_raw = sector * SECTOR_RAD  # [0, 2π)
        # Normalise to [-π, π]
        if angle_raw > np.pi:
            angle_raw -= 2 * np.pi
        return angle_raw

    def _compute_controls(
        self,
        selected_sector: int,
        blocked: np.ndarray,
        goal_bearing: float,
    ) -> tuple:
        """
        Compute (v, ω, direction_label) via proportional heading controller.

        Parameters
        ----------
        selected_sector : sector index to steer toward
        blocked         : bool array – used to detect all-blocked emergency
        goal_bearing    : original goal bearing for reference

        Returns
        -------
        (v [m/s], ω [rad/s], label str)
        """
        all_blocked = blocked.all()

        if all_blocked:
            # Emergency: spin in place toward goal
            heading_err = self._normalise_angle(goal_bearing)
            omega = float(np.clip(self.kp_omega * heading_err, -MAX_OMEGA, MAX_OMEGA))
            return self.v_min * 0.5, omega, "stop"

        # Desired bearing = centre of selected sector
        desired_bearing = self._sector_to_robot_bearing(selected_sector)

        # Heading error (robot frame) – normalised to [-π, π]
        heading_err = self._normalise_angle(desired_bearing)

        # Angular speed (P controller)
        omega = float(np.clip(self.kp_omega * heading_err, -MAX_OMEGA, MAX_OMEGA))

        # Linear speed – reduce when turning hard
        abs_err = abs(heading_err)
        if abs_err >= SLOW_DOWN_ANGLE:
            # Scale linearly: full slow at π/2, then floor at v_min
            scale = max(0.0, 1.0 - (abs_err - SLOW_DOWN_ANGLE) / (np.pi / 2))
            v = self.v_min + (self.v_max - self.v_min) * scale
        else:
            v = self.v_max

        v = float(np.clip(v, self.v_min, self.v_max))

        # Direction label
        goal_sector_wrapped = int(goal_bearing % (2 * np.pi) / SECTOR_RAD) % NUM_SECTORS
        if selected_sector == goal_sector_wrapped and not blocked[goal_sector_wrapped]:
            direction = "goal"
        elif heading_err > 0:
            direction = "left"
        else:
            direction = "right"

        return v, omega, direction

    @staticmethod
    def _normalise_angle(angle: float) -> float:
        """Wrap angle to [-π, π]."""
        return (angle + np.pi) % (2 * np.pi) - np.pi


# ──────────────────────────────────────────────────────────────────────────────
# Stand-alone smoke test
# ──────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("VFH+ Planner — Self-Test")
    print("=" * 60)

    rng = np.random.default_rng(42)

    MAP_PX = 200
    MAP_M  = 10.0

    # ── Test 1: Empty map → should drive straight toward goal ──────────────
    slam_map = np.zeros((MAP_PX, MAP_PX), dtype=np.uint8)
    pose = (5.0, 5.0, 0.0)     # centre of map, facing east
    goal_bearing = 0.0          # goal is directly ahead

    planner = VFHPlanner(map_size_meters=MAP_M, map_size_pixels=MAP_PX)
    result = planner.compute(slam_map, pose, goal_bearing)

    print("\n[Test 1] Empty map, goal straight ahead")
    print(f"  v       = {result['v_desired']:.3f} m/s")
    print(f"  ω       = {result['omega_desired']:.3f} rad/s")
    print(f"  sector  = {result['selected_sector']}")
    print(f"  dir     = {result['steering_dir']}")
    assert result["steering_dir"] == "goal", "Expected 'goal' on clear path"
    assert result["v_desired"] >= 0.4,       "Expected near-max speed on clear path"
    print("  [PASS]")

    # ── Test 2: Wall directly ahead → should steer around ─────────────────
    slam_map2 = np.zeros((MAP_PX, MAP_PX), dtype=np.uint8)
    # Block cells directly ahead of robot (east side, ~1.5 m away)
    robot_row, robot_col = 100, 100  # cell for (5.0, 5.0)
    ahead_col = robot_col + int(1.5 / (MAP_M / MAP_PX))
    slam_map2[robot_row - 2 : robot_row + 3, ahead_col - 1 : ahead_col + 2] = 1

    planner2 = VFHPlanner(map_size_meters=MAP_M, map_size_pixels=MAP_PX)
    result2 = planner2.compute(slam_map2, pose, goal_bearing)

    print("\n[Test 2] Wall ahead, goal bearing = 0 rad")
    print(f"  v       = {result2['v_desired']:.3f} m/s")
    print(f"  ω       = {result2['omega_desired']:.3f} rad/s")
    print(f"  sector  = {result2['selected_sector']}")
    print(f"  dir     = {result2['steering_dir']}")
    assert result2["steering_dir"] in ("left", "right"), \
        "Expected avoidance direction with wall ahead"
    print("  [PASS]")

    # ── Test 3: Goal to the left (π/2 rad), open map ──────────────────────
    planner3 = VFHPlanner(map_size_meters=MAP_M, map_size_pixels=MAP_PX)
    result3 = planner3.compute(
        np.zeros((MAP_PX, MAP_PX), dtype=np.uint8),
        pose,
        goal_bearing=np.pi / 2,   # 90° left
    )
    print("\n[Test 3] Open map, goal 90° left")
    print(f"  v       = {result3['v_desired']:.3f} m/s")
    print(f"  ω       = {result3['omega_desired']:.3f} rad/s  (positive = CCW)")
    print(f"  sector  = {result3['selected_sector']}")
    print(f"  dir     = {result3['steering_dir']}")
    assert result3["omega_desired"] > 0, "Expected CCW turn toward left goal"
    print("  [PASS]")

    # ── Test 4: Goal to the right (-π/4), open map ────────────────────────
    planner4 = VFHPlanner(map_size_meters=MAP_M, map_size_pixels=MAP_PX)
    result4 = planner4.compute(
        np.zeros((MAP_PX, MAP_PX), dtype=np.uint8),
        pose,
        goal_bearing=-np.pi / 4,   # 45° right
    )
    print("\n[Test 4] Open map, goal 45° right")
    print(f"  v       = {result4['v_desired']:.3f} m/s")
    print(f"  ω       = {result4['omega_desired']:.3f} rad/s  (negative = CW)")
    print(f"  sector  = {result4['selected_sector']}")
    print(f"  dir     = {result4['steering_dir']}")
    assert result4["omega_desired"] < 0, "Expected CW turn toward right goal"
    print("  [PASS]")

    # ── Test 5: SLAM map richer with exploration — histogram check ─────────
    # Simulate a partially explored map with random obstacles
    slam_map5 = (rng.random((MAP_PX, MAP_PX)) > 0.95).astype(np.uint8)
    planner5 = VFHPlanner(map_size_meters=MAP_M, map_size_pixels=MAP_PX)
    result5 = planner5.compute(slam_map5, (3.0, 3.0, np.pi / 6), np.pi / 3)

    print("\n[Test 5] Sparse random obstacles, arbitrary pose/bearing")
    print(f"  v       = {result5['v_desired']:.3f} m/s")
    print(f"  ω       = {result5['omega_desired']:.3f} rad/s")
    print(f"  sector  = {result5['selected_sector']}")
    print(f"  dir     = {result5['steering_dir']}")
    hist_sum = result5["histogram"].sum()
    print(f"  Histogram total votes : {hist_sum:.1f}")
    print(f"  Blocked sectors       : {result5['blocked_mask'].sum()} / {NUM_SECTORS}")
    assert 0 <= result5["selected_sector"] < NUM_SECTORS
    print("  [PASS]")

    print("\n" + "=" * 60)
    print("All VFH+ self-tests PASSED.")
    print("=" * 60)
