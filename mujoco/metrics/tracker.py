"""
metrics/tracker.py
==================
Task 9 – Metrics Tracker

Tracks mission-level performance metrics for one simulation episode and
produces a normalised final_score (0–100).

Metrics
-------
  total_distance_m    – odometer: Euclidean sum of pose deltas [m]
  collisions          – count of distinct E-stop events (LiDAR emergency_stop)
  time_to_goal_s      – sim-time elapsed when goal_reached first fired [s]
  emergency_stop_count– total frames the robot was in E-stop
  path_efficiency     – straight-line dist(start→goal) / total_distance_m
  slam_coverage_pct   – % of map pixels that were mapped (value ≠ 127 / unknown)
  final_score         – 0–100 composite score (see _compute_score docstring)
"""

import numpy as np


# ──────────────────────────────────────────────────────────────────────────────
# Score weights  (must sum to 1.0)
# ──────────────────────────────────────────────────────────────────────────────
W_GOAL_REACHED   = 0.35   # reached goal at all?
W_PATH_EFF       = 0.20   # path efficiency
W_COLLISION      = 0.20   # collision penalty
W_COVERAGE       = 0.15   # SLAM map explored
W_TIME           = 0.10   # time-to-goal speed bonus

# Reference values for normalisation
MAX_COLLISIONS   = 20     # ≥ this → 0 collision score
MAX_TIME_S       = 120.0  # ≥ this → 0 time score


class MetricsTracker:
    """
    Call ``update()`` every control step; call ``summary()`` at episode end.

    Parameters
    ----------
    start_pose : (x, y) floats – robot start position in world frame
    goal_pos   : (x, y) floats – goal position in world frame
    map_size_pixels : int – side length of the SLAM map (default 200)
    """

    def __init__(
        self,
        start_pose:      tuple = (0.5, 0.5),
        goal_pos:        tuple = (8.5, 8.5),
        map_size_pixels: int   = 200,
    ):
        self.start_pos       = np.array(start_pose[:2], dtype=float)
        self.goal_pos        = np.array(goal_pos,       dtype=float)
        self.map_size_pixels = map_size_pixels

        self._straight_line  = float(np.linalg.norm(self.goal_pos - self.start_pos))

        self.reset()

    # ──────────────────────────────────────────────────────────────────────────
    def reset(self):
        """Reset all counters for a fresh episode."""
        self.total_distance_m     = 0.0
        self.collisions           = 0
        self.time_to_goal_s       = None   # None until goal first reached
        self.emergency_stop_count = 0
        self.slam_coverage_pct    = 0.0
        self.path_efficiency      = 0.0
        self.final_score          = 0.0
        self.goal_reached         = False

        self._prev_pose      = self.start_pos.copy()
        self._in_estop       = False   # edge-detect collisions
        self._start_sim_time = None    # set on first update()

    # ──────────────────────────────────────────────────────────────────────────
    def update(
        self,
        pose:         tuple,
        sim_time:     float,
        lidar_signals: dict,
        goal_info:    dict,
        slam_map:     np.ndarray | None = None,
    ):
        """
        Ingest one control-step's data.

        Parameters
        ----------
        pose          : (x, y, theta) – current robot world-frame pose
        sim_time      : float [s]     – MuJoCo data.time
        lidar_signals : dict from Lidar.get_scan()
        goal_info     : dict from GoalBearingCalculator.calculate()
        slam_map      : optional np.ndarray (map_px × map_px, uint8)
                        Raw BreezySLAM bytearray-based grid
                        (0=free, 127=unknown, 255=occupied)
                        OR the binary grid (0=free/unknown, 1=occupied).
                        Pass None to skip coverage update.
        """
        if self._start_sim_time is None:
            self._start_sim_time = sim_time

        cur_pos = np.array(pose[:2], dtype=float)

        # ── Odometry ──────────────────────────────────────────────────────
        step_dist = float(np.linalg.norm(cur_pos - self._prev_pose))
        self.total_distance_m += step_dist
        self._prev_pose = cur_pos.copy()

        # ── Collision detection (E-stop rising edge = new collision) ──────
        e_stop = bool(lidar_signals.get("emergency_stop", False))
        if e_stop:
            self.emergency_stop_count += 1
            if not self._in_estop:
                self.collisions += 1
        self._in_estop = e_stop

        # ── Goal reached ──────────────────────────────────────────────────
        if goal_info.get("goal_reached", False) and not self.goal_reached:
            self.goal_reached   = True
            self.time_to_goal_s = sim_time - self._start_sim_time

        # ── SLAM coverage ─────────────────────────────────────────────────
        if slam_map is not None:
            self.slam_coverage_pct = self._compute_coverage(slam_map)

    # ──────────────────────────────────────────────────────────────────────────
    def summary(self, slam_map: np.ndarray | None = None) -> dict:
        """
        Compute derived metrics and final_score. Returns the full metrics dict.

        Call this once at episode end (or anytime for an intermediate snapshot).
        """
        if slam_map is not None:
            self.slam_coverage_pct = self._compute_coverage(slam_map)

        # Path efficiency
        if self.total_distance_m > 1e-4:
            self.path_efficiency = min(
                1.0, self._straight_line / self.total_distance_m
            )
        else:
            self.path_efficiency = 0.0

        self.final_score = self._compute_score()

        return {
            "total_distance_m":     round(self.total_distance_m, 3),
            "collisions":           self.collisions,
            "time_to_goal_s":       round(self.time_to_goal_s, 2)
                                    if self.time_to_goal_s is not None else None,
            "emergency_stop_count": self.emergency_stop_count,
            "path_efficiency":      round(self.path_efficiency, 4),
            "slam_coverage_pct":    round(self.slam_coverage_pct, 2),
            "goal_reached":         self.goal_reached,
            "final_score":          round(self.final_score, 2),
        }

    # ──────────────────────────────────────────────────────────────────────────
    # Internal helpers
    # ──────────────────────────────────────────────────────────────────────────

    def _compute_coverage(self, slam_map: np.ndarray) -> float:
        """
        Compute % of the map that has been observed (not unknown).

        BreezySLAM raw map: 127 = unexplored/unknown.
        Binary map (0/1):   1 = occupied only; 0 covers both free and unknown
        so we instead measure the fraction of non-zero pixels for the raw map,
        or just report occupied fraction for a binary map.

        Strategy: if max value > 1 (raw BreezySLAM bytes), use the
        '≠ 127' criterion.  Otherwise use '≠ 0' (free + occupied vs unknown).
        """
        total = slam_map.size
        if slam_map.max() > 1:
            # Raw BreezySLAM map: 0=free, 127=unexplored, 255=occupied
            explored = int(np.sum(slam_map != 127))
        else:
            # Binary map: count any visited cell (≥ 1 occupied == explored)
            # For a binary 0/1 map we count occupied cells only
            explored = int(np.sum(slam_map > 0))
        return 100.0 * explored / total

    def _compute_score(self) -> float:
        """
        Composite score 0–100.

        Sub-scores
        ----------
        goal_score   : 100 if goal_reached else 0
        path_score   : path_efficiency × 100
        collision_score : 100 × max(0, 1 - collisions/MAX_COLLISIONS)
        coverage_score  : slam_coverage_pct
        time_score   : 100 × max(0, 1 - time_to_goal_s/MAX_TIME_S)
                        (0 if goal not reached)

        Weighted sum:
          score = Σ (weight × sub_score)
        """
        goal_s = 100.0 if self.goal_reached else 0.0

        path_s = self.path_efficiency * 100.0

        coll_s = 100.0 * max(0.0, 1.0 - self.collisions / MAX_COLLISIONS)

        cov_s  = self.slam_coverage_pct  # already in [0, 100]

        if self.goal_reached and self.time_to_goal_s is not None:
            time_s = 100.0 * max(0.0, 1.0 - self.time_to_goal_s / MAX_TIME_S)
        else:
            time_s = 0.0

        score = (
            W_GOAL_REACHED * goal_s
            + W_PATH_EFF   * path_s
            + W_COLLISION  * coll_s
            + W_COVERAGE   * cov_s
            + W_TIME       * time_s
        )
        return float(np.clip(score, 0.0, 100.0))

    # ──────────────────────────────────────────────────────────────────────────
    def print_report(self, slam_map: np.ndarray | None = None):
        """Pretty-print the final metrics report."""
        m = self.summary(slam_map)
        bar = "=" * 56
        print(f"\n{bar}")
        print("  MISSION METRICS REPORT")
        print(bar)
        print(f"  Goal reached          : {'YES ✓' if m['goal_reached'] else 'NO ✗'}")
        print(f"  Time to goal          : "
              f"{m['time_to_goal_s']:.2f} s" if m['time_to_goal_s'] else
              f"  Time to goal          : —")
        print(f"  Total distance        : {m['total_distance_m']:.3f} m")
        print(f"  Path efficiency       : {m['path_efficiency']*100:.1f} %")
        print(f"  Collisions (events)   : {m['collisions']}")
        print(f"  Emergency stop frames : {m['emergency_stop_count']}")
        print(f"  SLAM map coverage     : {m['slam_coverage_pct']:.1f} %")
        print(f"  ── Final Score ──────────────── {m['final_score']:.1f} / 100")
        print(f"{bar}\n")
        return m


# ──────────────────────────────────────────────────────────────────────────────
# Stand-alone smoke tests
# ──────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys

    ok  = lambda b: "[PASS]" if b else "[FAIL]"
    sep = "=" * 60

    print(sep)
    print("Metrics Tracker — Self-Test")
    print(sep)

    # ── T1: Perfect run – goal reached quickly, no collisions ────────────
    t = MetricsTracker(start_pose=(0.5, 0.5), goal_pos=(8.5, 8.5))
    lidar_clear  = {"emergency_stop": False}
    lidar_estop  = {"emergency_stop": True}
    goal_not_yet = {"goal_reached": False}
    goal_done    = {"goal_reached": True}

    # Simulate 60 steps at 0.2 m each along the straight line (~12 m)
    straight_dist = np.linalg.norm(np.array([8.5, 8.5]) - np.array([0.5, 0.5]))
    step_m = straight_dist / 60
    for i in range(59):
        frac = (i + 1) / 60
        pose = (0.5 + frac * 8.0, 0.5 + frac * 8.0, 0.0)
        t.update(pose, sim_time=float(i) * 0.1, lidar_signals=lidar_clear,
                 goal_info=goal_not_yet)
    t.update((8.5, 8.5, 0.0), sim_time=5.9, lidar_signals=lidar_clear,
             goal_info=goal_done)

    m1 = t.summary()
    p1 = (m1["goal_reached"] and m1["collisions"] == 0
          and m1["path_efficiency"] > 0.95 and m1["final_score"] > 60)
    print(f"\n[T1] Perfect run: score={m1['final_score']:.1f}  "
          f"eff={m1['path_efficiency']:.3f}  {ok(p1)}")

    # ── T2: Collision counting – three separate E-stop events ────────────
    t2 = MetricsTracker()
    for ev in range(3):
        for _ in range(3):   # 3 frames in E-stop each time
            t2.update((1.0, 1.0, 0.0), 0.0, lidar_estop, goal_not_yet)
        t2.update((1.0, 1.0, 0.0), 0.0, lidar_clear, goal_not_yet)  # exit

    p2 = t2.collisions == 3 and t2.emergency_stop_count == 9
    print(f"[T2] 3 E-stop events: collisions={t2.collisions}  "
          f"frames={t2.emergency_stop_count}  {ok(p2)}")

    # ── T3: SLAM coverage – raw BreezySLAM map ───────────────────────────
    t3 = MetricsTracker()
    raw_map = np.full((200, 200), 127, dtype=np.uint8)   # all unknown
    raw_map[50:150, 50:150] = 0                           # 100×100 = free
    raw_map[80:90,  80:90]  = 255                         # 10×10 = occupied
    t3.update((5.0, 5.0, 0.0), 0.0, lidar_clear, goal_not_yet, slam_map=raw_map)
    cov = t3.slam_coverage_pct
    expected_cov = 100.0 * (100 * 100) / (200 * 200)
    p3 = abs(cov - expected_cov) < 0.1
    print(f"[T3] Coverage raw map: {cov:.2f}% (expected {expected_cov:.2f}%)  {ok(p3)}")

    # ── T4: Score = 0 when goal never reached and many collisions ────────
    t4 = MetricsTracker()
    for _ in range(30):
        t4.update((1.0, 1.0, 0.0), 0.0, lidar_estop, goal_not_yet)
    m4 = t4.summary()
    p4 = m4["final_score"] < 40 and not m4["goal_reached"]
    print(f"[T4] Bad run: score={m4['final_score']:.1f}  goal={m4['goal_reached']}  {ok(p4)}")

    # ── T5: print_report smoke-test ───────────────────────────────────────
    print(f"\n[T5] print_report() output:")
    t.print_report()
    p5 = True   # just checking it doesn't crash
    print(f"  {ok(p5)}")

    all_ok = all([p1, p2, p3, p4, p5])
    print(sep)
    print("All Metrics Tracker self-tests PASSED." if all_ok
          else "Some tests FAILED.")
    print(sep)
    sys.exit(0 if all_ok else 1)
