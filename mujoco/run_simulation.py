#!/usr/bin/env python3
"""
run_simulation.py — Full SERAPH Pipeline Integration
=====================================================
Integrates all 9 tasks into a single simulation loop.

Pipeline per step
-----------------
  1. lidar.get_scan()           → 360 ranges + safety signals
  2. depth_cam.update()         → state machine (IDLE/ACTIVATED/TRACKING)
                                  if active → rgb + depth frames
  3. odometry.update()          → wheel velocities + dead-reckoning pose
  4. slam_mapper.update()       → occupancy grid + SLAM pose
  5. goal_bearing.calculate()   → bearing + distance + goal_reached flag
  6. vfh_planner.compute()      → (v_desired, ω_desired) from SLAM map
  7. vision_pursuit.compute()   → (v_safe, ω_safe) with LiDAR safety layer
  8. diff_drive.apply()         → write data.ctrl[0], data.ctrl[1]
  9. tracker.update()           → accumulate metrics

Usage
-----
  python mujoco/run_simulation.py                  # headless, 60 s
  python mujoco/run_simulation.py --viewer         # passive viewer
  python mujoco/run_simulation.py --duration 120   # longer run
  python mujoco/run_simulation.py --no-slam        # skip BreezySLAM
"""

import argparse
import os
import sys
import time
import numpy as np

# ── MuJoCo ───────────────────────────────────────────────────────────────────
try:
    import mujoco
except ImportError:
    sys.exit("mujoco not found.  pip install mujoco")

# ── Project modules ──────────────────────────────────────────────────────────
# run_simulation.py lives in  mujoco/
# sub-packages live in        mujoco/perception/, mujoco/control/, …
# so inserting _HERE (== mujoco/) is enough for all relative imports.
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from perception.lidar      import Lidar
from perception.depth_cam  import DepthCamera
from perception.odometry   import Odometry
from perception.slam_mapper import SLAMMapper
from planning.goal_bearing  import GoalBearingCalculator
from planning.vfh_planner   import VFHPlanner
from control.vision_pursuit import VisionPursuitController
from control.diff_drive     import DiffDriveController
from metrics.tracker        import MetricsTracker

# ── Paths / constants ────────────────────────────────────────────────────────
MODEL_XML   = os.path.join(_HERE, "seraph_warehouse.xml")
GOAL_X, GOAL_Y   = 6.5, 0.5     # world-frame goal (matches goal_marker in XML)
START_X, START_Y = 0.5, 0.5    # robot start
DT_PHYSICS  = 0.002            # MuJoCo default timestep (s)
CTRL_HZ     = 20               # planning / control frequency (Hz)
STEPS_PER_CTRL = int(1.0 / (CTRL_HZ * DT_PHYSICS))   # physics steps per ctrl step

# ─────────────────────────────────────────────────────────────────────────────
def build_components(model, data, renderer, use_slam: bool):
    """Instantiate all pipeline modules."""
    lidar       = Lidar(model, data, site_name="lidar_site",
                        num_rays=360, max_range=5.0)
    # Camera name in seraph_warehouse.xml is "front_camera"
    depth_cam   = DepthCamera(model, data, renderer, cam_name="front_camera")
    odometry    = Odometry(model, data,
                           left_joint="left_wheel_joint",
                           right_joint="right_wheel_joint",
                           wheel_radius=0.0625, wheel_sep=0.295)
    odometry.reset_pose(START_X, START_Y, 0.0)

    slam_mapper = SLAMMapper(map_size_pixels=200, map_size_meters=10.0,
                             inflation_radius=0.3) if use_slam else None

    goal_calc   = GoalBearingCalculator(goal_x=GOAL_X, goal_y=GOAL_Y,
                                        threshold=0.3)
    vfh         = VFHPlanner(map_size_pixels=200, map_size_meters=10.0)
    pursuit     = VisionPursuitController()
    # XML ctrlrange="-3 3" — clip to ±3 rad/s to match actuator limits
    diff_drive  = DiffDriveController(wheel_sep=0.295, wheel_radius=0.0625,
                                      ctrl_min=-3.0, ctrl_max=3.0,
                                      ctrl_indices=(0, 1))
    tracker     = MetricsTracker(start_pose=(START_X, START_Y),
                                 goal_pos=(GOAL_X, GOAL_Y),
                                 map_size_pixels=200)
    return (lidar, depth_cam, odometry, slam_mapper,
            goal_calc, vfh, pursuit, diff_drive, tracker)



# ─────────────────────────────────────────────────────────────────────────────
def run_step(
    step_idx,
    model, data,
    lidar, depth_cam, odometry, slam_mapper,
    goal_calc, vfh, pursuit, diff_drive, tracker,
    slam_map_cache,         # mutable list[0] so we can update it in-place
    use_slam: bool,
    verbose: bool = False,
):
    """
    Execute one full control-step of the pipeline.

    Returns
    -------
    dict  – aggregated step info (for logging / viewer overlay)
    bool  – True if goal reached this step
    """

    # ── 1. LiDAR ─────────────────────────────────────────────────────────────
    lidar_sig = lidar.get_scan()
    fwd_dist  = lidar_sig["min_forward_dist"]
    side_dist = lidar_sig["min_side_dist"]

    # ── 2. Depth camera state machine ────────────────────────────────────────
    dc_result = depth_cam.update(fwd_dist, side_dist)
    dc_active = dc_result["is_active"]
    dc_event  = dc_result["event"]          # "detected" | "tracking" | "cleared" | None
    obs_info  = dc_result["obstacle_info"]  # dist, width, can_pass, …

    # ── 3. Odometry ──────────────────────────────────────────────────────────
    odom = odometry.update()
    # Use SLAM pose when available, fall back to odometry dead-reckoning
    pose_odom = (odom["pose_x"], odom["pose_y"], odom["pose_theta"])

    # ── 4. SLAM mapper ───────────────────────────────────────────────────────
    if use_slam and slam_mapper is not None:
        lidar_ranges = lidar_sig["distances"].tolist()
        slam_map, slam_pose, inflated_map = slam_mapper.update(lidar_ranges, odom)
        slam_map_cache[0] = slam_map
        pose = slam_pose       # SLAM estimate (richer; may lag at start)
    else:
        slam_map     = slam_map_cache[0]   # stays zeros if SLAM disabled
        inflated_map = slam_map
        pose         = pose_odom

    # ── 5. Goal bearing ──────────────────────────────────────────────────────
    goal_info    = goal_calc.calculate(pose)
    goal_bearing = goal_info["bearing_rad"]
    goal_reached = goal_info["goal_reached"]

    # ── 6. VFH+ planner ──────────────────────────────────────────────────────
    # Use inflated SLAM map; fall back to zeros (open space) if SLAM disabled
    vfh_cmd = vfh.compute(inflated_map, pose, goal_bearing)

    # Optionally narrow the VFH sector width hint from depth-cam obstacle width
    # (when camera is active and has a valid width estimate)
    if dc_active and obs_info.get("width") is not None:
        # Bias ω toward the clearer side when the obstacle is wide
        # (simple width-penalty: widen the blocked arc in the VFH histogram
        #  by modifying omega; a full integration would call vfh.set_hint())
        pass   # placeholder – hook for future depth-cam VFH integration

    # ── 7. Vision pursuit (safety layer) ────────────────────────────────────
    safe_cmd = pursuit.compute(lidar_sig, vfh_cmd)
    v_safe   = safe_cmd["v_final"]
    w_safe   = safe_cmd["omega_final"]

    # If goal is reached, command zero velocity
    if goal_reached:
        v_safe = 0.0
        w_safe = 0.0

    # ── 8. Differential drive → write actuators ──────────────────────────────
    wheel_cmd = diff_drive.apply(data, v_safe, w_safe)

    # ── 9. Metrics update ────────────────────────────────────────────────────
    tracker.update(
        pose          = pose,
        sim_time      = data.time,
        lidar_signals = lidar_sig,
        goal_info     = goal_info,
        slam_map      = slam_map if slam_map.max() > 1 else None,
        # pass raw map only if BreezySLAM is active (it has the 0/127/255 encoding)
    )

    # Log obstacle-cleared event to tracker (future extensibility)
    if dc_event == "cleared":
        pass   # tracker.log_obstacle_crossed() – hook for Task 10

    # ── Verbose console output ────────────────────────────────────────────────
    if verbose:
        state_str = ["IDLE", "ACTIVE", "TRACKING"][dc_result["state_id"]]
        print(
            f"  t={data.time:6.2f}s | "
            f"pos=({pose[0]:.2f},{pose[1]:.2f}) | "
            f"fwd={fwd_dist:.2f}m | "
            f"v={v_safe:.3f} ω={w_safe:.3f} | "
            f"cam={state_str:<8s} | "
            f"mode={safe_cmd['mode']:<6s} | "
            f"goal={goal_info['distance_m']:.2f}m "
            f"{'✓' if goal_reached else ''}"
        )

    return {
        "pose":          pose,
        "goal_bearing":  goal_bearing,
        "goal_dist":     goal_info["distance_m"],
        "vfh_sector":    vfh_cmd["selected_sector"],
        "steering_dir":  vfh_cmd["steering_dir"],
        "v":             v_safe,
        "omega":         w_safe,
        "left_vel":      wheel_cmd["left_vel"],
        "right_vel":     wheel_cmd["right_vel"],
        "cam_state":     dc_result["state_id"],
        "cam_event":     dc_event,
        "mode":          safe_cmd["mode"],
        "estop":         safe_cmd["emergency_stop"],
    }, goal_reached


# ─────────────────────────────────────────────────────────────────────────────
def run_headless(model, data, renderer, components, use_slam,
                 duration_s: float = 60.0, print_every: int = 50):
    """Run the simulation without a viewer window."""
    (lidar, depth_cam, odometry, slam_mapper,
     goal_calc, vfh, pursuit, diff_drive, tracker) = components

    slam_map_cache = [np.zeros((200, 200), dtype=np.uint8)]
    total_ctrl_steps = int(duration_s * CTRL_HZ)

    print(f"\n  Running headless for {duration_s:.0f} s "
          f"({total_ctrl_steps} ctrl steps @ {CTRL_HZ} Hz) …")

    for ctrl_idx in range(total_ctrl_steps):
        # Advance physics STEPS_PER_CTRL times between control updates
        for _ in range(STEPS_PER_CTRL):
            mujoco.mj_step(model, data)

        verbose = (ctrl_idx % print_every == 0)
        _, goal_reached = run_step(
            ctrl_idx, model, data,
            lidar, depth_cam, odometry, slam_mapper,
            goal_calc, vfh, pursuit, diff_drive, tracker,
            slam_map_cache, use_slam, verbose,
        )

        if goal_reached:
            print(f"\n  *** GOAL REACHED at t={data.time:.2f} s ***\n")
            break

    tracker.print_report(slam_map=slam_map_cache[0])


# ─────────────────────────────────────────────────────────────────────────────
def run_with_viewer(model, data, renderer, components, use_slam,
                    duration_s: float = 60.0):
    """Run with MuJoCo passive viewer."""
    try:
        import mujoco.viewer as mjv
    except ImportError:
        print("  mujoco.viewer not available – falling back to headless.")
        run_headless(model, data, renderer, components, use_slam, duration_s)
        return

    (lidar, depth_cam, odometry, slam_mapper,
     goal_calc, vfh, pursuit, diff_drive, tracker) = components

    slam_map_cache  = [np.zeros((200, 200), dtype=np.uint8)]
    ctrl_step       = [0]
    goal_done       = [False]
    last_ctrl_time  = [0.0]
    ctrl_interval   = 1.0 / CTRL_HZ

    print(f"\n  Launching viewer for {duration_s:.0f} s sim time …")
    print("  Close the window to stop early.\n")

    with mjv.launch_passive(model, data) as viewer:
        viewer.cam.lookat[:] = [4.5, 4.5, 0.0]
        viewer.cam.distance  = 8.0
        viewer.cam.elevation = -35

        t_wall_start = time.perf_counter()

        while viewer.is_running() and data.time < duration_s and not goal_done[0]:
            t0 = time.perf_counter()

            # Physics step
            mujoco.mj_step(model, data)

            # Control update at ctrl_interval cadence
            if data.time - last_ctrl_time[0] >= ctrl_interval:
                last_ctrl_time[0] = data.time
                verbose = (ctrl_step[0] % 50 == 0)
                _, reached = run_step(
                    ctrl_step[0], model, data,
                    lidar, depth_cam, odometry, slam_mapper,
                    goal_calc, vfh, pursuit, diff_drive, tracker,
                    slam_map_cache, use_slam, verbose,
                )
                ctrl_step[0] += 1
                if reached:
                    goal_done[0] = True
                    print(f"\n  *** GOAL REACHED at t={data.time:.2f} s ***\n")
                    # Coast to stop
                    data.ctrl[0] = 0.0
                    data.ctrl[1] = 0.0

            viewer.sync()

            # Real-time pacing
            elapsed = time.perf_counter() - t0
            slack   = DT_PHYSICS - elapsed
            if slack > 0:
                time.sleep(slack)

    tracker.print_report(slam_map=slam_map_cache[0])


# ─────────────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="SERAPH Full Pipeline Simulation")
    parser.add_argument("--viewer",   action="store_true",
                        help="Open MuJoCo passive viewer")
    parser.add_argument("--duration", type=float, default=60.0,
                        help="Max sim duration in seconds (default 60)")
    parser.add_argument("--no-slam",  action="store_true",
                        help="Disable BreezySLAM (use odometry pose only)")
    parser.add_argument("--verbose",  action="store_true",
                        help="Print every control step")
    args = parser.parse_args()

    use_slam = not args.no_slam

    # ── Load model ────────────────────────────────────────────────────────────
    print("=" * 60)
    print("  SERAPH Full Pipeline")
    print("=" * 60)
    print(f"  Model    : {MODEL_XML}")
    print(f"  Goal     : ({GOAL_X}, {GOAL_Y})")
    print(f"  Duration : {args.duration:.0f} s")
    print(f"  SLAM     : {'enabled' if use_slam else 'DISABLED (odometry only)'}")
    print(f"  Viewer   : {'enabled' if args.viewer else 'headless'}")
    print()

    model    = mujoco.MjModel.from_xml_path(MODEL_XML)
    data     = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, height=480, width=640)

    # Settle physics
    mujoco.mj_resetData(model, data)
    for _ in range(500):
        mujoco.mj_step(model, data)

    components = build_components(model, data, renderer, use_slam)

    if args.viewer:
        run_with_viewer(model, data, renderer, components, use_slam, args.duration)
    else:
        run_headless(model, data, renderer, components, use_slam,
                     args.duration, print_every=(1 if args.verbose else 50))

    print("  Simulation complete.")
    print("=" * 60)


if __name__ == "__main__":
    main()
