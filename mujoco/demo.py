#!/usr/bin/env python3
"""
demo.py — SERAPH Interactive Demo with Crash-Test Phase
========================================================
Opens the MuJoCo passive viewer and runs in two phases:

  Phase 1 – CRASH TEST  (first N seconds)
    Robot drives full-speed straight ahead, ignoring VFH/pursuit.
    Guaranteed to slam into the shelf at y≈3.5 m or the east pallet cluster.
    This populates emergency_stop_count and collisions in the metrics.

  Phase 2 – FULL PIPELINE  (remainder of the run)
    Switches to the normal 9-step control loop.
    VFH+, LiDAR safety, and diff-drive kick in.
    Robot attempts to reach the goal at (6.5, 0.5).

Usage
-----
  conda run -n myenv python mujoco/demo.py
  conda run -n myenv python mujoco/demo.py --crash-time 4
  conda run -n myenv python mujoco/demo.py --duration 60 --no-slam
"""

import argparse
import os
import sys
import time
import numpy as np

# ── MuJoCo ────────────────────────────────────────────────────────────────────
try:
    import mujoco
    import mujoco.viewer as mjv
except ImportError:
    sys.exit("mujoco not found.  pip install mujoco")

# ── Project modules ───────────────────────────────────────────────────────────
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from run_simulation import (
    MODEL_XML, GOAL_X, GOAL_Y, START_X, START_Y,
    DT_PHYSICS, CTRL_HZ,
    build_components, run_step,
)

# Crash-test speed — capped at XML ctrlrange ±3 rad/s
CRASH_CTRL = 3.0          # rad/s full forward on both wheels


def run_demo(crash_time: float = 3.0, duration: float = 45.0,
             use_slam: bool = False):
    """
    Run the interactive demo.

    Parameters
    ----------
    crash_time : float
        Seconds of blind full-speed driving before handing over to the pipeline.
    duration : float
        Total simulation duration in seconds.
    use_slam : bool
        Enable BreezySLAM. Disable for speed/simplicity.
    """
    # ── Load model ─────────────────────────────────────────────────────────────
    print("=" * 62)
    print("  SERAPH DEMO  —  Crash-Test + Full Pipeline")
    print("=" * 62)
    print(f"  Phase 1 CRASH TEST : {crash_time:.1f} s  (blind full speed)")
    print(f"  Phase 2 PIPELINE   : {duration - crash_time:.1f} s  (VFH+ + safety layer)")
    print(f"  Goal               : ({GOAL_X}, {GOAL_Y})")
    print(f"  SLAM               : {'enabled' if use_slam else 'disabled'}")
    print()

    model    = mujoco.MjModel.from_xml_path(MODEL_XML)
    data     = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, height=480, width=640)

    # Settle physics (500 steps ≈ 1 s)
    mujoco.mj_resetData(model, data)
    for _ in range(500):
        mujoco.mj_step(model, data)

    components = build_components(model, data, renderer, use_slam)
    (lidar, depth_cam, odometry, slam_mapper,
     goal_calc, vfh, pursuit, diff_drive, tracker) = components

    slam_map_cache  = [np.zeros((200, 200), dtype=np.uint8)]
    ctrl_step       = [0]
    goal_done       = [False]
    last_ctrl_time  = [data.time]
    ctrl_interval   = 1.0 / CTRL_HZ
    phase           = [1]     # 1 = crash, 2 = pipeline

    # ── Overlay stats (printed to terminal every 50 ctrl steps) ──────────────
    def print_hud(info: dict, phase_id: int):
        ph = "CRASH" if phase_id == 1 else "PIPELINE"
        print(
            f"  [{ph:<8s}] t={data.time:5.1f}s | "
            f"pos=({info['pose'][0]:.2f},{info['pose'][1]:.2f}) | "
            f"fwd={lidar.get_scan()['min_forward_dist']:.2f}m | "
            f"v={info['v']:.2f} ω={info['omega']:+.2f} | "
            f"mode={info['mode']:<6s} | "
            f"goal={info['goal_dist']:.2f}m "
            f"{'✓ REACHED' if goal_done[0] else ''}"
        )

    print("  Opening viewer … (close the window to stop)\n")

    with mjv.launch_passive(model, data) as viewer:
        # ── Camera: isometric top-down view of the warehouse ─────────────────
        viewer.cam.type     = mujoco.mjtCamera.mjCAMERA_FREE
        viewer.cam.lookat   = [3.5, 0.5, 0.0]   # centre of travel corridor
        viewer.cam.distance = 9.0
        viewer.cam.azimuth  = 90.0
        viewer.cam.elevation = -45.0

        while viewer.is_running() and data.time < duration:
            t0 = time.perf_counter()

            # ── Physics step ────────────────────────────────────────────────
            mujoco.mj_step(model, data)

            # ── Control update ───────────────────────────────────────────────
            if data.time - last_ctrl_time[0] >= ctrl_interval:
                last_ctrl_time[0] = data.time
                step_i = ctrl_step[0]
                ctrl_step[0] += 1

                # ── PHASE 1: blind crash test ────────────────────────────────
                if phase[0] == 1:
                    if data.time < crash_time:
                        # Drive straight at full XML-limited speed
                        data.ctrl[0] = CRASH_CTRL
                        data.ctrl[1] = CRASH_CTRL

                        # Still tick sensors/tracker so metrics are recorded
                        lidar_sig = lidar.get_scan()
                        odom      = odometry.update()
                        pose      = (odom["pose_x"], odom["pose_y"], odom["pose_theta"])
                        goal_info = goal_calc.calculate(pose)

                        tracker.update(
                            pose          = pose,
                            sim_time      = data.time,
                            lidar_signals = lidar_sig,
                            goal_info     = goal_info,
                        )

                        if step_i % 20 == 0:
                            fwd = lidar_sig["min_forward_dist"]
                            estop = lidar_sig["emergency_stop"]
                            print(
                                f"  [CRASH   ] t={data.time:5.1f}s | "
                                f"fwd={fwd:.2f}m | "
                                f"ESTOP={'YES ⚠️ ' if estop else 'no '} | "
                                f"collisions={tracker.collisions}"
                            )
                    else:
                        phase[0] = 2
                        print("\n  ── Phase 1 complete. Switching to full pipeline ──\n")

                # ── PHASE 2: full 9-step pipeline ───────────────────────────
                else:
                    verbose = (step_i % 50 == 0)
                    info, reached = run_step(
                        step_i, model, data,
                        lidar, depth_cam, odometry, slam_mapper,
                        goal_calc, vfh, pursuit, diff_drive, tracker,
                        slam_map_cache, use_slam, verbose,
                    )
                    if reached and not goal_done[0]:
                        goal_done[0] = True
                        print(f"\n  *** GOAL REACHED at t={data.time:.2f} s ***\n")
                        data.ctrl[0] = 0.0
                        data.ctrl[1] = 0.0

            viewer.sync()

            # Real-time pacing
            elapsed = time.perf_counter() - t0
            slack   = DT_PHYSICS - elapsed
            if slack > 0:
                time.sleep(slack)

    # ── Final metrics ─────────────────────────────────────────────────────────
    print("\n  Viewer closed.")
    tracker.print_report(slam_map=slam_map_cache[0])


def main():
    parser = argparse.ArgumentParser(
        description="SERAPH demo: crash-test phase then full pipeline with viewer"
    )
    parser.add_argument("--crash-time", type=float, default=3.0,
                        help="Seconds of blind driving (default 3 s)")
    parser.add_argument("--duration",   type=float, default=45.0,
                        help="Total sim duration in seconds (default 45 s)")
    parser.add_argument("--no-slam",    action="store_true",
                        help="Disable BreezySLAM")
    args = parser.parse_args()

    run_demo(
        crash_time = args.crash_time,
        duration   = args.duration,
        use_slam   = not args.no_slam,
    )


if __name__ == "__main__":
    main()
