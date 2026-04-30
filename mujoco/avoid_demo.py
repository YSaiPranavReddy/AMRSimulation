#!/usr/bin/env python3
"""
avoid_demo.py — SERAPH Obstacle Avoidance Demo  (with Object Detection)
=======================================================================
Navigation Mode:
  SLAM-Only: SLAMMapper builds a 200×200 persistent occupancy grid each step; 
             VFH reads that grid.
             Object detection runs continuously.
             Movement is proactively adjusted based on detected object depth 
             and bearing, and repelled from walls to prevent unnecessary stops.

Run
---
  conda run -n myenv python mujoco/avoid_demo.py
  conda run -n myenv python mujoco/avoid_demo.py --duration 120
  conda run -n myenv python mujoco/avoid_demo.py --log-level DEBUG
"""

import argparse
import logging
import logging.handlers
import os
import sys
import time

import numpy as np

try:
    import mujoco
    import mujoco.viewer as mjv
except ImportError:
    sys.exit("pip install mujoco")

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from perception.lidar        import Lidar
from perception.depth_cam    import DepthCamera
from perception.odometry     import Odometry
from perception.slam_mapper  import SLAMMapper
from planning.goal_bearing   import GoalBearingCalculator
from planning.vfh_planner    import VFHPlanner
from control.vision_pursuit  import VisionPursuitController
from control.diff_drive      import DiffDriveController
from metrics.tracker         import MetricsTracker

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _MPL = True
except ImportError:
    _MPL = False

# ── Scene ─────────────────────────────────────────────────────────────────────
MODEL_XML        = os.path.join(_HERE, "obstacle_course.xml")
GOAL_X, GOAL_Y   = 8.5, 0.5
START_X, START_Y = 0.5, 0.5
DT               = 0.002
CTRL_HZ          = 20
CTRL_DT          = 1.0 / CTRL_HZ
FRAMES_DIR       = os.path.join(_HERE, "depth_frames")
LOGS_DIR         = os.path.join(_HERE, "logs")

V_CRUISE    = 0.90   # m/s  cruise speed
V_AVOID     = 0.20   # m/s  while turning
OMEGA_AVOID = 1.00   # rad/s

# ── ANSI ──────────────────────────────────────────────────────────────────────
R, G, Y, B, M, C, W = (
    "\033[91m", "\033[92m", "\033[93m",
    "\033[94m", "\033[95m", "\033[96m", "\033[97m",
)
RS, BD = "\033[0m", "\033[1m"

# ── Module logger ─────────────────────────────────────────────────────────────
logger = logging.getLogger("seraph.avoid_demo")

# ── Logging setup ─────────────────────────────────────────────────────────────
def setup_logging(log_level_str: str = "INFO") -> None:
    os.makedirs(LOGS_DIR, exist_ok=True)
    log_file = os.path.join(LOGS_DIR, "seraph.log")

    root = logging.getLogger()
    root.setLevel(logging.DEBUG)   

    fmt = logging.Formatter(
        "%(asctime)s [%(name)s] %(levelname)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    fh = logging.handlers.RotatingFileHandler(
        log_file, maxBytes=5 * 1024 * 1024, backupCount=3, encoding="utf-8"
    )
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)

    ch = logging.StreamHandler(sys.stdout)
    numeric_level = getattr(logging, log_level_str.upper(), logging.WARNING)
    ch.setLevel(numeric_level)
    ch.setFormatter(fmt)

    root.addHandler(fh)
    root.addHandler(ch)

    logger.info("Logging initialised → %s  (console level=%s)",
                log_file, log_level_str.upper())

# ── Frame saving ──────────────────────────────────────────────────────────────
def save_frame(rgb, depth, step, label="", detections=None):
    if not _MPL or rgb is None or depth is None:
        return None

    if detections:
        try:
            import cv2
            _COLOUR_BGR = {
                "red":     (30,  30,  220),
                "green":   (30,  200, 30),
                "blue":    (220, 80,  30),
                "unknown": (180, 180, 180),
            }
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            for det in detections:
                x1, y1, x2, y2 = det.bbox
                col   = _COLOUR_BGR.get(det.colour, (180, 180, 180))
                dist_s = f"{det.distance_m:.2f}m" if not (det.distance_m != det.distance_m) else "??"
                lbl   = f"{det.class_name} {dist_s}"
                cv2.rectangle(bgr, (x1, y1), (x2, y2), col, 2)
                cv2.putText(bgr, lbl, (x1, max(y1 - 6, 10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        except Exception:
            pass

    os.makedirs(FRAMES_DIR, exist_ok=True)
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].imshow(rgb)
    ax[0].set_title(f"RGB {label}")
    ax[0].axis("off")
    im = ax[1].imshow(np.clip(depth, 0, 5), cmap="plasma_r", vmin=0, vmax=5)
    ax[1].set_title("Depth (m)")
    ax[1].axis("off")
    plt.colorbar(im, ax=ax[1], fraction=0.046)
    plt.tight_layout()
    p = os.path.join(FRAMES_DIR, f"frame_{step:05d}.png")
    plt.savefig(p, dpi=80)
    plt.close(fig)
    return p

# ── Main simulation loop ──────────────────────────────────────────────────────
def run(duration=60.0, speed=1):
    print(f"\n{BD}{'=' * 60}{RS}")
    print(f"  SERAPH — Continuous Proactive Obstacle Avoidance Demo")
    print(f"{'=' * 60}")
    print(f"  Navigation : {M}SLAM-Only + Proactive Depth Avoidance{RS}")
    print(f"  Speed      : {speed}× real-time")
    print(f"  Depth frames → {FRAMES_DIR}")
    print(f"  Log file   → {os.path.join(LOGS_DIR, 'seraph.log')}")
    print(f"{'=' * 60}\n")

    logger.info("Session start: duration=%.1fs  speed=%d", duration, speed)

    model    = mujoco.MjModel.from_xml_path(MODEL_XML)
    data     = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, height=480, width=640)
    mujoco.mj_resetData(model, data)
    for _ in range(500):
        mujoco.mj_step(model, data)

    lidar     = Lidar(model, data, "lidar_site", 360, 5.0)
    depth_cam = DepthCamera(model, data, renderer, "front_camera",
                            fov_y=60.0, img_width=640, img_height=480,
                            yolo_model="yolov8n.pt", yolo_conf=0.15)
    odometry  = Odometry(model, data,
                         "left_wheel_joint", "right_wheel_joint", 0.0625, 0.295)
    odometry.reset_pose(START_X, START_Y, 0.0)

    # Strictly use SLAM
    slam       = SLAMMapper(map_size_pixels=200, map_size_meters=10.0, inflation_radius=0.3)
    slam_map   = np.zeros((200, 200), dtype=np.uint8)
    slam_pose  = (START_X, START_Y, 0.0)

    goal_calc  = GoalBearingCalculator(GOAL_X, GOAL_Y, threshold=0.35)
    vfh        = VFHPlanner(200, 10.0, threshold_high=0.45, threshold_low=0.10,
                            v_max=V_CRUISE, v_min=V_AVOID)
    pursuit    = VisionPursuitController(v_max=V_CRUISE, v_min=V_AVOID,
                                         estop_dist=0.22, slow_start_dist=1.2,
                                         nudge_blend_dist=0.7)
    drive      = DiffDriveController(0.295, 0.0625, -20.0, 20.0)
    tracker    = MetricsTracker((START_X, START_Y), (GOAL_X, GOAL_Y))

    goal_done    = [False]
    last_ctrl_t  = [data.time]
    ctrl_i       = [0]
    last_frame_t = [-2.0]

    cov_hdr = f"{'cov%':>5}  "
    print(f"  {'t':>5}  {'x':>5} {'y':>5}  {'fwd':>5}  "
          f"{'v':>5} {'ω':>6}  {'state':<10} {'cam':<8}  "
          f"{cov_hdr}{'goal':>6}  {'detections'}")
    print("  " + "─" * 95)

    with mjv.launch_passive(model, data) as viewer:
        viewer.cam.type      = mujoco.mjtCamera.mjCAMERA_FREE
        viewer.cam.lookat[:] = [4.5, 0.5, 0.0]
        viewer.cam.distance  = 6.5
        viewer.cam.azimuth   = 90.0
        viewer.cam.elevation = -55.0

        while viewer.is_running() and data.time < duration:
            t0 = time.perf_counter()
            for _ in range(speed):
                mujoco.mj_step(model, data)

            if data.time - last_ctrl_t[0] < CTRL_DT:
                viewer.sync()
                continue

            last_ctrl_t[0] = data.time
            step = ctrl_i[0]
            ctrl_i[0] += 1

            # ── Sensors ───────────────────────────────────────────────────────
            ls   = lidar.get_scan()
            fwd  = ls["min_forward_dist"]
            side = ls["min_side_dist"]
            nudge = ls["heading_nudge"]

            # ── Depth camera + continuous object detection ────────────────────
            dc         = depth_cam.update(fwd, side)
            detections = dc["detections"]
            cam_name   = "ACTIVE"

            if (data.time - last_frame_t[0]) >= 1.0:
                fname = save_frame(
                    dc["rgb_frame"], dc["depth_frame"], step,
                    label=f"t={data.time:.1f}s fwd={fwd:.2f}m",
                    detections=detections,
                )
                last_frame_t[0] = data.time
                if fname:
                    logger.info("[CAM] ACTIVE saved frame_%05d.png", step)

            # ── Detections: console print + logger ────────────────────────────
            det_summary = ""
            if detections:
                parts = []
                for d in detections[:3]:
                    dist_s = f"{d.distance_m:.2f}m" if d.distance_m == d.distance_m else "??m"
                    parts.append(f"{d.class_name}@{dist_s}(bear={d.bearing_rad:+.2f})")
                det_summary = "  ".join(parts)

            # ── Odometry + SLAM ───────────────────────────────────────────────
            odom      = odometry.update()
            slam_map, slam_pose, inflated = slam.update(ls["distances"].tolist(), odom)
            pose    = slam_pose
            nav_map = inflated
            cov_pct = float(np.sum(slam_map > 0)) * 100.0 / slam_map.size

            gi   = goal_calc.calculate(pose)
            gb   = gi["bearing_rad"]
            done = gi["goal_reached"]
            if done and not goal_done[0]:
                goal_done[0] = True
                logger.info("GOAL REACHED at t=%.2f s", data.time)

            # ── Continuous Proactive Navigation ───────────────────────────────
            v, w = V_CRUISE, 0.0
            nav_state_str = f"{G}NAVIGATING{RS}"

            if goal_done[0]:
                v, w = 0.0, 0.0
            elif ls["emergency_stop"]:
                v = 0.0
                w = OMEGA_AVOID if nudge >= 0 else -OMEGA_AVOID
                nav_state_str = f"{R}ESTOP{RS}"
            else:
                # 1. Base SLAM-VFH Planner
                vfh_cmd = vfh.compute(nav_map, pose, gb)
                safe = pursuit.compute(ls, vfh_cmd)
                v = safe["v_final"]
                w = safe["omega_final"]

                # 2. Wall Repulsion
                min_left = ls.get("min_left_dist", 5.0)
                min_right = ls.get("min_right_dist", 5.0)
                if min_left < 0.6:
                    w -= 0.8
                    v *= 0.8
                    nav_state_str = f"{Y}WALL AVOID{RS}"
                if min_right < 0.6:
                    w += 0.8
                    v *= 0.8
                    nav_state_str = f"{Y}WALL AVOID{RS}"

                # 3. Proactive Object Avoidance
                valid_dets = [d for d in detections if not np.isnan(d.distance_m) and d.distance_m < 3.0]
                if valid_dets:
                    nearest = min(valid_dets, key=lambda d: d.distance_m)
                    dist = nearest.distance_m
                    bear = nearest.bearing_rad
                    
                    # Slow down proportionally
                    v_scale = max(0.3, min(1.0, dist / 2.5))
                    v *= v_scale

                    # Steer away from object
                    steer_force = 1.0 / max(dist, 0.5)
                    if bear > 0.05:
                        w -= steer_force
                        nav_state_str = f"{C}OBJ AVOID{RS}"
                    elif bear < -0.05:
                        w += steer_force
                        nav_state_str = f"{C}OBJ AVOID{RS}"
                
                # Cap the velocities
                v = np.clip(v, 0.0, V_CRUISE)
                w = np.clip(w, -2.0, 2.0)

            # ── Actuators ─────────────────────────────────────────────────────
            if not goal_done[0]:
                drive.apply(data, v, w)
            else:
                data.ctrl[0] = data.ctrl[1] = 0.0

            # ── Metrics ───────────────────────────────────────────────────────
            tracker.update(pose, data.time, ls, gi, slam_map=slam_map)

            # ── HUD (every 3rd step) ──────────────────────────────────────────
            px = pose[0]
            if   1.8 < px < 3.3:   note = f"{R}≈RED   box{RS}"
            elif 3.8 < px < 5.2:   note = f"{G}≈GREEN box{RS}"
            elif 5.8 < px < 7.2:   note = f"{B}≈BLUE  box{RS}"
            elif goal_done[0]:      note = f"{BD}{G}★ GOAL!{RS}"
            elif ls["emergency_stop"]: note = f"{R}⚠ ESTOP{RS}"
            else:                   note = ""

            cam_col = f"{M}{cam_name:<8}{RS}"

            if step % 3 == 0:
                cov_col = f"{cov_pct:5.1f}%  "
                det_col = (f"{C}{det_summary}{RS}" if det_summary else "")
                print(f"  {data.time:5.1f}  {pose[0]:5.2f} {pose[1]:5.2f}  "
                      f"{fwd:5.2f}  {v:5.3f} {w:+6.3f}  "
                      f"{nav_state_str:<10} {cam_col}  "
                      f"{cov_col}{gi['distance_m']:6.2f}m  {note}  {det_col}")

            if goal_done[0]:
                print(f"\n  {BD}{G}*** GOAL at t={data.time:.2f}s ***{RS}\n")

            viewer.sync()
            if speed == 1:
                sl = DT * speed - (time.perf_counter() - t0)
                if sl > 0:
                    time.sleep(sl)

    logger.info("Session end — viewer closed.")
    print(f"\n  {BD}Viewer closed.{RS}")
    tracker.print_report(slam_map=slam_map)

# ── Entry point ───────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(
        description="SERAPH Avoidance Demo with Continuous Proactive Object Detection"
    )
    ap.add_argument("--duration",  type=float, default=60.0,
                    help="Simulation duration in seconds (default 60)")
    ap.add_argument("--speed",     type=int,   default=3,
                    help="Simulation speed multiplier (default 3)")
    ap.add_argument("--log-level", type=str,   default="WARNING",
                    choices=["DEBUG", "INFO", "WARNING", "ERROR"],
                    help="Console log level (file always gets DEBUG)")
    args = ap.parse_args()

    setup_logging(args.log_level)
    run(args.duration, speed=args.speed)


if __name__ == "__main__":
    main()
