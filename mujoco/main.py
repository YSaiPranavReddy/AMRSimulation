#!/usr/bin/env python3
"""
main.py — SERAPH Bug2 + SLAM Hybrid Architecture
================================================

Implements the 3-Layer Hybrid collision avoidance architecture:
  Layer 1: SLAM Map + Global Goal (implicit via GoalBearing)
  Layer 2: Bug2 State Machine (GO_TO_GOAL / WALL_FOLLOW)
  Layer 3: Safety Enforcer (Emergency stop, drift limits)

Run:
  conda run -n myenv python mujoco/main.py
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

from perception.lidar               import Lidar
from perception.depth_cam           import DepthCamera
from perception.odometry            import Odometry
from perception.slam_mapper         import SLAMMapper
from planning.goal_bearing          import GoalBearingCalculator
from planning.bug2_state_machine    import Bug2StateMachine
from control.wall_follower          import WallFollower
from control.safety_enforcer        import SafetyEnforcer
from control.diff_drive             import DiffDriveController
from metrics.tracker                import MetricsTracker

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

# ── ANSI ──────────────────────────────────────────────────────────────────────
R, G, Y, B, M, C, W = (
    "\033[91m", "\033[92m", "\033[93m",
    "\033[94m", "\033[95m", "\033[96m", "\033[97m",
)
RS, BD = "\033[0m", "\033[1m"

logger = logging.getLogger("seraph.main")

def setup_logging(log_level_str: str = "INFO") -> None:
    os.makedirs(LOGS_DIR, exist_ok=True)
    log_file = os.path.join(LOGS_DIR, "seraph.log")
    root = logging.getLogger()
    root.setLevel(logging.DEBUG)   
    fmt = logging.Formatter("%(asctime)s [%(name)s] %(levelname)s: %(message)s", datefmt="%H:%M:%S")

    fh = logging.handlers.RotatingFileHandler(log_file, maxBytes=5 * 1024 * 1024, backupCount=3, encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)

    ch = logging.StreamHandler(sys.stdout)
    numeric_level = getattr(logging, log_level_str.upper(), logging.WARNING)
    ch.setLevel(numeric_level)
    ch.setFormatter(fmt)

    root.addHandler(fh)
    root.addHandler(ch)
    logger.info("Logging initialised → %s", log_file)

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
                dist_s = f"{det.distance_m:.2f}m" if not np.isnan(det.distance_m) else "??"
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

def run(duration=60.0, speed=1):
    print(f"\n{BD}{'=' * 60}{RS}")
    print(f"  SERAPH — Bug2 + SLAM Hybrid Architecture")
    print(f"{'=' * 60}")
    print(f"  Navigation : {M}Bug2 State Machine + Safety Enforcer{RS}")
    print(f"  Speed      : {speed}× real-time")
    print(f"{'=' * 60}\n")

    logger.info("Session start: duration=%.1fs  speed=%d", duration, speed)

    model    = mujoco.MjModel.from_xml_path(MODEL_XML)
    data     = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, height=480, width=640)
    mujoco.mj_resetData(model, data)
    for _ in range(500):
        mujoco.mj_step(model, data)

    # ── 1. Instantiate modules ──
    lidar           = Lidar(model, data, "lidar_site", 360, 5.0)
    depth_cam       = DepthCamera(model, data, renderer, "front_camera",
                                  fov_y=60.0, img_width=640, img_height=480,
                                  yolo_model="yolov8n.pt", yolo_conf=0.15)
    odometry        = Odometry(model, data, "left_wheel_joint", "right_wheel_joint", 0.0625, 0.295)
    odometry.reset_pose(START_X, START_Y, 0.0)

    slam            = SLAMMapper(map_size_pixels=200, map_size_meters=10.0, inflation_radius=0.3)
    goal_calc       = GoalBearingCalculator(GOAL_X, GOAL_Y, threshold=0.35)
    
    wall_follower   = WallFollower(target_dist=0.5)
    bug2            = Bug2StateMachine(start_pos=(START_X, START_Y), goal_pos=(GOAL_X, GOAL_Y), wall_follower=wall_follower)
    safety_enforcer = SafetyEnforcer()
    
    drive           = DiffDriveController(0.295, 0.0625, -20.0, 20.0)
    tracker         = MetricsTracker((START_X, START_Y), (GOAL_X, GOAL_Y))

    goal_done    = [False]
    last_ctrl_t  = [data.time]
    ctrl_i       = [0]
    last_frame_t = [-2.0]
    slam_map     = np.zeros((200, 200), dtype=np.uint8)

    print(f"  {'t':>5}  {'x':>5} {'y':>5}  {'fwd':>5}  "
          f"{'v':>5} {'ω':>6}  {'state':<12} {'cam':<8}  "
          f"{'cov%':>5}  {'goal':>6}  {'detections'}")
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

            # ── 7-STEP PIPELINE ──
            
            # Step 1: LiDAR
            ls = lidar.get_scan()
            
            # Step 2: Odometry & SLAM
            odom = odometry.update()
            slam_map, pose, _ = slam.update(ls["distances"].tolist(), odom)
            cov_pct = float(np.sum(slam_map > 0)) * 100.0 / slam_map.size
            
            # Goal check
            gi = goal_calc.calculate(pose)
            if gi["goal_reached"] and not goal_done[0]:
                goal_done[0] = True
                logger.info("GOAL REACHED at t=%.2f s", data.time)

            if goal_done[0]:
                v_raw, w_raw, state_name = 0.0, 0.0, "GOAL"
                dc = depth_cam.update(active=False)
            else:
                # Step 3: Bug2 State Machine
                v_raw, w_raw, state_name = bug2.update(pose, gi, ls, CTRL_DT)
                
                # Step 4: YOLOv8n + Depth Cam (Active in WALL_FOLLOW)
                is_wall_follow = (state_name == "WALL_FOLLOW")
                dc = depth_cam.update(active=is_wall_follow)

            # Step 5: Safety Enforcer
            v_safe, w_safe = safety_enforcer.apply(v_raw, w_raw, ls)
            
            # Step 6: Diff Drive
            drive.apply(data, v_safe, w_safe)
            
            # Step 7: Metrics Tracker
            tracker.update(pose, data.time, ls, gi, slam_map=slam_map)

            # ── Detections processing & HUD ──
            detections = dc["detections"]
            det_summary = ""
            if detections:
                parts = []
                for d in detections[:3]:
                    dist_s = f"{d.distance_m:.2f}m" if not np.isnan(d.distance_m) else "??m"
                    parts.append(f"{d.class_name}@{dist_s}(bear={d.bearing_rad:+.2f})")
                det_summary = "  ".join(parts)

            if dc["is_active"] and (data.time - last_frame_t[0]) >= 1.0:
                fname = save_frame(
                    dc["rgb_frame"], dc["depth_frame"], step,
                    label=f"t={data.time:.1f}s state={state_name}",
                    detections=detections,
                )
                last_frame_t[0] = data.time
                if fname:
                    logger.info("[CAM] ACTIVE saved frame_%05d.png", step)

            if step % 3 == 0:
                state_col = f"{G}{state_name:<12}{RS}" if state_name == "GO_TO_GOAL" else f"{Y}{state_name:<12}{RS}"
                if gi["goal_reached"]: state_col = f"{BD}{G}GOAL!       {RS}"
                elif ls["emergency_stop"]: state_col = f"{R}ESTOP       {RS}"
                
                cam_col = f"{M}ACTIVE  {RS}" if dc["is_active"] else "IDLE    "
                det_col = f"{C}{det_summary}{RS}" if det_summary else ""
                
                print(f"  {data.time:5.1f}  {pose[0]:5.2f} {pose[1]:5.2f}  "
                      f"{ls['min_forward_dist']:5.2f}  {v_safe:5.3f} {w_safe:+6.3f}  "
                      f"{state_col} {cam_col}  "
                      f"{cov_pct:5.1f}%  {gi['distance_m']:6.2f}m  {det_col}")

            viewer.sync()
            if speed == 1:
                sl = DT * speed - (time.perf_counter() - t0)
                if sl > 0: time.sleep(sl)

    logger.info("Session end — viewer closed.")
    print(f"\n  {BD}Viewer closed.{RS}")
    tracker.print_report(slam_map=slam_map)

def main():
    ap = argparse.ArgumentParser(description="SERAPH Bug2 Hybrid Demo")
    ap.add_argument("--duration",  type=float, default=60.0, help="Simulation duration")
    ap.add_argument("--speed",     type=int,   default=3,    help="Simulation speed multiplier")
    ap.add_argument("--log-level", type=str,   default="WARNING", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    args = ap.parse_args()

    setup_logging(args.log_level)
    run(args.duration, speed=args.speed)

if __name__ == "__main__":
    main()
