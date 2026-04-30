#!/usr/bin/env python3
"""
verify_sensors.py -- Sensor & scene checks for seraph_warehouse.xml

  0.1  RGB-D camera renders depth images
  0.2  LiDAR site position is correct
  0.3  AMR starts at (0.5, 0.5) facing goal direction
  0.4  Overhead camera shows full scene

Usage:
  python verify_sensors.py              # run all checks
  python verify_sensors.py --save-imgs  # also write PNG files
  python verify_sensors.py --check 0.1  # run a single check
"""

import argparse
import math
import os
import struct
import sys
import zlib

import numpy as np

try:
    import mujoco
except ImportError:
    sys.exit("mujoco Python package not found.  pip install mujoco")

MODEL_PATH = os.path.join(os.path.dirname(__file__), "seraph_warehouse.xml")

# ---- Expected constants ----------------------------------------------------
START_XY         = np.array([0.5, 0.5])
START_Z          = 0.1375            # wheel_radius + chassis_half_h
GOAL_XY          = np.array([6.5, 0.5])
# LiDAR scan-plane z:  base_link(0.1375) + lidar_body(0.075) + site(0.025)
LIDAR_Z_EXPECTED = START_Z + 0.075 + 0.025   # 0.2375 m
Z_TOL            = 0.005   # 5 mm tolerance

IMG_H, IMG_W = 480, 640

PASS = "PASS"
FAIL = "FAIL"


# ---- Minimal PNG writer (no external deps) ---------------------------------
def _save_png(path, img):
    """Write uint8 (H,W,3) RGB or (H,W) grey array as a lossless PNG."""
    h, w   = img.shape[:2]
    colour = 2 if img.ndim == 3 else 0   # RGB=2, grey=0

    def _chunk(tag, data):
        crc = struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        return struct.pack(">I", len(data)) + tag + data + crc

    raw = b"".join(b"\x00" + img[r].tobytes() for r in range(h))
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n")
        f.write(_chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, colour, 0, 0, 0)))
        f.write(_chunk(b"IDAT", zlib.compress(raw, 6)))
        f.write(_chunk(b"IEND", b""))


def hr(c="-", w=60):
    print(c * w)


# ---- 0.1  RGB-D depth rendering --------------------------------------------
def check_rgbd(model, data, save=False):
    hr("=")
    print("0.1  RGB-D Camera -- depth rendering")
    hr()

    renderer = mujoco.Renderer(model, height=IMG_H, width=IMG_W)
    mujoco.mj_forward(model, data)
    renderer.update_scene(data, camera="front_camera")

    # RGB frame
    rgb = renderer.render()   # (H, W, 3) uint8
    rgb_ok = rgb.shape == (IMG_H, IMG_W, 3) and int(rgb.max()) > 0
    print("  RGB  : shape=%s  max=%3d  [%s]" % (rgb.shape, int(rgb.max()),
                                                  PASS if rgb_ok else FAIL))

    # Depth frame
    renderer.enable_depth_rendering()
    depth = renderer.render()   # (H, W) float32, metres
    renderer.disable_depth_rendering()

    # MuJoCo background pixels land at zfar*extent (not inf) — exclude them
    # so the normalization isn't dominated by the far-clip sky value.
    far_clip  = model.vis.map.zfar * model.stat.extent
    scene_mask = depth < 0.99 * far_clip   # True = real geometry pixel
    finite_pct = scene_mask.mean() * 100
    if scene_mask.any():
        d_near = float(depth[scene_mask].min())
        d_far  = float(depth[scene_mask].max())
    else:
        d_near = d_far = float("nan")

    depth_ok = finite_pct > 50 and math.isfinite(d_near) and d_near < 10.0
    print("  Depth: shape=%s  scene=%.1f%%  range [%.2f to %.2f] m  [%s]" % (
        depth.shape, finite_pct, d_near, d_far, PASS if depth_ok else FAIL))

    if save:
        _save_png("check_rgb.png", rgb)
        if scene_mask.any():
            span = max(d_far - d_near, 1e-6)
            grey = np.clip((depth - d_near) / span, 0, 1)
            grey[~scene_mask] = 1.0   # background → white
        else:
            grey = np.zeros_like(depth)
        _save_png("check_depth.png", (grey * 255).astype(np.uint8))
        print("  Saved: check_rgb.png  check_depth.png")

    renderer.close()
    ok = rgb_ok and depth_ok
    print("  => %s\n" % (PASS if ok else FAIL))
    return ok


# ---- 0.2  LiDAR site world-frame position ----------------------------------
def check_lidar(model, data):
    hr("=")
    print("0.2  LiDAR site -- world-frame position")
    hr()

    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "lidar_site")
    if site_id < 0:
        print("  site 'lidar_site' not found  [%s]\n" % FAIL)
        return False

    mujoco.mj_forward(model, data)
    pos = data.site_xpos[site_id].copy()

    z_err  = abs(pos[2] - LIDAR_Z_EXPECTED)
    xy_err = float(np.linalg.norm(pos[:2] - START_XY))

    z_ok  = z_err  < Z_TOL
    xy_ok = xy_err < Z_TOL

    print("  lidar_site world pos : x=%.4f  y=%.4f  z=%.4f m" % (
        pos[0], pos[1], pos[2]))
    print("  expected             : x=%.4f  y=%.4f  z=%.4f m" % (
        START_XY[0], START_XY[1], LIDAR_Z_EXPECTED))
    print("  z error = %.1f mm   xy error = %.1f mm" % (
        z_err * 1e3, xy_err * 1e3))
    print("  z  [%s]   xy [%s]" % (PASS if z_ok else FAIL,
                                    PASS if xy_ok else FAIL))

    ok = z_ok and xy_ok
    print("  => %s\n" % (PASS if ok else FAIL))
    return ok


# ---- 0.3  AMR start pose ---------------------------------------------------
def check_start_pose(model, data):
    hr("=")
    print("0.3  AMR start pose -- (0.5, 0.5) facing goal")
    hr()

    base_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
    if base_id < 0:
        print("  body 'base_link' not found  [%s]\n" % FAIL)
        return False

    mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)

    pos  = data.xpos[base_id].copy()
    quat = data.xquat[base_id].copy()   # (w, x, y, z)

    # Extract yaw from quaternion
    w, x, y, z = quat
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))

    # Expected heading: start -> goal_site
    dxy = GOAL_XY - START_XY
    yaw_goal = math.atan2(float(dxy[1]), float(dxy[0]))
    yaw_err  = abs(math.atan2(math.sin(yaw - yaw_goal),
                               math.cos(yaw - yaw_goal)))

    pos_ok  = (abs(pos[0] - START_XY[0]) < 0.01 and
               abs(pos[1] - START_XY[1]) < 0.01 and
               abs(pos[2] - START_Z)     < Z_TOL)
    head_ok = yaw_err < math.radians(5)   # within 5 deg

    print("  Position : x=%.4f  y=%.4f  z=%.4f m  [%s]  (expected 0.5 0.5 %.4f)" % (
        pos[0], pos[1], pos[2], PASS if pos_ok else FAIL, START_Z))
    print("  Yaw      : %.2f deg  (goal heading %.2f deg, error %.2f deg)  [%s]" % (
        math.degrees(yaw), math.degrees(yaw_goal),
        math.degrees(yaw_err), PASS if head_ok else FAIL))

    ok = pos_ok and head_ok
    print("  => %s\n" % (PASS if ok else FAIL))
    return ok


# ---- helpers: world (x,y) -> image pixel for the overhead camera -----------
# Camera at world (3, 0, 10), looking straight down, fovy=80 deg.
# Perspective projection (square pixels, standard OpenGL convention):
#   f  = (H/2) / tan(fovy/2) / cam_z   [px per world-metre at floor depth]
#   col = (wx - cam_x) * f + W/2
#   row = -(wy - cam_y) * f + H/2
_CAM_WX = 3.0
_CAM_WY = 0.0
_CAM_Z  = 10.0
_FOVY   = 80.0
_F = (IMG_H / 2.0) / (math.tan(math.radians(_FOVY / 2.0)) * _CAM_Z)  # px/m

def _world_to_px(wx, wy):
    """Return (col, row) image pixel for world floor point (wx, wy)."""
    col = int(round((wx - _CAM_WX) * _F + IMG_W / 2.0))
    row = int(round(-(wy - _CAM_WY) * _F + IMG_H / 2.0))
    return col, row


# ---- 0.4  Overhead camera --------------------------------------------------
def check_overhead(model, data, save=False):
    hr("=")
    print("0.4  Overhead camera -- full scene visibility")
    hr()

    cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "overhead")
    if cam_id < 0:
        print("  camera 'overhead' not found in model  [%s]\n" % FAIL)
        return False

    renderer = mujoco.Renderer(model, height=IMG_H, width=IMG_W)
    mujoco.mj_forward(model, data)
    renderer.update_scene(data, camera="overhead")
    rgb = renderer.render()   # (H, W, 3) uint8
    renderer.close()

    print("  Frame     : %dx%d px" % (rgb.shape[1], rgb.shape[0]))

    # ---- Robot: sample 20x20 patch at expected pixel position and
    #            verify it differs from bare floor by >= 25 in any channel.
    rc, rr = _world_to_px(START_XY[0], START_XY[1])
    in_frame = 10 <= rc < IMG_W - 10 and 10 <= rr < IMG_H - 10
    if in_frame:
        robot_patch = rgb[rr-10:rr+10, rc-10:rc+10].astype(float)
        floor_patch = rgb[20:40, 20:40].astype(float)             # bare floor
        diff = abs(robot_patch.mean(axis=(0, 1)) - floor_patch.mean(axis=(0, 1)))
        robot_ok = float(diff.max()) > 25.0
        print("  Robot px=(%d,%d)  color diff from floor=%.1f  [%s]" % (
            rc, rr, float(diff.max()), PASS if robot_ok else FAIL))
    else:
        robot_ok = False
        print("  Robot pixel (%d,%d) out of frame  [%s]" % (rc, rr, FAIL))

    # ---- Goal marker: flat red cylinder (radius 0.30 m) at goal position.
    #     Search 40x40 px patch; red channel should dominate by >= 20.
    gc, gr = _world_to_px(GOAL_XY[0], GOAL_XY[1])
    in_frame_g = 20 <= gc < IMG_W - 20 and 20 <= gr < IMG_H - 20
    if in_frame_g:
        goal_patch = rgb[gr-20:gr+20, gc-20:gc+20].astype(float)
        r_mean = float(goal_patch[:, :, 0].mean())
        g_mean = float(goal_patch[:, :, 1].mean())
        b_mean = float(goal_patch[:, :, 2].mean())
        # Goal marker is red — red channel must dominate by >= 20
        goal_ok = (r_mean - max(g_mean, b_mean)) > 20.0
        print("  Goal  px=(%d,%d)  RGB=(%.0f,%.0f,%.0f)  [%s]" % (
            gc, gr, r_mean, g_mean, b_mean, PASS if goal_ok else FAIL))
    else:
        goal_ok = False
        print("  Goal pixel (%d,%d) out of frame  [%s]" % (gc, gr, FAIL))

    if save:
        _save_png("check_overhead.png", rgb)
        print("  Saved: check_overhead.png")

    ok = robot_ok and goal_ok
    print("  => %s\n" % (PASS if ok else FAIL))
    return ok


# ---- Main ------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--save-imgs", action="store_true",
                    help="Write PNG images for visual inspection")
    ap.add_argument("--check", choices=["0.1", "0.2", "0.3", "0.4"],
                    help="Run a single check only")
    args = ap.parse_args()

    print("\nLoading: %s\n" % MODEL_PATH)
    model = mujoco.MjModel.from_xml_path(MODEL_PATH)
    data  = mujoco.MjData(model)
    mujoco.mj_resetData(model, data)

    checks = {
        "0.1": lambda: check_rgbd(model, data, save=args.save_imgs),
        "0.2": lambda: check_lidar(model, data),
        "0.3": lambda: check_start_pose(model, data),
        "0.4": lambda: check_overhead(model, data, save=args.save_imgs),
    }
    labels = {
        "0.1": "RGB-D depth rendering",
        "0.2": "LiDAR site position",
        "0.3": "AMR start pose (0.5,0.5) -> goal",
        "0.4": "Overhead camera full-scene",
    }

    run_keys = [args.check] if args.check else list(checks)
    results  = {k: checks[k]() for k in run_keys}

    hr("=")
    print("Summary")
    hr()
    all_pass = True
    for k in run_keys:
        ok = results[k]
        if not ok:
            all_pass = False
        print("  [%s]  %s  %s" % (PASS if ok else FAIL, k, labels[k]))
    hr("=")
    if all_pass:
        print("All checks PASSED.\n")
    else:
        print("One or more checks FAILED -- see details above.\n")
        sys.exit(1)


if __name__ == "__main__":
    main()
