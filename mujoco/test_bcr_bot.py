#!/usr/bin/env python3
"""
test_bcr_bot.py — BCR Bot MuJoCo model validation

Steps:
  1. Load bcr_bot_mujoco.xml and print topology (bodies / joints / cameras)
  2. Step 100 times and assert robot settles on floor (z ≈ 0.1375 m)
  3. Open passive viewer and drive forward for 4 s

Run:
  python test_bcr_bot.py           # full test + viewer
  python test_bcr_bot.py --no-viewer   # CI / headless mode
"""

import argparse
import os
import sys
import numpy as np

try:
    import mujoco
except ImportError:
    sys.exit("mujoco Python package not found. Install with:  pip install mujoco")

# ──────────────────────────────────────────────────────────────────────────────
MODEL_PATH = os.path.join(os.path.dirname(__file__), "seraph_warehouse.xml")

# Expected base_link height when resting on floor
EXPECTED_Z    = 0.1375   # m
Z_TOLERANCE   = 0.005    # m  (5 mm)

# Test drive: both wheels at this angular velocity [rad/s]
DRIVE_VEL     = 3.0      # rad/s — 3.0 × 0.0625 m = 0.1875 m/s ideal
DRIVE_STEPS   = 2000     # 4 seconds at dt=0.002


# ──────────────────────────────────────────────────────────────────────────────
def hr(char="-", width=60):
    print(char * width)


def test_load():
    hr("=")
    print("BCR Bot MuJoCo - Model Load & Topology")
    hr("=")
    print(f"  XML: {MODEL_PATH}\n")

    model = mujoco.MjModel.from_xml_path(MODEL_PATH)
    data  = mujoco.MjData(model)

    # ── Bodies ──────────────────────────────────────────────────────────────
    print(f"  Bodies  ({model.nbody})")
    hr()
    for i in range(model.nbody):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i) or "<unnamed>"
        print(f"    [{i:2d}]  {name}")

    # ── Joints ──────────────────────────────────────────────────────────────
    jtype_map = {
        mujoco.mjtJoint.mjJNT_FREE:  "free",
        mujoco.mjtJoint.mjJNT_BALL:  "ball",
        mujoco.mjtJoint.mjJNT_SLIDE: "slide",
        mujoco.mjtJoint.mjJNT_HINGE: "hinge",
    }
    print(f"\n  Joints  ({model.njnt})")
    hr()
    for i in range(model.njnt):
        name  = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i) or "<unnamed>"
        jtype = jtype_map.get(model.jnt_type[i], str(model.jnt_type[i]))
        print(f"    [{i:2d}]  {name:<30s}  type={jtype}")

    # ── Actuators ───────────────────────────────────────────────────────────
    print(f"\n  Actuators  ({model.nu})")
    hr()
    for i in range(model.nu):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i) or "<unnamed>"
        print(f"    [{i:2d}]  {name}")

    # ── Cameras ─────────────────────────────────────────────────────────────
    print(f"\n  Cameras  ({model.ncam})")
    hr()
    for i in range(model.ncam):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_CAMERA, i) or "<unnamed>"
        print(f"    [{i:2d}]  {name:<30s}  fovy={model.cam_fovy[i]:.1f} deg")

    # ── Sensors ─────────────────────────────────────────────────────────────
    print(f"\n  Sensors  ({model.nsensor})")
    hr()
    for i in range(model.nsensor):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_SENSOR, i) or "<unnamed>"
        print(f"    [{i:2d}]  {name}")

    # ── Sites ───────────────────────────────────────────────────────────────
    print(f"\n  Sites  ({model.nsite})")
    hr()
    for i in range(model.nsite):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_SITE, i) or "<unnamed>"
        print(f"    [{i:2d}]  {name}")

    print()
    return model, data


def test_settle(model, data, n_steps=500):
    hr("=")
    print(f"BCR Bot MuJoCo - Settle Test ({n_steps} steps, dt={model.opt.timestep:.4f} s)")
    hr("=")

    base_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
    assert base_id >= 0, "body 'base_link' not found in model"

    mujoco.mj_resetData(model, data)

    for _ in range(n_steps):
        mujoco.mj_step(model, data)

    z   = data.xpos[base_id, 2]
    vel = np.linalg.norm(data.qvel[:6])

    print(f"  base_link z       = {z:.6f} m   (expected {EXPECTED_Z:.4f} ± {Z_TOLERANCE:.4f} m)")
    print(f"  base velocity mag = {vel:.6f} m/s  (expect ~0)")

    ok_z   = abs(z - EXPECTED_Z) < Z_TOLERANCE
    ok_vel = vel < 0.10  # residual micro-bounce on wheel cylinders is normal

    if ok_z and ok_vel:
        print("  PASS - robot settled correctly on floor")
    else:
        if not ok_z:
            print(f"  FAIL - z error {abs(z - EXPECTED_Z)*1000:.2f} mm exceeds tolerance {Z_TOLERANCE*1000:.0f} mm")
        if not ok_vel:
            print(f"  FAIL - base still moving at {vel:.4f} m/s after settle")
        sys.exit(1)

    print()
    return True


def run_viewer(model, data):
    import time

    try:
        import mujoco.viewer
    except ImportError:
        print("  mujoco.viewer not available - skipping visual test")
        return

    hr("=")
    print("BCR Bot MuJoCo - Visual / Drive Test")
    hr("=")
    sim_duration = DRIVE_STEPS * model.opt.timestep
    print(f"  Driving forward at {DRIVE_VEL} rad/s for {sim_duration:.1f} s of sim time")
    print("  Close the viewer window to exit.")
    print()

    mujoco.mj_resetData(model, data)
    base_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link")

    # Real-time pacing: run N physics steps then sleep so wall-clock
    # matches simulation time.  5 steps @ 2 ms = 10 ms per viewer frame.
    STEPS_PER_FRAME = 5
    frame_sim_dt    = model.opt.timestep * STEPS_PER_FRAME   # 0.010 s
    step            = 0
    driving         = True

    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.lookat[:] = [0, 0, 0.2]
        viewer.cam.distance  = 2.5
        viewer.cam.elevation = -20

        # Set initial drive command
        data.ctrl[0] = DRIVE_VEL
        data.ctrl[1] = DRIVE_VEL

        while viewer.is_running():
            t0 = time.perf_counter()

            for _ in range(STEPS_PER_FRAME):
                mujoco.mj_step(model, data)
                step += 1

            viewer.sync()

            # Stop driving after sim_duration; robot coasts to a halt
            if driving and step >= DRIVE_STEPS:
                data.ctrl[0] = 0.0
                data.ctrl[1] = 0.0
                driving = False
                x_final = data.xpos[base_id, 0]
                z_final = data.xpos[base_id, 2]
                print(f"  Drive complete:  x={x_final:.3f} m   z={z_final:.3f} m")
                print("  (viewer stays open — close window to exit)")

            # Sleep the remainder of the real-time budget
            elapsed = time.perf_counter() - t0
            slack   = frame_sim_dt - elapsed
            if slack > 0:
                time.sleep(slack)

    print("  Viewer closed.")
    print()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-viewer", action="store_true",
                        help="Skip the visual viewer (headless / CI mode)")
    args = parser.parse_args()

    model, data = test_load()
    test_settle(model, data)

    if not args.no_viewer:
        run_viewer(model, data)

    hr("=")
    print("All tests PASSED.")
    hr("=")


if __name__ == "__main__":
    main()
