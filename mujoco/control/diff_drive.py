"""
control/diff_drive.py
=====================
Task 8 – Differential Drive Controller

Converts (v, ω) to individual wheel angular velocities and writes them
to the MuJoCo actuator control array.

Kinematics
----------
  left_vel  = (v - ω × d/2) / r
  right_vel = (v + ω × d/2) / r

  d = 0.295 m   wheel separation (centre-to-centre)
  r = 0.0625 m  wheel radius

  Positive ω → CCW (left turn) → left wheel slower than right.

Actuator mapping
----------------
  data.ctrl[0] → left  wheel [rad/s]
  data.ctrl[1] → right wheel [rad/s]

Both values are clipped to [-20, 20] rad/s before writing.
"""

import numpy as np

WHEEL_SEPARATION_M = 0.295
WHEEL_RADIUS_M     = 0.0625
CTRL_MIN           = -20.0
CTRL_MAX           =  20.0


class DiffDriveController:
    """
    Parameters
    ----------
    wheel_sep    : float – track width d (m)
    wheel_radius : float – wheel radius r (m)
    ctrl_min     : float – actuator lower limit (rad/s)
    ctrl_max     : float – actuator upper limit (rad/s)
    ctrl_indices : (int, int) – (left_idx, right_idx) into data.ctrl
    """

    def __init__(
        self,
        wheel_sep:    float = WHEEL_SEPARATION_M,
        wheel_radius: float = WHEEL_RADIUS_M,
        ctrl_min:     float = CTRL_MIN,
        ctrl_max:     float = CTRL_MAX,
        ctrl_indices: tuple = (0, 1),
    ):
        self.d          = wheel_sep
        self.r          = wheel_radius
        self.ctrl_min   = ctrl_min
        self.ctrl_max   = ctrl_max
        self.left_idx   = ctrl_indices[0]
        self.right_idx  = ctrl_indices[1]

    # ── Core kinematics (no MuJoCo dependency) ────────────────────────────
    def velocities(self, v: float, omega: float) -> tuple:
        """Return (left_rad_s, right_rad_s) clipped to [ctrl_min, ctrl_max]."""
        half_d = self.d / 2.0
        left_vel  = float(np.clip((v - omega * half_d) / self.r,
                                  self.ctrl_min, self.ctrl_max))
        right_vel = float(np.clip((v + omega * half_d) / self.r,
                                  self.ctrl_min, self.ctrl_max))
        return left_vel, right_vel

    # ── MuJoCo write ──────────────────────────────────────────────────────
    def apply(self, data, v: float, omega: float) -> dict:
        """
        Compute wheel velocities and write to data.ctrl.

        Returns dict: left_vel, right_vel, v_actual, omega_actual.
        """
        left_vel, right_vel = self.velocities(v, omega)
        data.ctrl[self.left_idx]  = left_vel
        data.ctrl[self.right_idx] = right_vel

        v_actual     = (right_vel + left_vel) * self.r / 2.0
        omega_actual = (right_vel - left_vel) * self.r / self.d
        return {
            "left_vel":     left_vel,
            "right_vel":    right_vel,
            "v_actual":     round(v_actual,     6),
            "omega_actual": round(omega_actual, 6),
        }


# ── Stand-alone smoke tests ───────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    ctrl = DiffDriveController()
    ok   = lambda b: "[PASS]" if b else "[FAIL]"
    sep  = "=" * 60
    print(sep)
    print("Diff Drive Controller — Self-Test")
    print(sep)

    # T1: straight – both wheels equal
    l, r = ctrl.velocities(0.5, 0.0)
    exp  = 0.5 / WHEEL_RADIUS_M
    t1   = abs(l - exp) < 1e-9 and abs(r - exp) < 1e-9
    print(f"\n[T1] v=0.5,ω=0  → L={l:.4f} R={r:.4f}  {ok(t1)}")

    # T2: CCW spin – right > left
    l, r = ctrl.velocities(0.0, 1.0)
    t2   = r > l
    print(f"[T2] v=0,ω=+1   → L={l:.4f} R={r:.4f}  {ok(t2)}")

    # T3: CW spin – left > right
    l, r = ctrl.velocities(0.0, -1.0)
    t3   = l > r
    print(f"[T3] v=0,ω=-1   → L={l:.4f} R={r:.4f}  {ok(t3)}")

    # T4: saturation high
    l, r = ctrl.velocities(5.0, 0.0)
    t4   = l == CTRL_MAX and r == CTRL_MAX
    print(f"[T4] v=5 sat    → L={l:.1f} R={r:.1f}  {ok(t4)}")

    # T5: saturation low
    l, r = ctrl.velocities(-5.0, 0.0)
    t5   = l == CTRL_MIN and r == CTRL_MIN
    print(f"[T5] v=-5 sat   → L={l:.1f} R={r:.1f}  {ok(t5)}")

    # T6: apply() with mock data
    class _D:
        ctrl = [0.0, 0.0]
    res = ctrl.apply(_D(), 0.4, 0.0)
    t6  = abs(res["v_actual"] - 0.4) < 1e-6 and abs(res["omega_actual"]) < 1e-6
    print(f"[T6] apply()    → v_act={res['v_actual']:.4f}  {ok(t6)}")

    all_ok = all([t1, t2, t3, t4, t5, t6])
    print(f"\n{sep}")
    print("All tests PASSED." if all_ok else "Some FAILED.")
    print(sep)
    sys.exit(0 if all_ok else 1)
