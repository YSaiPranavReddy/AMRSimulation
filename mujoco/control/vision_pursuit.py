"""
control/vision_pursuit.py
=========================
Task 7 – Vision-Based Speed Controller

This module wraps the raw (v, ω) output of the VFH+ planner with a safety
layer driven by real-time LiDAR proximity signals.

Pipeline
--------
  LiDAR safety signals
      │  min_forward_dist  – metres to nearest obstacle in front 60° cone
      │  emergency_stop    – True when min_forward_dist < 0.4 m
      │  speed_scale       – [0, 1] linear ramp over [0.4, 2.0] m
      │  heading_nudge     – signed [-1, 1] (positive = left is clearer)
      ▼
  VFH+ commands
      │  v_vfh   [m/s]
      │  ω_vfh   [rad/s]
      ▼
  VisionPursuitController.compute()
      ├─ Emergency stop?  → v=0, ω=spin toward clearer side
      ├─ Speed scaling    → v_scaled = v_vfh × speed_scale
      ├─ Close-obstacle   → blend heading_nudge into ω
      └─ Hard clip        → (v_final, ω_final) in safe range
      ▼
  (v_final [m/s], ω_final [rad/s])

Coordinate convention (consistent with VFH+ and LiDAR modules)
---------------------------------------------------------------
  Positive ω  = counter-clockwise (left turn)
  Negative ω  = clockwise (right turn)
  v ≥ 0 always (no reverse driving)
"""

import numpy as np


# ──────────────────────────────────────────────────────────────────────────────
# Safety / physical limits
# ──────────────────────────────────────────────────────────────────────────────
V_MAX_MS          = 0.50   # m/s  – hard cap on forward speed
V_MIN_MS          = 0.05   # m/s  – minimum speed when moving (avoids stalling)
OMEGA_MAX_RPS     = 1.20   # rad/s – hard cap on angular speed

# LiDAR proximity zones (mirrors values baked into lidar.py for consistency)
ESTOP_DIST_M      = 0.40   # m – below this → emergency stop
SLOW_START_DIST_M = 2.00   # m – above this → full speed allowed

# Close-obstacle nudge blending
NUDGE_BLEND_DIST  = 1.00   # m – start blending heading nudge below this distance
NUDGE_GAIN        = 0.35   # scales LiDAR nudge signal → Δω

# Emergency spin speed
ESTOP_SPIN_OMEGA  = 0.60   # rad/s – spin rate when obstacle is too close


# ──────────────────────────────────────────────────────────────────────────────
class VisionPursuitController:
    """
    Fuses LiDAR safety signals with VFH+ (v, ω) to produce safe wheel commands.

    Parameters
    ----------
    v_max : float
        Hard cap on forward speed (m/s).
    v_min : float
        Minimum non-zero forward speed (m/s).
    omega_max : float
        Hard cap on angular speed magnitude (rad/s).
    estop_dist : float
        Emergency-stop threshold (m).  Should match ``Lidar`` settings.
    slow_start_dist : float
        Distance at which the speed ramp reaches 100% (m).
    nudge_blend_dist : float
        Start blending the side-clearance nudge below this forward distance (m).
    nudge_gain : float
        Proportional gain applied to the LiDAR ``heading_nudge`` signal.
    estop_spin_omega : float
        Angular speed used to spin away from an obstacle during E-stop (rad/s).
    """

    def __init__(
        self,
        v_max:            float = V_MAX_MS,
        v_min:            float = V_MIN_MS,
        omega_max:        float = OMEGA_MAX_RPS,
        estop_dist:       float = ESTOP_DIST_M,
        slow_start_dist:  float = SLOW_START_DIST_M,
        nudge_blend_dist: float = NUDGE_BLEND_DIST,
        nudge_gain:       float = NUDGE_GAIN,
        estop_spin_omega: float = ESTOP_SPIN_OMEGA,
    ):
        self.v_max            = v_max
        self.v_min            = v_min
        self.omega_max        = omega_max
        self.estop_dist       = estop_dist
        self.slow_start_dist  = slow_start_dist
        self.nudge_blend_dist = nudge_blend_dist
        self.nudge_gain       = nudge_gain
        self.estop_spin_omega = estop_spin_omega

    # ──────────────────────────────────────────────────────────────────────────
    # Public API
    # ──────────────────────────────────────────────────────────────────────────

    def compute(
        self,
        lidar_signals: dict,
        vfh_commands:  dict,
    ) -> dict:
        """
        Apply safety layer and return final wheel commands.

        Parameters
        ----------
        lidar_signals : dict
            Output of ``Lidar.get_scan()``.  Required keys:
              - ``min_forward_dist`` : float [m]
              - ``emergency_stop``   : bool
              - ``speed_scale``      : float [0, 1]
              - ``heading_nudge``    : float [-1, 1]  (positive = left clearer)
        vfh_commands : dict
            Output of ``VFHPlanner.compute()``.  Required keys:
              - ``v_desired``     : float [m/s]
              - ``omega_desired`` : float [rad/s]

        Returns
        -------
        dict with keys:
            ``v_final``        : float [m/s]      – safe forward speed
            ``omega_final``    : float [rad/s]     – safe angular speed
            ``emergency_stop`` : bool              – True if E-stop is active
            ``speed_scale``    : float [0, 1]      – applied speed fraction
            ``nudge_applied``  : float             – Δω added from nudge
            ``mode``           : str               – "estop" | "nudge" | "normal"
        """
        min_fwd   = float(lidar_signals["min_forward_dist"])
        e_stop    = bool(lidar_signals["emergency_stop"])
        scale     = float(lidar_signals["speed_scale"])
        nudge_raw = float(lidar_signals["heading_nudge"])

        v_vfh   = float(vfh_commands["v_desired"])
        omega_vfh = float(vfh_commands["omega_desired"])

        # ── Stage 1: Emergency Stop override ──────────────────────────────
        if e_stop:
            v_final, omega_final, nudge_applied, mode = \
                self._handle_estop(nudge_raw)
            return self._make_output(
                v_final, omega_final, True, 0.0, nudge_applied, mode
            )

        # ── Stage 2: Speed scaling from forward LiDAR distance ────────────
        #   speed_scale is already computed by Lidar (linear ramp 0.4→2.0 m)
        #   We apply it to v_vfh, then enforce [v_min, v_max].
        v_scaled = v_vfh * scale

        # ── Stage 3: Blend heading nudge when very close to obstacle ──────
        nudge_applied = 0.0
        if min_fwd < self.nudge_blend_dist:
            nudge_applied = self._compute_nudge(min_fwd, nudge_raw)

        omega_blended = omega_vfh + nudge_applied

        # ── Stage 4: Hard clip to safe range ──────────────────────────────
        v_final     = self._clip_speed(v_scaled)
        omega_final = float(np.clip(omega_blended, -self.omega_max, self.omega_max))

        mode = "nudge" if abs(nudge_applied) > 1e-4 else "normal"

        return self._make_output(v_final, omega_final, False, scale, nudge_applied, mode)

    # ──────────────────────────────────────────────────────────────────────────
    # Internal helpers
    # ──────────────────────────────────────────────────────────────────────────

    def _handle_estop(self, nudge_raw: float) -> tuple:
        """
        Emergency stop: halt forward motion and spin toward the clearer side.

        The spin direction is determined by the LiDAR ``heading_nudge``:
          - positive nudge → left side is clearer → positive ω (CCW)
          - negative nudge → right side is clearer → negative ω (CW)
          - zero nudge     → small default CCW spin to break symmetry

        Returns (v, ω, nudge_applied, mode_str).
        """
        v = 0.0
        if abs(nudge_raw) < 1e-4:
            omega = self.estop_spin_omega   # default: spin CCW
        else:
            omega = float(np.sign(nudge_raw) * self.estop_spin_omega)

        omega = float(np.clip(omega, -self.omega_max, self.omega_max))
        return v, omega, 0.0, "estop"

    def _compute_nudge(self, min_fwd: float, nudge_raw: float) -> float:
        """
        Compute the Δω nudge term.

        Strength increases linearly as min_fwd → estop_dist (zero at
        nudge_blend_dist, maximum at estop_dist).

        Returns Δω [rad/s].
        """
        # Normalise proximity: 0 at nudge_blend_dist, 1 at estop_dist
        proximity = 1.0 - max(
            0.0,
            (min_fwd - self.estop_dist) / (self.nudge_blend_dist - self.estop_dist),
        )
        proximity = float(np.clip(proximity, 0.0, 1.0))
        return float(self.nudge_gain * nudge_raw * proximity)

    def _clip_speed(self, v: float) -> float:
        """
        Clip v to [v_min, v_max] if non-zero, otherwise return 0.

        A tiny speed is treated as a stop command (avoids motor stutter).
        """
        if v < self.v_min * 0.5:
            return 0.0
        return float(np.clip(v, self.v_min, self.v_max))

    @staticmethod
    def _make_output(
        v: float,
        omega: float,
        estop: bool,
        scale: float,
        nudge: float,
        mode: str,
    ) -> dict:
        return {
            "v_final":       round(v, 6),
            "omega_final":   round(omega, 6),
            "emergency_stop": estop,
            "speed_scale":   round(scale, 4),
            "nudge_applied": round(nudge, 6),
            "mode":          mode,
        }


# ──────────────────────────────────────────────────────────────────────────────
# Stand-alone smoke tests
# ──────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys

    def _fake_lidar(fwd_dist: float, nudge: float = 0.0) -> dict:
        """Build a mock lidar_signals dict from a forward distance."""
        e_stop = fwd_dist < ESTOP_DIST_M
        scale  = float(np.clip(
            (fwd_dist - ESTOP_DIST_M) / (SLOW_START_DIST_M - ESTOP_DIST_M), 0.0, 1.0
        ))
        return {
            "min_forward_dist": fwd_dist,
            "emergency_stop":   e_stop,
            "speed_scale":      scale,
            "heading_nudge":    nudge,
        }

    def _fake_vfh(v: float = 0.50, omega: float = 0.0) -> dict:
        return {"v_desired": v, "omega_desired": omega}

    ctrl = VisionPursuitController()

    sep  = "=" * 60
    pass_ = lambda ok: "[PASS]" if ok else "[FAIL]"

    print(sep)
    print("Vision Pursuit Controller — Self-Test")
    print(sep)

    # ── T1: Clear path – full speed, no nudge ─────────────────────────────
    r1 = ctrl.compute(_fake_lidar(3.0), _fake_vfh(0.5, 0.0))
    ok1 = r1["v_final"] == V_MAX_MS and r1["omega_final"] == 0.0 \
          and not r1["emergency_stop"] and r1["mode"] == "normal"
    print(f"\n[T1] Clear path (fwd=3.0 m)")
    print(f"  v={r1['v_final']:.3f}  ω={r1['omega_final']:.3f}  "
          f"mode={r1['mode']}  {pass_(ok1)}")

    # ── T2: Obstacle at 1.2 m – speed scaled, no nudge yet ────────────────
    r2 = ctrl.compute(_fake_lidar(1.2, 0.0), _fake_vfh(0.5, 0.0))
    ok2 = r2["v_final"] < V_MAX_MS and not r2["emergency_stop"]
    print(f"\n[T2] Obstacle at 1.2 m – speed should be reduced")
    print(f"  v={r2['v_final']:.3f}  scale={r2['speed_scale']:.3f}  "
          f"mode={r2['mode']}  {pass_(ok2)}")

    # ── T3: Very close obstacle (0.7 m) – nudge blended in ────────────────
    r3 = ctrl.compute(_fake_lidar(0.7, nudge=0.8), _fake_vfh(0.5, 0.2))
    ok3 = r3["nudge_applied"] > 0.0 and r3["mode"] == "nudge"
    print(f"\n[T3] Close obstacle at 0.7 m, left clearer (nudge=+0.8)")
    print(f"  v={r3['v_final']:.3f}  ω={r3['omega_final']:.3f}  "
          f"nudge_Δω={r3['nudge_applied']:.4f}  mode={r3['mode']}  {pass_(ok3)}")

    # ── T4: Emergency stop – forward motion halted, CCW spin ──────────────
    r4 = ctrl.compute(_fake_lidar(0.3, nudge=0.5), _fake_vfh(0.5, 0.0))
    ok4 = r4["v_final"] == 0.0 and r4["omega_final"] > 0.0 \
          and r4["emergency_stop"] and r4["mode"] == "estop"
    print(f"\n[T4] Emergency stop (fwd=0.3 m, nudge=+0.5 → spin CCW)")
    print(f"  v={r4['v_final']:.3f}  ω={r4['omega_final']:.3f}  "
          f"estop={r4['emergency_stop']}  mode={r4['mode']}  {pass_(ok4)}")

    # ── T5: Emergency stop, right side clearer → CW spin ──────────────────
    r5 = ctrl.compute(_fake_lidar(0.25, nudge=-0.9), _fake_vfh(0.5, 0.0))
    ok5 = r5["v_final"] == 0.0 and r5["omega_final"] < 0.0 and r5["mode"] == "estop"
    print(f"\n[T5] Emergency stop (nudge=-0.9 → spin CW)")
    print(f"  v={r5['v_final']:.3f}  ω={r5['omega_final']:.3f}  "
          f"estop={r5['emergency_stop']}  mode={r5['mode']}  {pass_(ok5)}")

    # ── T6: VFH wants large ω; result must not exceed omega_max ───────────
    r6 = ctrl.compute(_fake_lidar(3.0), _fake_vfh(0.3, 2.5))
    ok6 = abs(r6["omega_final"]) <= OMEGA_MAX_RPS
    print(f"\n[T6] VFH omega=2.5 rad/s must be clipped to {OMEGA_MAX_RPS}")
    print(f"  ω_final={r6['omega_final']:.3f}  {pass_(ok6)}")

    # ── T7: VFH speed=0 (goal reached) → both outputs should be ~0 ────────
    r7 = ctrl.compute(_fake_lidar(2.0), _fake_vfh(0.0, 0.0))
    ok7 = r7["v_final"] == 0.0 and r7["omega_final"] == 0.0
    print(f"\n[T7] VFH stopped (v=0, ω=0) → controller outputs 0")
    print(f"  v={r7['v_final']:.3f}  ω={r7['omega_final']:.3f}  {pass_(ok7)}")

    # ── Summary ───────────────────────────────────────────────────────────
    all_pass = all([ok1, ok2, ok3, ok4, ok5, ok6, ok7])
    print(f"\n{sep}")
    if all_pass:
        print("All Vision Pursuit self-tests PASSED.")
    else:
        print("Some tests FAILED — review output above.")
        sys.exit(1)
    print(sep)
