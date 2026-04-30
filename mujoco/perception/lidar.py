import numpy as np
import mujoco


class Lidar:
    def __init__(self, model, data, site_name="lidar_site", num_rays=360, max_range=5.0):
        self.model     = model
        self.data      = data
        self.site_name = site_name
        self.site_id   = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site_name)
        self.num_rays  = num_rays
        self.max_range = max_range
        self.angles    = np.linspace(0, 2 * np.pi, num_rays, endpoint=False)

    def get_scan(self):
        ranges = np.zeros(self.num_rays)
        pos    = self.data.site_xpos[self.site_id]
        mat    = self.data.site_xmat[self.site_id].reshape(3, 3)

        for i, angle in enumerate(self.angles):
            ray_dir       = np.array([np.cos(angle), np.sin(angle), 0.0])
            world_ray_dir = mat @ ray_dir
            dist = mujoco.mj_ray(self.model, self.data, pos, world_ray_dir,
                                 None, 1, -1, None)
            if dist < 0 or dist > self.max_range:
                dist = self.max_range
            ranges[i] = dist

        # ── Forward cone (±30°) ────────────────────────────────────────────────
        front_idx        = list(range(0, 31)) + list(range(330, 360))
        min_forward_dist = float(np.min(ranges[front_idx]))
        emergency_stop   = bool(min_forward_dist < 0.4)

        # ── Speed scale (0→1 over 0.4 m … 2.0 m) ─────────────────────────────
        speed_scale = float(np.clip((min_forward_dist - 0.4) / 1.6, 0.0, 1.0))

        # ── Heading nudge: which side is clearer (±30°…±90°) ──────────────────
        avg_left  = float(np.mean(ranges[30:91]))
        avg_right = float(np.mean(ranges[270:331]))
        nudge     = (avg_left - avg_right) / self.max_range   # +ve = steer left

        # ── Separate left / right side distances (±60°…±120°) ─────────────────
        min_left_dist  = float(np.min(ranges[60:121]))   # 60°–120° (left side)
        min_right_dist = float(np.min(ranges[240:301]))  # 240°–300° (right side)
        min_side_dist  = float(min(min_left_dist, min_right_dist))

        return {
            "distances":       ranges,
            "min_forward_dist": min_forward_dist,
            "min_side_dist":    min_side_dist,
            "min_left_dist":    min_left_dist,
            "min_right_dist":   min_right_dist,
            "emergency_stop":   emergency_stop,
            "speed_scale":      speed_scale,
            "heading_nudge":    nudge,
        }

    def test(self):
        result = self.get_scan()
        print("\n--- LiDAR Scan ---")
        print(f"Min forward : {result['min_forward_dist']:.3f} m")
        print(f"Min left    : {result['min_left_dist']:.3f} m")
        print(f"Min right   : {result['min_right_dist']:.3f} m")
        print(f"E-stop      : {result['emergency_stop']}")
        print(f"Speed scale : {result['speed_scale']:.3f}")
        print(f"Nudge       : {result['heading_nudge']:.3f} (+ve = veer left)")
        return result
