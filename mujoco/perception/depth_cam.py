import logging
import numpy as np
import mujoco

from perception.object_detector import ObjectDetector

logger = logging.getLogger("seraph.depth_cam")


class DepthCamera:
    """
    Event-triggered depth + RGB camera with integrated YOLOv8n object detection.

    States
    ------
    0 = IDLE       : not capturing
    1 = ACTIVATED  : obstacle entered forward zone  (LiDAR fwd < 2 m)
    2 = TRACKING   : obstacle is alongside          (fwd clear, side close)

    When active, every call to :meth:`update` captures an RGB + depth frame,
    runs :class:`ObjectDetector`, and returns detections in the result dict.
    """

    def __init__(
        self,
        model, data, renderer,
        cam_name:    str   = "front_cam",
        fov_y:       float = 60.0,
        img_width:   int   = 640,
        img_height:  int   = 480,
        yolo_model:  str   = "yolov8n.pt",
        yolo_conf:   float = 0.15,
    ):
        self.model    = model
        self.data     = data
        self.renderer = renderer
        self.cam_name = cam_name
        self.cam_id   = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
        self.fov_y    = fov_y
        self.img_w    = img_width
        self.img_h    = img_height

        self.min_height  = 0.02   # ignore floor
        self.max_height  = 0.5    # ignore ceiling
        self.robot_width = 0.35   # AMR chassis width (m)

        self.state = 0  # 0=IDLE, 1=ACTIVATED, 2=TRACKING

        # Object detector (YOLOv8n + colour fallback)
        try:
            self.detector = ObjectDetector(
                model_path=yolo_model,
                fov_y=fov_y,
                img_width=img_width,
                img_height=img_height,
                conf_thresh=yolo_conf,
            )
            logger.info("ObjectDetector initialised (model=%s, conf=%.2f)",
                        yolo_model, yolo_conf)
        except Exception as exc:
            self.detector = None
            logger.warning("ObjectDetector init failed: %s", exc)

    # ── Public API ─────────────────────────────────────────────────────────────

    def update(self, active: bool = True) -> dict:
        """
        Event-triggered capture and detection. Returns a dict with:
          is_active, rgb_frame, depth_frame, obstacle_info,
          state_id, detections (List[Detection])
        """
        self.state = 1 if active else 0
        is_active = active
        event = None

        rgb_frame   = None
        depth_frame = None
        detections  = []
        obstacle_info = {
            "dist": None, "width": None,
            "side_clearance": None, "can_pass": None, "nearest_pt": None,
        }

        if is_active:
            rgb_frame, depth_frame = self.get_rgb_depth()

            # ── Geometric analysis ─────────────────────────────────────────
            h, w = depth_frame.shape
            center_region = depth_frame[h // 2 - 20:h // 2 + 20, w // 4:3 * w // 4]
            zfar   = self.model.vis.map.zfar * self.model.stat.extent
            valid  = center_region[center_region < zfar * 0.99]

            if len(valid) > 0:
                dist = float(np.min(valid))
                obstacle_info["dist"] = dist

                # Approximate width via pinhole
                fov_x_rad = 2 * np.arctan(
                    np.tan(np.radians(self.fov_y) / 2) * (w / h)
                )
                row       = depth_frame[h // 2, :]
                obs_px    = int(np.sum(row < zfar * 0.99))
                obs_width = (obs_px / w) * (2 * dist * np.tan(fov_x_rad / 2))
                obstacle_info["width"]     = float(obs_width)
                obstacle_info["nearest_pt"] = (dist, 0.0, self.max_height / 2)

            if self.state == 2:
                obstacle_info["side_clearance"] = float(lidar_side)
                obstacle_info["can_pass"] = bool(lidar_side > self.robot_width / 2.0 + 0.1)

            # ── Object detection ───────────────────────────────────────────
            if self.detector is not None:
                try:
                    detections = self.detector.detect(rgb_frame, depth_frame)
                except Exception as exc:
                    logger.warning("detector.detect() failed: %s", exc)
                    detections = []

        if event:
            logger.info("[DEPTH CAM] state transition → %s (event=%s)",
                        ["IDLE", "ACTIVATED", "TRACKING"][self.state], event)

        return {
            "is_active":     is_active,
            "rgb_frame":     rgb_frame,
            "depth_frame":   depth_frame,
            "obstacle_info": obstacle_info,
            "event":         event,
            "state_id":      self.state,
            "detections":    detections,
        }

    # ── Camera capture ─────────────────────────────────────────────────────────

    def get_rgb_depth(self):
        """Capture and return (rgb_uint8, depth_metric_m)."""
        # RGB
        self.renderer.disable_depth_rendering()
        self.renderer.update_scene(self.data, camera=self.cam_name)
        rgb_image = self.renderer.render()

        # Depth (raw → metric)
        self.renderer.enable_depth_rendering()
        self.renderer.update_scene(self.data, camera=self.cam_name)
        depth_raw = self.renderer.render()

        extent        = self.model.stat.extent
        near          = self.model.vis.map.znear * extent
        far           = self.model.vis.map.zfar  * extent
        depth_metric  = near / (1.0 - depth_raw * (1.0 - near / far))

        return rgb_image, depth_metric

    # ── Legacy helpers (unchanged) ─────────────────────────────────────────────

    def get_obstacle_points(self):
        self.renderer.enable_depth_rendering()
        self.renderer.update_scene(self.data, camera=self.cam_name)
        depth_raw = self.renderer.render()

        extent        = self.model.stat.extent
        near          = self.model.vis.map.znear * extent
        far           = self.model.vis.map.zfar  * extent
        depth_metric  = near / (1.0 - depth_raw * (1.0 - near / far))

        height, width = depth_metric.shape
        fov_y_rad     = np.radians(self.fov_y)
        focal_length  = (height / 2.0) / np.tan(fov_y_rad / 2.0)

        x_grid, y_grid = np.meshgrid(np.arange(width), np.arange(height))
        cx, cy         = width / 2.0, height / 2.0

        z_cam = depth_metric
        x_cam = (x_grid - cx) * z_cam / focal_length
        y_cam = (y_grid - cy) * z_cam / focal_length

        points_cam = np.stack([x_cam, y_cam, z_cam], axis=-1).reshape(-1, 3)

        cam_pos = self.data.cam_xpos[self.cam_id]
        cam_mat = self.data.cam_xmat[self.cam_id].reshape(3, 3)
        points_world = (cam_mat @ points_cam.T).T + cam_pos

        valid_h = (points_world[:, 2] > self.min_height) & (points_world[:, 2] < self.max_height)
        valid_d = (z_cam.flatten() < far * 0.99)
        valid   = valid_h & valid_d
        pts     = points_world[valid]

        if len(pts) == 0:
            return np.empty((0, 2))

        bot = self.data.qpos[:3]
        return np.column_stack((pts[:, 0] - bot[0], pts[:, 1] - bot[1]))

    def test_nearest(self):
        pts = self.get_obstacle_points()
        if len(pts) > 0:
            print(f"Nearest obstacle from depth cam: {np.linalg.norm(pts, axis=1).min():.3f} m")
        else:
            print("No valid obstacles detected by depth cam.")
