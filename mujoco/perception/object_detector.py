#!/usr/bin/env python3
"""
perception/object_detector.py — YOLOv8n Semantic Object Detector
=================================================================

Pipeline per frame
------------------
1. Run YOLOv8n (ultralytics) inference on the RGB frame.
2. For each detection bbox, classify colour (red / green / blue) by sampling
   mean RGB of the crop — matches obstacle_course.xml RGBA materials.
3. Fuse with depth frame: median depth inside bbox → metric distance (m).
4. Compute horizontal bearing via pinhole model (+ve = left, -ve = right).
5. If YOLO finds nothing, fall back to OpenCV HSV colour-mask blob detection.
6. Log every detection via Python ``logging`` (file + console handlers).

Dependencies
------------
  ultralytics  :  pip install ultralytics   (downloads yolov8n.pt on first run)
  opencv-python:  pulled in by ultralytics automatically
  numpy        :  already required
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

logger = logging.getLogger("seraph.object_detector")

# ── Optional heavy deps ───────────────────────────────────────────────────────
try:
    from ultralytics import YOLO as _YOLO
    _YOLO_OK = True
except ImportError:
    _YOLO_OK = False
    logger.warning("ultralytics not installed — pip install ultralytics. "
                   "Colour-segmentation fallback will be used.")

try:
    import cv2 as _cv2
    _CV2_OK = True
except ImportError:
    _cv2 = None
    _CV2_OK = False
    logger.warning("opencv-python not available — blob detection disabled.")


# ── Detection result dataclass ────────────────────────────────────────────────
@dataclass
class Detection:
    """One detected object in a single camera frame."""
    class_name:   str    # "red_box" | "green_box" | "blue_box" | "obstacle"
    colour:       str    # "red" | "green" | "blue" | "unknown"
    bbox:         Tuple[int, int, int, int]  # (x1, y1, x2, y2) pixels
    centroid:     Tuple[int, int]            # (cx, cy) pixels
    distance_m:   float  # median metric depth inside bbox  (NaN if unavailable)
    bearing_rad:  float  # robot-frame: +ve = left, -ve = right, 0 = dead-ahead
    confidence:   float  # YOLO conf, or colour-mask area fraction [0, 1]
    source:       str    # "yolo" | "colour"

    def to_log_str(self) -> str:
        dist_s  = f"{self.distance_m:.2f}m" if not _nan(self.distance_m) else "??m"
        bbox_s  = tuple(int(v) for v in self.bbox)
        return (
            f"{self.class_name:<12} conf={self.confidence:.2f}  "
            f"dist={dist_s}  bear={self.bearing_rad:+.3f}rad  "
            f"bbox={bbox_s}  src={self.source}"
        )


def _nan(v) -> bool:
    try:
        return np.isnan(float(v))
    except (TypeError, ValueError):
        return False


# ── HSV colour ranges (OpenCV: H 0-180, S 0-255, V 0-255) ───────────────────
# Calibrated for obstacle_course.xml materials:
#   box_red   rgba="0.90 0.18 0.10"
#   box_green rgba="0.10 0.75 0.20"
#   box_blue  rgba="0.10 0.35 0.95"
_HSV_RANGES = {
    "red":   [((0,   100, 60), (12,  255, 255)),
              ((165, 100, 60), (180, 255, 255))],
    "green": [((50,  100, 60), (85,  255, 255))],
    "blue":  [((100, 100, 60), (130, 255, 255))],
}

_CLASS_MAP = {
    "red":     "red_box",
    "green":   "green_box",
    "blue":    "blue_box",
    "unknown": "obstacle",
}

_MIN_BLOB_AREA = 300   # px² — ignore tiny noise blobs


# ── Main class ────────────────────────────────────────────────────────────────
class ObjectDetector:
    """
    YOLOv8n-based object detector with depth fusion.

    Parameters
    ----------
    model_path   : Path to YOLOv8n weights.  "yolov8n.pt" triggers auto-download.
    fov_y        : Camera vertical FOV in degrees (matches MuJoCo camera fovy).
    img_width    : Expected image width  (pixels).
    img_height   : Expected image height (pixels).
    conf_thresh  : Minimum YOLO confidence to consider a detection.
    """

    def __init__(
        self,
        model_path:  str   = "yolov8n.pt",
        fov_y:       float = 60.0,
        img_width:   int   = 640,
        img_height:  int   = 480,
        conf_thresh: float = 0.15,
    ):
        self.fov_y       = fov_y
        self.img_w       = img_width
        self.img_h       = img_height
        self.conf_thresh = conf_thresh

        # Pinhole focal length (pixels) from FOV
        fov_x_rad = 2.0 * np.arctan(
            np.tan(np.radians(fov_y) / 2.0) * (img_width / img_height)
        )
        self.focal_x = (img_width / 2.0) / np.tan(fov_x_rad / 2.0)

        # Load YOLO model
        self._model = None
        if _YOLO_OK:
            try:
                self._model = _YOLO(model_path)
                logger.info("YOLOv8n loaded from '%s'", model_path)
            except Exception as exc:
                logger.warning("YOLO load failed (%s) — falling back to colour.", exc)

    # ── Public API ────────────────────────────────────────────────────────────

    def detect(
        self,
        rgb_frame:   np.ndarray,
        depth_frame: Optional[np.ndarray] = None,
    ) -> List[Detection]:
        """
        Run detection on *rgb_frame* (H×W×3, uint8) and fuse with *depth_frame*.

        Returns a list of :class:`Detection` objects sorted by ascending distance.
        All detections are logged at INFO level.
        """
        if rgb_frame is None or rgb_frame.size == 0:
            return []

        # 1. Try YOLOv8n
        detections: List[Detection] = []
        if self._model is not None:
            detections = self._detect_yolo(rgb_frame, depth_frame)

        # 2. Fallback: colour segmentation
        if not detections:
            detections = self._detect_colour(rgb_frame, depth_frame)

        # 3. Sort by distance (NaN last)
        detections.sort(key=lambda d: d.distance_m if not _nan(d.distance_m) else 1e9)

        # 4. Log
        if detections:
            logger.info("[OBJ DET] %d object(s) detected this frame", len(detections))
            for det in detections:
                logger.info("  [DETECT] %s", det.to_log_str())
        else:
            logger.debug("[OBJ DET] No objects detected this frame")

        return detections

    # ── YOLO pipeline ─────────────────────────────────────────────────────────

    def _detect_yolo(self, rgb: np.ndarray, depth: Optional[np.ndarray]) -> List[Detection]:
        """Run YOLOv8n; classify each bbox by colour; fuse depth."""
        dets: List[Detection] = []
        try:
            results = self._model.predict(rgb, conf=self.conf_thresh, verbose=False)
        except Exception as exc:
            logger.warning("YOLO inference error: %s", exc)
            return dets

        for r in results:
            if r.boxes is None:
                continue
            for box in r.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                conf = float(box.conf[0])

                # Crop patch; skip empty
                patch = rgb[max(0, y1):min(self.img_h, y2),
                            max(0, x1):min(self.img_w, x2)]
                if patch.size == 0:
                    continue

                colour     = self._dominant_colour_rgb(patch)
                class_name = _CLASS_MAP.get(colour, "obstacle")
                cx, cy     = (x1 + x2) // 2, (y1 + y2) // 2
                bearing    = self._bearing(cx)
                dist       = self._depth_at(depth, x1, y1, x2, y2)

                dets.append(Detection(
                    class_name=class_name, colour=colour,
                    bbox=(x1, y1, x2, y2), centroid=(cx, cy),
                    distance_m=dist, bearing_rad=bearing,
                    confidence=conf, source="yolo",
                ))
        return dets

    # ── Colour-segmentation fallback ──────────────────────────────────────────

    def _detect_colour(self, rgb: np.ndarray, depth: Optional[np.ndarray]) -> List[Detection]:
        """HSV colour-mask blob detection — no ML required."""
        if not _CV2_OK:
            return []

        dets: List[Detection] = []
        bgr = _cv2.cvtColor(rgb, _cv2.COLOR_RGB2BGR)
        hsv = _cv2.cvtColor(bgr, _cv2.COLOR_BGR2HSV)

        for colour, ranges in _HSV_RANGES.items():
            # Build combined mask for this colour
            mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
            for (lo, hi) in ranges:
                mask |= _cv2.inRange(hsv, np.array(lo), np.array(hi))

            # Morphological cleanup
            kernel = _cv2.getStructuringElement(_cv2.MORPH_ELLIPSE, (5, 5))
            mask   = _cv2.morphologyEx(mask, _cv2.MORPH_OPEN,  kernel)
            mask   = _cv2.morphologyEx(mask, _cv2.MORPH_CLOSE, kernel)

            # Connected components
            num_labels, labels, stats, _ = _cv2.connectedComponentsWithStats(mask)
            for lbl in range(1, num_labels):
                area = stats[lbl, _cv2.CC_STAT_AREA]
                if area < _MIN_BLOB_AREA:
                    continue

                x1 = stats[lbl, _cv2.CC_STAT_LEFT]
                y1 = stats[lbl, _cv2.CC_STAT_TOP]
                w  = stats[lbl, _cv2.CC_STAT_WIDTH]
                h  = stats[lbl, _cv2.CC_STAT_HEIGHT]
                x2, y2  = x1 + w, y1 + h
                cx, cy  = x1 + w // 2, y1 + h // 2
                bearing = self._bearing(cx)
                dist    = self._depth_at(depth, x1, y1, x2, y2)
                conf    = float(area) / (self.img_w * self.img_h)  # area fraction

                dets.append(Detection(
                    class_name=_CLASS_MAP[colour], colour=colour,
                    bbox=(x1, y1, x2, y2), centroid=(cx, cy),
                    distance_m=dist, bearing_rad=bearing,
                    confidence=min(1.0, conf * 30.0),   # scale to [0, 1] range
                    source="colour",
                ))
        return dets

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _dominant_colour_rgb(self, patch: np.ndarray) -> str:
        """Return "red" / "green" / "blue" / "unknown" from mean RGB of a crop."""
        mean   = patch.reshape(-1, 3).mean(axis=0).astype(float)  # [R, G, B]
        total  = mean.sum()
        if total < 20:
            return "unknown"
        ratios = mean / total
        thresholds = [0.45, 0.45, 0.40]   # R, G, B min ratio
        colours    = ["red", "green", "blue"]
        idx        = int(np.argmax(ratios))
        return colours[idx] if ratios[idx] >= thresholds[idx] else "unknown"

    def _bearing(self, cx: int) -> float:
        """
        Horizontal bearing (rad) from pixel cx.
        Positive = object is to the LEFT of centre,
        Negative = object is to the RIGHT.
        (Matches obstacle_course.xml camera xyaxes convention.)
        """
        return float(-np.arctan2(cx - self.img_w / 2.0, self.focal_x))

    def _depth_at(
        self,
        depth: Optional[np.ndarray],
        x1: int, y1: int, x2: int, y2: int,
    ) -> float:
        """Median metric depth inside the bbox; NaN if unavailable."""
        if depth is None:
            return float("nan")
        region = depth[max(0, y1):min(self.img_h, y2),
                       max(0, x1):min(self.img_w, x2)]
        valid = region[np.isfinite(region) & (region > 0.05) & (region < 20.0)]
        if valid.size == 0:
            return float("nan")
        return float(np.median(valid))

    def draw_detections(
        self,
        rgb_frame:  np.ndarray,
        detections: List[Detection],
    ) -> np.ndarray:
        """
        Return a copy of *rgb_frame* with bounding boxes and labels drawn.
        Requires opencv-python.
        """
        if not _CV2_OK or rgb_frame is None:
            return rgb_frame

        _COLOUR_BGR = {
            "red":     (30,  30,  220),
            "green":   (30,  200, 30),
            "blue":    (220, 80,  30),
            "unknown": (180, 180, 180),
        }
        out = rgb_frame.copy()
        bgr = _cv2.cvtColor(out, _cv2.COLOR_RGB2BGR)

        for det in detections:
            x1, y1, x2, y2 = det.bbox
            colour_bgr      = _COLOUR_BGR.get(det.colour, (180, 180, 180))
            dist_s          = f"{det.distance_m:.2f}m" if not _nan(det.distance_m) else "??m"
            label           = f"{det.class_name} {dist_s} c={det.confidence:.2f}"

            _cv2.rectangle(bgr, (x1, y1), (x2, y2), colour_bgr, 2)
            _cv2.putText(bgr, label, (x1, max(y1 - 6, 10)),
                         _cv2.FONT_HERSHEY_SIMPLEX, 0.45, colour_bgr, 1,
                         _cv2.LINE_AA)

        return _cv2.cvtColor(bgr, _cv2.COLOR_BGR2RGB)


# ── Self-test ─────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s")
    print("=" * 60)
    print("ObjectDetector — colour-segmentation self-test")
    print("=" * 60)

    # Synthetic 640×480 RGB image with three coloured squares
    img  = np.zeros((480, 640, 3), dtype=np.uint8)
    img[100:200, 50:150]   = [229, 46, 26]   # red square   (left)
    img[100:200, 270:370]  = [26, 191, 51]   # green square (centre)
    img[100:200, 490:590]  = [26, 89, 242]   # blue square  (right)

    # Synthetic depth: 1.5 m in the red region, 2.0 m green, 3.0 m blue
    depth = np.full((480, 640), 5.0, dtype=float)
    depth[100:200, 50:150]  = 1.5
    depth[100:200, 270:370] = 2.0
    depth[100:200, 490:590] = 3.0

    det = ObjectDetector(conf_thresh=0.10)
    results = det.detect(img, depth)

    print(f"\nDetected {len(results)} object(s):")
    for r in results:
        print(f"  {r.to_log_str()}")

    assert len(results) == 3, f"Expected 3 blobs, got {len(results)}"
    colours_found = {r.colour for r in results}
    assert colours_found == {"red", "green", "blue"}, f"Missing colours: {colours_found}"
    print("\n[PASS] All 3 boxes detected with correct colours.")
    print("=" * 60)
