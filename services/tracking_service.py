import cv2
import numpy as np
from typing import Tuple, Optional
from models import TrackingConfig

class TrackingService:
    def __init__(
        self,
        config: TrackingConfig,
        in_size: Tuple[int, int],
        out_size: Tuple[int, int],
        vertical_reel: bool = False,
        rule_of_thirds: bool = True
    ):
        self.config = config
        self.in_w, self.in_h = in_size
        self.out_w, self.out_h = out_size
        self.vertical_reel = vertical_reel
        self.rule_of_thirds = rule_of_thirds
        self.tracker = None
        self.current_bbox: Optional[Tuple[int, int, int, int]] = None
        self.smooth_cx = float(self.in_w // 2)
        self.smooth_cy = float(self.in_h // 2)

        # Optical-flow global camera shake state
        self.prev_gray: Optional[np.ndarray] = None
        self.cam_dx = 0.0
        self.cam_dy = 0.0
        self.cam_da = 0.0
        self.smooth_dx = 0.0
        self.smooth_dy = 0.0
        self.smooth_da = 0.0

    def _focal_point(
        self,
        bbox: Tuple[int, int, int, int],
        eye_pt: Optional[Tuple[int, int]] = None
    ) -> Tuple[float, float]:
        if eye_pt is not None:
            return float(eye_pt[0]), float(eye_pt[1])
        bx, by, bw, bh = bbox
        return bx + bw / 2.0, by + (bh * 0.35 if self.rule_of_thirds else bh * 0.50)

    def initialize(
        self,
        first_frame: np.ndarray,
        initial_eye: Optional[Tuple[int, int]] = None
    ) -> None:
        small = cv2.resize(first_frame, (320, 180))
        self.prev_gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        if not self.config.enabled:
            return
        self.tracker = cv2.TrackerCSRT_create()
        bx, by, bw, bh = self.config.initial_bbox
        x, y = max(0, min(self.in_w - 10, bx)), max(0, min(self.in_h - 10, by))
        w, h = max(10, min(self.in_w - x, bw)), max(10, min(self.in_h - y, bh))
        self.current_bbox = (x, y, w, h)
        self.tracker.init(first_frame, self.current_bbox)
        fx, fy = self._focal_point(self.current_bbox, initial_eye)
        self.smooth_cx, self.smooth_cy = fx, fy

    def _stabilize_camera_motion(self, frame: np.ndarray) -> np.ndarray:
        small = cv2.resize(frame, (320, 180))
        curr_gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        if self.prev_gray is None or self.prev_gray.shape != curr_gray.shape:
            self.prev_gray = curr_gray
            return frame

        pts_prev = cv2.goodFeaturesToTrack(
            self.prev_gray, maxCorners=160, qualityLevel=0.01, minDistance=20, blockSize=5
        )
        if pts_prev is not None and len(pts_prev) >= 8:
            pts_curr, status, _ = cv2.calcOpticalFlowPyrLK(self.prev_gray, curr_gray, pts_prev, None)
            valid_prev = pts_prev[status == 1]
            valid_curr = pts_curr[status == 1]
            if len(valid_prev) >= 6:
                m, _ = cv2.estimateAffinePartial2D(valid_prev, valid_curr, method=cv2.RANSAC, ransacReprojThreshold=3.0)
                if m is not None:
                    sx = self.in_w / 320.0
                    sy = self.in_h / 180.0
                    dx = float(m[0, 2]) * sx
                    dy = float(m[1, 2]) * sy
                    da = float(np.arctan2(m[1, 0], m[0, 0]))

                    # Accumulate raw camera trajectory & heavily smooth it (gimbal inertia)
                    self.cam_dx += dx
                    self.cam_dy += dy
                    self.cam_da += da
                    self.smooth_dx = 0.94 * self.smooth_dx + 0.06 * self.cam_dx
                    self.smooth_dy = 0.94 * self.smooth_dy + 0.06 * self.cam_dy
                    self.smooth_da = 0.94 * self.smooth_da + 0.06 * self.cam_da

                    corr_x = np.clip(self.smooth_dx - self.cam_dx, -self.in_w * 0.05, self.in_w * 0.05)
                    corr_y = np.clip(self.smooth_dy - self.cam_dy, -self.in_h * 0.05, self.in_h * 0.05)
                    corr_a = np.clip(self.smooth_da - self.cam_da, -0.05, 0.05)

                    cx, cy = self.in_w / 2.0, self.in_h / 2.0
                    rot = cv2.getRotationMatrix2D((cx, cy), np.degrees(corr_a), 1.04)
                    rot[0, 2] += corr_x
                    rot[1, 2] += corr_y
                    self.prev_gray = curr_gray
                    return cv2.warpAffine(
                        frame, rot, (self.in_w, self.in_h),
                        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
                    )

        self.prev_gray = curr_gray
        return frame

    def reacquire_with_yolo(self, frame: np.ndarray, yolo_model) -> None:
        if yolo_model is None:
            return
        h, w = frame.shape[:2]
        best_box, best_area = None, 0
        for res in yolo_model.predict(frame, imgsz=416, conf=0.35, verbose=False):
            for box in res.boxes:
                if int(box.cls[0]) == 8:
                    continue
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                bw, bh = max(10, x2 - x1), max(10, y2 - y1)
                if bw * bh > best_area:
                    best_area = bw * bh
                    best_box = (max(0, x1), max(0, y1), min(w - x1, bw), min(h - y1, bh))
        if best_box is not None:
            self.tracker = cv2.TrackerCSRT_create()
            self.current_bbox = best_box
            self.tracker.init(frame, best_box)

    def process_frame(
        self,
        frame: np.ndarray,
        detected_eye: Optional[Tuple[int, int]] = None
    ) -> np.ndarray:
        # 1. Cancel global diver hand-shake & surge via optical flow
        stab_frame = self._stabilize_camera_motion(frame)

        # 2. Update CSRT tracker with deadband + heavy virtual-gimbal damping (eliminates box jitter)
        if self.tracker is not None:
            ok, box = self.tracker.update(stab_frame)
            if ok:
                self.current_bbox = (int(box[0]), int(box[1]), int(box[2]), int(box[3]))
                tx, ty = self._focal_point(self.current_bbox, detected_eye)
                err_x = tx - self.smooth_cx
                err_y = ty - self.smooth_cy

                # Ignore tiny fin/mantle-ripple box jitter (< 14px); glide smoothly on real movement
                deadband = 14.0
                if abs(err_x) > deadband:
                    self.smooth_cx += 0.04 * (err_x - np.sign(err_x) * deadband)
                if abs(err_y) > deadband:
                    self.smooth_cy += 0.04 * (err_y - np.sign(err_y) * deadband)

        if self.vertical_reel:
            crop_h = int(self.in_h / (self.config.crop_zoom if self.tracker else 1.0))
            crop_w = int(crop_h * (self.out_w / self.out_h))
        elif self.tracker is not None:
            crop_w = int(self.in_w / self.config.crop_zoom)
            crop_h = int(self.in_h / self.config.crop_zoom)
        else:
            return cv2.resize(stab_frame, (self.out_w, self.out_h), interpolation=cv2.INTER_LANCZOS4)

        anchor = 0.35 if (self.rule_of_thirds and self.tracker is not None) else 0.50
        x1 = int(max(0, min(self.in_w - crop_w, round(self.smooth_cx) - crop_w // 2)))
        y1 = int(max(0, min(self.in_h - crop_h, round(self.smooth_cy - crop_h * anchor))))
        cropped = stab_frame[y1:y1 + crop_h, x1:x1 + crop_w]
        return cv2.resize(cropped, (self.out_w, self.out_h), interpolation=cv2.INTER_LANCZOS4)
