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
        self.smooth_cx, self.smooth_cy = self.in_w // 2, self.in_h // 2

    def _focal_point(
        self,
        bbox: Tuple[int, int, int, int],
        eye_pt: Optional[Tuple[int, int]] = None
    ) -> Tuple[float, float]:
        if eye_pt is not None:
            return float(eye_pt[0]), float(eye_pt[1])
        bx, by, bw, bh = bbox
        return bx + bw / 2.0, by + (bh * 0.32 if self.rule_of_thirds else bh * 0.50)

    def initialize(
        self,
        first_frame: np.ndarray,
        initial_eye: Optional[Tuple[int, int]] = None
    ) -> None:
        if not self.config.enabled:
            return
        self.tracker = cv2.TrackerCSRT_create()
        bx, by, bw, bh = self.config.initial_bbox
        x, y = max(0, min(self.in_w - 10, bx)), max(0, min(self.in_h - 10, by))
        w, h = max(10, min(self.in_w - x, bw)), max(10, min(self.in_h - y, bh))
        self.current_bbox = (x, y, w, h)
        self.tracker.init(first_frame, self.current_bbox)
        fx, fy = self._focal_point(self.current_bbox, initial_eye)
        self.smooth_cx, self.smooth_cy = int(fx), int(fy)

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
        if self.tracker is not None:
            ok, box = self.tracker.update(frame)
            if ok:
                self.current_bbox = (int(box[0]), int(box[1]), int(box[2]), int(box[3]))
                tx, ty = self._focal_point(self.current_bbox, detected_eye)
                self.smooth_cx = int(0.85 * self.smooth_cx + 0.15 * tx)
                self.smooth_cy = int(0.85 * self.smooth_cy + 0.15 * ty)

        if self.vertical_reel:
            crop_h = int(self.in_h / (self.config.crop_zoom if self.tracker else 1.0))
            crop_w = int(crop_h * (self.out_w / self.out_h))
        elif self.tracker is not None:
            crop_w = int(self.in_w / self.config.crop_zoom)
            crop_h = int(self.in_h / self.config.crop_zoom)
        else:
            return cv2.resize(frame, (self.out_w, self.out_h))

        anchor = 0.33 if (self.rule_of_thirds and self.tracker is not None) else 0.50
        x1 = max(0, min(self.in_w - crop_w, self.smooth_cx - crop_w // 2))
        y1 = max(0, min(self.in_h - crop_h, int(self.smooth_cy - crop_h * anchor)))
        cropped = frame[y1:y1 + crop_h, x1:x1 + crop_w]
        return cv2.resize(cropped, (self.out_w, self.out_h), interpolation=cv2.INTER_LANCZOS4)
