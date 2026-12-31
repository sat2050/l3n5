import os
import shutil
import subprocess
import cv2
import numpy as np
from typing import Tuple, Optional
from models import TrackingConfig
from services.logging_service import LoggingService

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
        self.logger = LoggingService.get_logger("TrackingService")

    def _focal_point(
        self,
        bbox: Tuple[int, int, int, int],
        eye_pt: Optional[Tuple[int, int]] = None
    ) -> Tuple[float, float]:
        if eye_pt is not None:
            return float(eye_pt[0]), float(eye_pt[1])
        bx, by, bw, bh = bbox
        return bx + bw / 2.0, by + (bh * 0.35 if self.rule_of_thirds else bh * 0.50)

    @staticmethod
    def stabilize_clip_file(
        raw_clip_path: str,
        raw_source_with_gyro: Optional[str] = None,
        smoothing: int = 45
    ) -> str:
        logger = LoggingService.get_logger("TrackingService")
        base, _ = os.path.splitext(raw_clip_path)
        stab_out = f"{base}_stab.mp4"

        gyro_bin = shutil.which("gyroflow")
        if gyro_bin and raw_source_with_gyro and os.path.exists(raw_source_with_gyro):
            try:
                out_dir = os.path.dirname(os.path.abspath(raw_clip_path))
                res = subprocess.run(
                    [gyro_bin, raw_clip_path, "--gyro-file", raw_source_with_gyro, "-f", "-o", out_dir],
                    capture_output=True, text=True
                )
                if res.returncode == 0 and os.path.exists(stab_out):
                    logger.info(f"Stabilized via GoPro IMU Gyroflow telemetry -> {os.path.basename(stab_out)}")
                    return stab_out
            except Exception:
                pass

        trf_file = f"{base}.trf"
        try:
            p1 = subprocess.run(
                [
                    "ffmpeg", "-y", "-i", raw_clip_path,
                    "-vf", f"vidstabdetect=shakiness=10:accuracy=15:stepsize=4:result={trf_file.replace(chr(92), '/')}",
                    "-f", "null", "-"
                ],
                capture_output=True, text=True
            )
            if p1.returncode == 0 and os.path.exists(trf_file):
                p2 = subprocess.run(
                    [
                        "ffmpeg", "-y", "-i", raw_clip_path,
                        "-vf", f"vidstabtransform=input={trf_file.replace(chr(92), '/')}:smoothing={smoothing}:maxshift=65:maxangle=0.14:optzoom=2:interpol=bicubic",
                        "-c:v", "libx264", "-crf", "14", "-preset", "ultrafast",
                        "-c:a", "copy", stab_out
                    ],
                    capture_output=True, text=True
                )
                if os.path.exists(trf_file):
                    os.remove(trf_file)
                if p2.returncode == 0 and os.path.exists(stab_out):
                    logger.info(f"Stabilized via FFmpeg 2-pass vidstab -> {os.path.basename(stab_out)}")
                    return stab_out
        except Exception as e:
            logger.warning(f"vidstab unavailable ({e}); proceeding with raw cut.")
        return raw_clip_path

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
        self.smooth_cx, self.smooth_cy = fx, fy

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
                err_x = tx - self.smooth_cx
                err_y = ty - self.smooth_cy

                deadband = 42.0
                if abs(err_x) > deadband:
                    self.smooth_cx += 0.015 * (err_x - np.sign(err_x) * deadband)
                if abs(err_y) > deadband:
                    self.smooth_cy += 0.015 * (err_y - np.sign(err_y) * deadband)

        if self.vertical_reel:
            crop_h = int(self.in_h / (self.config.crop_zoom if self.tracker else 1.0))
            crop_w = int(crop_h * (self.out_w / self.out_h))
        elif self.tracker is not None:
            crop_w = int(self.in_w / self.config.crop_zoom)
            crop_h = int(self.in_h / self.config.crop_zoom)
        else:
            return cv2.resize(frame, (self.out_w, self.out_h), interpolation=cv2.INTER_LANCZOS4)

        anchor = 0.35 if (self.rule_of_thirds and self.tracker is not None) else 0.50
        x1 = int(max(0, min(self.in_w - crop_w, round(self.smooth_cx) - crop_w // 2)))
        y1 = int(max(0, min(self.in_h - crop_h, round(self.smooth_cy - crop_h * anchor))))
        cropped = frame[y1:y1 + crop_h, x1:x1 + crop_w]
        return cv2.resize(cropped, (self.out_w, self.out_h), interpolation=cv2.INTER_LANCZOS4)
