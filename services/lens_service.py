import cv2
import numpy as np
from typing import Tuple, Optional
from services.logging_service import LoggingService

class LensService:
    LENS_PROFILES = {
        "none": None,
        "gopro_wide": {
            "focal_scale": 0.62,
            "dist_coeffs": np.array([-0.265, 0.088, 0.0, 0.0], dtype=np.float64)
        },
        "gopro_superview": {
            "focal_scale": 0.54,
            "dist_coeffs": np.array([-0.335, 0.125, 0.0, 0.0], dtype=np.float64)
        },
        "canon_ultrawide": {
            "focal_scale": 0.72,
            "dist_coeffs": np.array([-0.165, 0.042, 0.0, 0.0], dtype=np.float64)
        }
    }

    def __init__(self, profile: str = "none", custom_k1: Optional[float] = None):
        self.profile = profile.lower().strip()
        self.custom_k1 = custom_k1
        self.logger = LoggingService.get_logger("LensService")
        self._cached_size: Optional[Tuple[int, int]] = None
        self._map_x: Optional[np.ndarray] = None
        self._map_y: Optional[np.ndarray] = None

    @property
    def is_enabled(self) -> bool:
        return self.profile != "none" or self.custom_k1 is not None

    def _build_maps(self, w: int, h: int) -> None:
        cfg = self.LENS_PROFILES.get(self.profile) or {
            "focal_scale": 0.65,
            "dist_coeffs": np.array([-0.25, 0.08, 0.0, 0.0], dtype=np.float64)
        }
        dist = cfg["dist_coeffs"].copy()
        if self.custom_k1 is not None:
            dist[0] = float(self.custom_k1)
        fx = fy = w * cfg["focal_scale"]
        cam = np.array([
            [fx, 0.0, w / 2.0],
            [0.0, fy, h / 2.0],
            [0.0, 0.0, 1.0]
        ], dtype=np.float64)
        new_cam, _ = cv2.getOptimalNewCameraMatrix(
            cam, dist, (w, h), alpha=0.0, newImgSize=(w, h)
        )
        self._map_x, self._map_y = cv2.initUndistortRectifyMap(
            cam, dist, None, new_cam, (w, h), cv2.CV_32FC1
        )
        self._cached_size = (w, h)

    def undistort_frame(self, frame: np.ndarray) -> np.ndarray:
        if not self.is_enabled:
            return frame
        h, w = frame.shape[:2]
        if self._cached_size != (w, h) or self._map_x is None:
            self._build_maps(w, h)
        return cv2.remap(frame, self._map_x, self._map_y, interpolation=cv2.INTER_LINEAR)
