from typing import List, Optional, Tuple
import cv2
import numpy as np

class AutoReframeAndMaskEngine:
    @staticmethod
    def compute_smoothed_reframe_boxes(
        frames: List[np.ndarray],
        target_aspect: float = 9.0 / 16.0,
        damping: float = 0.15
    ) -> List[Tuple[int, int, int, int]]:
        if not frames:
            return []
        h, w = frames[0].shape[:2]
        crop_w = min(w, int(round(h * target_aspect)))
        crop_h = min(h, int(round(w / target_aspect))) if crop_w == w else h
        cur_cx, cur_cy = w / 2.0, h / 2.0
        boxes = []

        for frm in frames:
            gray = cv2.cvtColor(cv2.resize(frm, (160, 90)), cv2.COLOR_BGR2GRAY)
            fft = np.fft.fft2(gray.astype(np.float32))
            log_a = np.log(np.abs(fft) + 1e-6)
            sal = np.abs(np.fft.ifft2(np.exp((log_a - cv2.blur(log_a, (3, 3))) + 1j * np.angle(fft)))) ** 2
            _, _, _, max_loc = cv2.minMaxLoc(cv2.GaussianBlur(sal, (9, 9), 2.0))
            targ_cx = (max_loc[0] / 160.0) * w
            targ_cy = (max_loc[1] / 90.0) * h
            cur_cx += damping * (targ_cx - cur_cx)
            cur_cy += damping * (targ_cy - cur_cy)
            x1 = int(np.clip(round(cur_cx - crop_w / 2.0), 0, w - crop_w))
            y1 = int(np.clip(round(cur_cy - crop_h / 2.0), 0, h - crop_h))
            boxes.append((x1, y1, crop_w, crop_h))
        return boxes

    @staticmethod
    def graduated_sky_surface_filter(bgr: np.ndarray, top_ev_drop: float = 0.0, split_ratio: float = 0.45) -> np.ndarray:
        if abs(top_ev_drop) < 1e-3:
            return bgr
        h, w = bgr.shape[:2]
        yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None]
        mask = np.clip(1.0 - (yy / max(split_ratio, 0.05)), 0.0, 1.0)
        gain = 1.0 - (top_ev_drop * 0.45) * mask
        return np.clip(bgr.astype(np.float32) * gain, 0.0, 255.0).astype(np.uint8)

    @staticmethod
    def heal_backscatter_spots(bgr: np.ndarray, threshold_sigma: float = 3.2) -> np.ndarray:
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        med = cv2.medianBlur(gray, 9)
        diff = gray.astype(np.float32) - med.astype(np.float32)
        mask = (diff > (threshold_sigma * max(float(np.std(diff)), 5.0))).astype(np.uint8) * 255
        mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        if np.count_nonzero(mask) == 0 or np.count_nonzero(mask) > (bgr.shape[0] * bgr.shape[1] * 0.04):
            return bgr
        return cv2.inpaint(bgr, mask, 3, cv2.INPAINT_TELEA)
