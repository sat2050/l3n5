from typing import Dict, Tuple
import cv2
import numpy as np

class HSLCurvesEngine:
    # Center hues in OpenCV 0-179 scale
    BANDS = {
        "red": 0.0, "orange": 12.0, "yellow": 26.0, "green": 55.0,
        "cyan": 88.0, "blue": 115.0, "purple": 140.0, "magenta": 162.0
    }

    @classmethod
    def apply_8channel_hsl(cls, bgr: np.ndarray, hsl_map: Dict[str, Tuple[float, float, float]]) -> np.ndarray:
        if not hsl_map:
            return bgr
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
        h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

        for band, (dh, ds, dl) in hsl_map.items():
            if abs(dh) < 1e-3 and abs(ds) < 1e-3 and abs(dl) < 1e-3:
                continue
            center = cls.BANDS.get(band.lower())
            if center is None:
                continue
            diff = np.minimum(np.abs(h - center), 180.0 - np.abs(h - center))
            weight = np.clip(1.0 - (diff / 22.0), 0.0, 1.0) ** 1.5
            h = (h + dh * 15.0 * weight) % 180.0
            s = np.clip(s * (1.0 + ds * 0.75 * weight), 0.0, 255.0)
            v = np.clip(v * (1.0 + dl * 0.45 * weight), 0.0, 255.0)

        out_hsv = np.stack([h, s, v], axis=-1).astype(np.uint8)
        return cv2.cvtColor(out_hsv, cv2.COLOR_HSV2BGR)

    @staticmethod
    def apply_lift_gamma_gain(bgr: np.ndarray, lift: float = 0.0, gamma: float = 0.0, gain: float = 0.0) -> np.ndarray:
        if abs(lift) < 1e-3 and abs(gamma) < 1e-3 and abs(gain) < 1e-3:
            return bgr
        f = bgr.astype(np.float32) / 255.0
        f = f * (1.0 + gain * 0.5) + (lift * 0.18) * (1.0 - f)
        f = np.clip(f, 0.0, 1.0)
        if abs(gamma) > 1e-3:
            inv_g = 1.0 / max(0.25, 1.0 + gamma * 0.65)
            f = np.power(f, inv_g)
        return (np.clip(f, 0.0, 1.0) * 255.0).astype(np.uint8)
