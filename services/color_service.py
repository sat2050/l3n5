import cv2
import numpy as np
from models import ColorConfig

class ColorService:
    def resolve_parameters(self, cap: cv2.VideoCapture, config: ColorConfig) -> ColorConfig:
        if not config.auto_depth:
            return config
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total <= 0:
            return config
        step = max(1, total // 15)
        deficits = []
        for idx in range(0, total, step):
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if not ret:
                continue
            small = cv2.resize(frame, (320, 180))
            b, g, r = cv2.split(small.astype(np.float32))
            deficits.append(
                np.clip(1.0 - (np.mean(r) / (0.5 * (np.mean(b) + np.mean(g)) + 1e-5)), 0.0, 1.0)
            )
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        if not deficits:
            return config
        avg_d = float(np.mean(deficits))
        return ColorConfig(
            auto_depth=True,
            red_boost=round(float(np.clip(0.12 + avg_d * 0.45, 0.12, 0.55)), 3),
            contrast=config.contrast,
            clahe_clip=round(float(np.clip(1.5 + avg_d * 1.5, 1.5, 3.0)), 2)
        )

    def grade_frame(self, frame: np.ndarray, params: ColorConfig) -> np.ndarray:
        b, g, r = cv2.split(frame.astype(np.float32))
        r_comp = r + params.red_boost * (0.6 * g + 0.4 * b)
        merged = cv2.merge([b, g, np.clip(r_comp, 0, 255)]).astype(np.uint8)
        lab = cv2.cvtColor(merged, cv2.COLOR_BGR2LAB)
        l, a, b_ch = cv2.split(lab)
        l = cv2.createCLAHE(clipLimit=params.clahe_clip, tileGridSize=(8, 8)).apply(l)
        enhanced = cv2.cvtColor(cv2.merge([l, a, b_ch]), cv2.COLOR_LAB2BGR)
        return cv2.convertScaleAbs(enhanced, alpha=params.contrast, beta=0)
