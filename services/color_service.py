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
            dom = max(float(np.mean(b)), float(np.mean(g)), 1e-5)
            deficits.append(np.clip(1.0 - (float(np.mean(r)) / dom), 0.0, 1.0))
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        if not deficits:
            return config
        avg_d = float(np.mean(deficits))
        return ColorConfig(
            auto_depth=True,
            red_boost=round(float(np.clip(0.35 + avg_d * 0.65, 0.35, 1.0)), 3),
            contrast=max(config.contrast, 1.12),
            clahe_clip=round(float(np.clip(1.8 + avg_d * 1.4, 1.8, 3.2)), 2)
        )

    @staticmethod
    def _stretch_channel(ch: np.ndarray, low_pct: float = 1.5, high_pct: float = 98.5) -> np.ndarray:
        lo, hi = np.percentile(ch, [low_pct, high_pct])
        if hi - lo < 1.0:
            return ch
        return np.clip((ch - lo) * (255.0 / (hi - lo)), 0.0, 255.0)

    def grade_frame(self, frame: np.ndarray, params: ColorConfig) -> np.ndarray:
        strength = float(np.clip(params.red_boost, 0.0, 1.0))
        orig = frame.astype(np.float32)

        # 1. Per-channel percentile histogram stretch (strips underwater cyan/green veil)
        b, g, r = cv2.split(orig)
        b_st = self._stretch_channel(b, 1.5, 98.5)
        g_st = self._stretch_channel(g, 1.5, 98.5)
        r_st = self._stretch_channel(r, 1.0, 99.0)

        # 2. Underwater Red-channel compensation + Gray-World white balance
        r_comp = r_st + (0.45 * strength) * (0.55 * g_st + 0.45 * b_st)
        r_comp = np.clip(r_comp, 0.0, 255.0)

        mb = max(float(np.mean(b_st)), 1.0)
        mg = max(float(np.mean(g_st)), 1.0)
        mr = max(float(np.mean(r_comp)), 1.0)
        target_gray = (mb + mg + mr) / 3.0

        # Cap red gain at 2.3x so highlights don't blow out into neon pink
        gain_b = np.clip(target_gray / mb, 0.75, 1.35)
        gain_g = np.clip(target_gray / mg, 0.72, 1.25)
        gain_r = np.clip(target_gray / mr, 0.95, 2.30)

        wb = cv2.merge([
            np.clip(b_st * gain_b, 0.0, 255.0),
            np.clip(g_st * gain_g, 0.0, 255.0),
            np.clip(r_comp * gain_r, 0.0, 255.0)
        ])

        # Blend original -> restored according to depth strength
        blended = np.clip(orig * (1.0 - strength) + wb * strength, 0.0, 255.0).astype(np.uint8)

        # 3. LAB local contrast (CLAHE) + warm red/magenta chromaticity recovery (+a)
        lab = cv2.cvtColor(blended, cv2.COLOR_BGR2LAB)
        l, a, b_ch = cv2.split(lab)
        l = cv2.createCLAHE(clipLimit=params.clahe_clip, tileGridSize=(8, 8)).apply(l)

        a_float = a.astype(np.float32) + (10.0 * strength)
        b_float = b_ch.astype(np.float32) + (4.0 * strength)
        a = np.clip(a_float, 0.0, 255.0).astype(np.uint8)
        b_ch = np.clip(b_float, 0.0, 255.0).astype(np.uint8)

        graded = cv2.cvtColor(cv2.merge([l, a, b_ch]), cv2.COLOR_LAB2BGR)
        return cv2.convertScaleAbs(graded, alpha=params.contrast, beta=0)
