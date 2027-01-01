import os
from typing import Optional, Tuple
import cv2
import numpy as np
from services.logging_service import LoggingService

class TransformService:
    M_BRADFORD = np.array([
        [ 0.8951,  0.2664, -0.1614],
        [-0.7502,  1.7135,  0.0367],
        [ 0.0389, -0.0685,  1.0296]
    ], dtype=np.float32)
    M_BRADFORD_INV = np.linalg.inv(M_BRADFORD)

    def __init__(self):
        self.logger = LoggingService.get_logger("TransformService")

    @staticmethod
    def _to_linear(srgb: np.ndarray) -> np.ndarray:
        return np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)

    @staticmethod
    def _to_srgb(lin: np.ndarray) -> np.ndarray:
        lin = np.clip(lin, 0.0, 1.0)
        return np.where(lin <= 0.0031308, lin * 12.92, 1.055 * (lin ** (1.0 / 2.4)) - 0.055)

    @classmethod
    def bradford_white_balance(cls, bgr: np.ndarray, temp_shift: float = 0.0, tint_shift: float = 0.0) -> np.ndarray:
        if abs(temp_shift) < 1e-3 and abs(tint_shift) < 1e-3:
            return bgr
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        lin = cls._to_linear(rgb)
        lms_gains = np.array([
            1.0 + 0.28 * temp_shift + 0.14 * tint_shift,
            1.0 - 0.18 * tint_shift,
            1.0 - 0.28 * temp_shift + 0.10 * tint_shift
        ], dtype=np.float32)
        mat = cls.M_BRADFORD_INV @ np.diag(lms_gains) @ cls.M_BRADFORD
        adapted = cls._to_srgb(lin @ mat.T)
        return cv2.cvtColor((adapted * 255.0).astype(np.uint8), cv2.COLOR_RGB2BGR)

    @staticmethod
    def asc_cdl_grade(
        bgr: np.ndarray,
        slope: Tuple[float, float, float] = (1.0, 1.0, 1.0),
        offset: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        power: Tuple[float, float, float] = (1.0, 1.0, 1.0),
        saturation: float = 1.0
    ) -> np.ndarray:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        s = np.array(slope, dtype=np.float32)[None, None, :]
        o = np.array(offset, dtype=np.float32)[None, None, :]
        p = np.array(power, dtype=np.float32)[None, None, :]
        graded = np.power(np.clip(rgb * s + o, 0.0, 1.0), p)
        if abs(saturation - 1.0) > 1e-3:
            luma = (0.2126 * graded[:, :, 0] + 0.7152 * graded[:, :, 1] + 0.0722 * graded[:, :, 2])[:, :, None]
            graded = np.clip(luma + saturation * (graded - luma), 0.0, 1.0)
        return cv2.cvtColor((graded * 255.0).astype(np.uint8), cv2.COLOR_RGB2BGR)

    @staticmethod
    def aces_filmic_tonemap(bgr: np.ndarray, exposure_ev: float = 0.0) -> np.ndarray:
        rgb = (cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0) * (2.0 ** exposure_ev)
        a, b, c, d, e = 2.51, 0.03, 2.43, 0.59, 0.14
        mapped = np.clip((rgb * (a * rgb + b)) / (rgb * (c * rgb + d) + e), 0.0, 1.0)
        return cv2.cvtColor((mapped * 255.0).astype(np.uint8), cv2.COLOR_RGB2BGR)

    @staticmethod
    def apply_3d_lut(bgr: np.ndarray, cube_path: str = "", preset: str = "none") -> np.ndarray:
        if cube_path and os.path.exists(cube_path):
            size = 0
            rows = []
            with open(cube_path, "r", encoding="utf-8") as f:
                for line in f:
                    ln = line.strip()
                    if not ln or ln.startswith("#") or ln.startswith("TITLE"):
                        continue
                    if ln.startswith("LUT_3D_SIZE"):
                        size = int(ln.split()[1])
                    elif ln[0].isdigit() or ln[0] == "-":
                        rows.append([float(v) for v in ln.split()[:3]])
            if size > 1 and len(rows) == size ** 3:
                lut = np.array(rows, dtype=np.float32).reshape((size, size, size, 3), order="F")
                rgb = (cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0) * (size - 1)
                i0 = np.floor(rgb).astype(np.int32)
                i1 = np.clip(i0 + 1, 0, size - 1)
                f = rgb - i0
                c000 = lut[i0[..., 0], i0[..., 1], i0[..., 2]]
                c100 = lut[i1[..., 0], i0[..., 1], i0[..., 2]]
                c010 = lut[i0[..., 0], i1[..., 1], i0[..., 2]]
                c110 = lut[i1[..., 0], i1[..., 1], i0[..., 2]]
                c001 = lut[i0[..., 0], i0[..., 1], i1[..., 2]]
                c101 = lut[i1[..., 0], i0[..., 1], i1[..., 2]]
                c011 = lut[i0[..., 0], i1[..., 1], i1[..., 2]]
                c111 = lut[i1[..., 0], i1[..., 1], i1[..., 2]]
                fx, fy, fz = f[..., 0:1], f[..., 1:2], f[..., 2:3]
                c00 = c000 * (1 - fx) + c100 * fx
                c10 = c010 * (1 - fx) + c110 * fx
                c01 = c001 * (1 - fx) + c101 * fx
                c11 = c011 * (1 - fx) + c111 * fx
                out = (c00 * (1 - fy) + c10 * fy) * (1 - fz) + (c01 * (1 - fy) + c11 * fy) * fz
                return cv2.cvtColor((np.clip(out, 0.0, 1.0) * 255.0).astype(np.uint8), cv2.COLOR_RGB2BGR)

        if preset == "teal_orange":
            return TransformService.asc_cdl_grade(bgr, slope=(1.08, 1.0, 0.94), offset=(-0.02, 0.0, 0.03), power=(0.96, 1.0, 1.04), saturation=1.18)
        if preset == "uw_coral_pop":
            wb = TransformService.bradford_white_balance(bgr, temp_shift=0.35, tint_shift=0.45)
            return TransformService.asc_cdl_grade(wb, slope=(1.05, 1.0, 0.96), power=(0.95, 0.98, 1.02), saturation=1.22)
        if preset == "kodak_2383":
            aces = TransformService.aces_filmic_tonemap(bgr, exposure_ev=0.12)
            return TransformService.asc_cdl_grade(aces, slope=(1.04, 1.01, 0.97), offset=(-0.015, -0.01, 0.01), power=(1.05, 1.02, 0.98), saturation=1.12)
        return bgr

    @staticmethod
    def frequency_separation_detail(bgr: np.ndarray, texture_gain: float = 1.35, radius: int = 5) -> np.ndarray:
        img_f = bgr.astype(np.float32)
        k = max(3, radius * 2 + 1)
        low_freq = cv2.GaussianBlur(img_f, (k, k), 0)
        high_freq = img_f - low_freq
        reconstructed = np.clip(low_freq + texture_gain * high_freq, 0.0, 255.0)
        return reconstructed.astype(np.uint8)

    @staticmethod
    def adobe_clarity_midtone_contrast(bgr: np.ndarray, clarity: float = 0.0) -> np.ndarray:
        if abs(clarity) < 1e-3:
            return bgr
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        l, a, b = cv2.split(lab)
        blur = cv2.GaussianBlur(l, (31, 31), 0)
        detail = l - blur
        norm_l = l / 255.0
        midtone_mask = 4.0 * norm_l * (1.0 - norm_l)
        l_out = np.clip(l + (clarity * 1.4) * detail * midtone_mask, 0.0, 255.0)
        return cv2.cvtColor(cv2.merge([l_out.astype(np.uint8), a.astype(np.uint8), b.astype(np.uint8)]), cv2.COLOR_LAB2BGR)

    @staticmethod
    def fft_periodic_band_filter(bgr: np.ndarray, cutoff_ratio: float = 0.88) -> np.ndarray:
        ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
        y, cr, cb = cv2.split(ycrcb)
        h, w = y.shape
        fshift = np.fft.fftshift(np.fft.fft2(y.astype(np.float32)))
        cy, cx = h // 2, w // 2
        yy, xx = np.ogrid[:h, :w]
        dist = np.sqrt(((yy - cy) / max(cy, 1)) ** 2 + ((xx - cx) / max(cx, 1)) ** 2)
        mask = np.clip(1.0 - np.maximum(0.0, (dist - cutoff_ratio) / max(1.0 - cutoff_ratio, 1e-3)), 0.15, 1.0)
        y_clean = np.abs(np.fft.ifft2(np.fft.ifftshift(fshift * mask)))
        y_u8 = np.clip(y_clean, 0.0, 255.0).astype(np.uint8)
        return cv2.cvtColor(cv2.merge([y_u8, cr, cb]), cv2.COLOR_YCrCb2BGR)

    @staticmethod
    def phase_correlation_shift(prev_bgr: np.ndarray, curr_bgr: np.ndarray) -> Tuple[float, float]:
        g1 = cv2.cvtColor(cv2.resize(prev_bgr, (320, 180)), cv2.COLOR_BGR2GRAY).astype(np.float32)
        g2 = cv2.cvtColor(cv2.resize(curr_bgr, (320, 180)), cv2.COLOR_BGR2GRAY).astype(np.float32)
        win = cv2.createHanningWindow((320, 180), cv2.CV_32F)
        (dx, dy), _ = cv2.phaseCorrelate(g1, g2, win)
        return round(float(dx), 3), round(float(dy), 3)

    @staticmethod
    def score_perceptual_hero_quality(bgr: np.ndarray, focal_xy: Optional[Tuple[float, float]] = None) -> dict:
        small = cv2.resize(bgr, (320, 180))
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        lap = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        sharp_pts = min(35.0, (lap / 140.0) * 35.0)

        fft = np.fft.fft2(gray.astype(np.float32))
        log_amp = np.log(np.abs(fft) + 1e-6)
        spectral_res = log_amp - cv2.blur(log_amp, (3, 3))
        sal = cv2.GaussianBlur(np.abs(np.fft.ifft2(np.exp(spectral_res + 1j * np.angle(fft)))) ** 2, (11, 11), 2.5)
        _, _, _, max_loc = cv2.minMaxLoc(sal)

        fx = focal_xy[0] if focal_xy else (max_loc[0] / 320.0)
        fy = focal_xy[1] if focal_xy else (max_loc[1] / 180.0)
        thirds = [(1/3, 1/3), (2/3, 1/3), (1/3, 2/3), (2/3, 2/3)]
        min_dist = min(np.hypot(fx - tx, fy - ty) for tx, ty in thirds)
        comp_pts = max(0.0, 30.0 * (1.0 - min_dist / 0.45))

        cx, cy = int(fx * 320), int(fy * 180)
        roi = gray[max(0, cy - 35):min(180, cy + 35), max(0, cx - 50):min(320, cx + 50)]
        roi_lap = float(cv2.Laplacian(roi, cv2.CV_64F).var()) if roi.size > 0 else lap
        bokeh_pts = min(20.0, max(0.0, ((roi_lap / max(lap, 1.0)) - 0.8) * 14.0))

        p5, p95 = np.percentile(gray, [5, 95])
        dr_pts = min(15.0, ((p95 - p5) / 210.0) * 15.0)
        total = round(sharp_pts + comp_pts + bokeh_pts + dr_pts, 1)
        tier = "hero" if total >= 68.0 else ("good" if total >= 45.0 else "reject")
        return {"hero_score": total, "tier": tier, "sharpness": round(lap, 1), "auto_focal": f"{fx:.2f},{fy:.2f}"}

    @staticmethod
    def smart_aspect_crop(bgr: np.ndarray, aspect: str = "original", focal_xy: Optional[Tuple[float, float]] = None) -> np.ndarray:
        ratios = {"16:9": 16.0 / 9.0, "9:16": 9.0 / 16.0, "4:5": 4.0 / 5.0, "1:1": 1.0}
        target_r = ratios.get(aspect)
        if not target_r:
            return bgr
        h, w = bgr.shape[:2]
        cur_r = w / float(h)
        if abs(cur_r - target_r) < 0.01:
            return bgr
        new_w, new_h = (int(round(h * target_r)), h) if cur_r > target_r else (w, int(round(w / target_r)))
        fx = focal_xy[0] if focal_xy else 0.5
        fy = focal_xy[1] if focal_xy else 0.45
        x1 = int(np.clip(round(fx * w - new_w / 2.0), 0, w - new_w))
        y1 = int(np.clip(round(fy * h - new_h / 2.0), 0, h - new_h))
        return bgr[y1:y1 + new_h, x1:x1 + new_w]

    @staticmethod
    def guided_dehaze_and_grade(
        bgr: np.ndarray,
        dehaze_strength: float = 0.0,
        magenta_tint: int = 0,
        denoise_strength: float = 0.0,
        micro_contrast: float = 0.0,
        lut_preset: str = "none",
        clarity: float = 0.0,
        aces_ev: float = 0.0,
        bokeh: float = 0.0,
        focal_xy: Optional[Tuple[float, float]] = None
    ) -> np.ndarray:
        out = bgr.copy()
        if denoise_strength > 0.01:
            out = cv2.bilateralFilter(out, d=int(5 + denoise_strength * 4), sigmaColor=25.0 + denoise_strength * 45.0, sigmaSpace=12.0)
        if dehaze_strength > 0.01:
            img_f = out.astype(np.float32) / 255.0
            dark = cv2.erode(np.min(img_f, axis=2), cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15)))
            trans = np.clip(1.0 - (0.75 * dehaze_strength) * cv2.bilateralFilter(dark, 9, 0.15, 15.0), 0.25, 1.0)[:, :, None]
            atm = np.percentile(img_f.reshape(-1, 3), 98.5, axis=0)[None, None, :]
            out = (np.clip((img_f - atm) / trans + atm, 0.0, 1.0) * 255.0).astype(np.uint8)
        if abs(clarity) > 0.01:
            out = TransformService.adobe_clarity_midtone_contrast(out, clarity=clarity)
        if micro_contrast > 0.01:
            out = TransformService.frequency_separation_detail(out, texture_gain=1.0 + 0.6 * micro_contrast)
        if magenta_tint > 0:
            out = TransformService.bradford_white_balance(out, temp_shift=0.12, tint_shift=min(1.0, magenta_tint / 25.0))
        if lut_preset and lut_preset != "none":
            out = TransformService.apply_3d_lut(out, preset=lut_preset)
        if abs(aces_ev) > 0.01:
            out = TransformService.aces_filmic_tonemap(out, exposure_ev=aces_ev)
        if bokeh > 0.01:
            out = TransformService.simulated_subject_bokeh(out, bokeh_strength=bokeh, focal_xy=focal_xy)
        return out

    @staticmethod
    def simulated_subject_bokeh(
        bgr: np.ndarray,
        bokeh_strength: float = 0.0,
        focal_xy: Optional[Tuple[float, float]] = None
    ) -> np.ndarray:
        if bokeh_strength <= 0.01:
            return bgr
        h, w = bgr.shape[:2]
        fx = focal_xy[0] if focal_xy else 0.5
        fy = focal_xy[1] if focal_xy else 0.45

        # Build smooth elliptical subject focus mask around focal_xy + spectral saliency
        yy, xx = np.ogrid[:h, :w]
        dist = np.sqrt(((xx - fx * w) / (0.28 * w)) ** 2 + ((yy - fy * h) / (0.32 * h)) ** 2)
        focus_mask = np.clip(1.25 - dist, 0.0, 1.0).astype(np.float32)
        focus_mask = cv2.GaussianBlur(focus_mask, (0, 0), max(15.0, min(w, h) * 0.05))[:, :, None]

        k = max(5, int(bokeh_strength * 35) | 1)
        bg_blur = cv2.GaussianBlur(bgr, (k, k), 0)
        fg_pop = TransformService.frequency_separation_detail(bgr, texture_gain=1.0 + 0.35 * bokeh_strength)
        blended = fg_pop.astype(np.float32) * focus_mask + bg_blur.astype(np.float32) * (1.0 - focus_mask)
        return np.clip(blended, 0.0, 255.0).astype(np.uint8)

    @staticmethod
    def build_before_after_split_card(raw_bgr: np.ndarray, graded_bgr: np.ndarray, label: str = "") -> np.ndarray:
        h, w = graded_bgr.shape[:2]
        raw_resized = cv2.resize(raw_bgr, (w, h))
        mid = w // 2
        card = graded_bgr.copy()
        card[:, :mid] = raw_resized[:, :mid]
        cv2.line(card, (mid, 0), (mid, h), (56, 189, 248), 3)
        cv2.putText(card, "RAW", (24, 44), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(card, label or "GRADED", (mid + 24, 44), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (56, 189, 248), 2, cv2.LINE_AA)
        return card

    @classmethod
    def full_color_grade(
        cls,
        bgr: np.ndarray,
        exposure: float = 0.0,
        contrast: float = 0.0,
        highlights: float = 0.0,
        shadows: float = 0.0,
        temp: float = 0.0,
        tint: float = 0.0,
        vibrance: float = 0.0,
        saturation: float = 0.0,
        clarity: float = 0.0,
        dehaze: float = 0.0,
        denoise: float = 0.0,
        bokeh: float = 0.0,
        vignette: float = 0.0,
        lut_preset: str = "none",
        focal_xy: Optional[Tuple[float, float]] = None
    ) -> np.ndarray:
        out = bgr.copy()

        # 1. Bilateral Denoise & Dark-Channel Guided Dehaze
        if denoise > 0.01:
            out = cv2.bilateralFilter(out, d=int(5 + denoise * 4), sigmaColor=25.0 + denoise * 45.0, sigmaSpace=12.0)
        if dehaze > 0.01:
            img_f = out.astype(np.float32) / 255.0
            dark = cv2.erode(np.min(img_f, axis=2), cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15)))
            trans = np.clip(1.0 - (0.75 * dehaze) * cv2.bilateralFilter(dark, 9, 0.15, 15.0), 0.25, 1.0)[:, :, None]
            atm = np.percentile(img_f.reshape(-1, 3), 98.5, axis=0)[None, None, :]
            out = (np.clip((img_f - atm) / trans + atm, 0.0, 1.0) * 255.0).astype(np.uint8)

        # 2. Bradford LMS White Balance (Temp & Green-Magenta Tint)
        if abs(temp) > 0.01 or abs(tint) > 0.01:
            out = cls.bradford_white_balance(out, temp_shift=temp, tint_shift=tint)

        # 3. Linear Exposure, Contrast Pivot, Highlights & Shadows Recovery
        if any(abs(v) > 0.01 for v in (exposure, contrast, highlights, shadows)):
            rgb = cv2.cvtColor(out, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            if abs(exposure) > 0.01:
                rgb = np.clip(rgb * (2.0 ** exposure), 0.0, 1.0)
            luma = (0.2126 * rgb[:, :, 0] + 0.7152 * rgb[:, :, 1] + 0.0722 * rgb[:, :, 2])[:, :, None]
            if abs(shadows) > 0.01:
                sh_mask = (1.0 - luma) ** 2.2
                rgb = np.clip(rgb + (shadows * 0.35) * sh_mask, 0.0, 1.0)
            if abs(highlights) > 0.01:
                hi_mask = luma ** 2.2
                rgb = np.clip(rgb + (highlights * 0.35) * hi_mask, 0.0, 1.0)
            if abs(contrast) > 0.01:
                pivot = 0.435
                c_factor = 1.0 + contrast * 0.65
                rgb = np.clip((rgb - pivot) * c_factor + pivot, 0.0, 1.0)
            out = cv2.cvtColor((rgb * 255.0).astype(np.uint8), cv2.COLOR_RGB2BGR)

        # 4. Adobe Midtone Clarity & Saliency Subject Bokeh
        if abs(clarity) > 0.01:
            out = cls.adobe_clarity_midtone_contrast(out, clarity=clarity)
        if bokeh > 0.01:
            out = cls.simulated_subject_bokeh(out, bokeh_strength=bokeh, focal_xy=focal_xy)

        # 5. Smart Vibrance (protects saturated channels) & Global Saturation
        if abs(vibrance) > 0.01 or abs(saturation) > 0.01:
            hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV).astype(np.float32)
            s_norm = hsv[:, :, 1] / 255.0
            if abs(vibrance) > 0.01:
                vib_gain = 1.0 + vibrance * 0.65 * (1.0 - s_norm)
                hsv[:, :, 1] = np.clip(hsv[:, :, 1] * vib_gain, 0.0, 255.0)
            if abs(saturation) > 0.01:
                hsv[:, :, 1] = np.clip(hsv[:, :, 1] * (1.0 + saturation * 0.65), 0.0, 255.0)
            out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

        # 6. Expanded Cinema 3D LUT Presets
        if lut_preset == "velvia_50":
            out = cls.asc_cdl_grade(out, slope=(1.06, 1.02, 1.05), power=(0.94, 0.96, 0.94), saturation=1.28)
        elif lut_preset == "bleach_bypass":
            gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
            g3 = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR).astype(np.float32)
            blend = np.clip(0.55 * out.astype(np.float32) + 0.45 * g3, 0, 255).astype(np.uint8)
            out = cls.asc_cdl_grade(blend, slope=(1.12, 1.12, 1.12), offset=(-0.03, -0.03, -0.03), saturation=0.75)
        elif lut_preset == "bw_silver":
            gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
            clahe_g = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8)).apply(gray)
            out = cv2.cvtColor(clahe_g, cv2.COLOR_GRAY2BGR)
        elif lut_preset and lut_preset != "none":
            out = cls.apply_3d_lut(out, preset=lut_preset)

        # 7. Optical Radial Vignette
        if abs(vignette) > 0.01:
            h, w = out.shape[:2]
            yy, xx = np.ogrid[:h, :w]
            r2 = ((xx - w / 2.0) / (w / 2.0)) ** 2 + ((yy - h / 2.0) / (h / 2.0)) ** 2
            mask = np.clip(1.0 - vignette * 0.45 * r2, 0.25, 1.35)[:, :, None].astype(np.float32)
            out = np.clip(out.astype(np.float32) * mask, 0.0, 255.0).astype(np.uint8)

        return out

    @staticmethod
    def level_horizon_crop(bgr: np.ndarray, angle_deg: float = 0.0) -> np.ndarray:
        if abs(angle_deg) < 0.05:
            return bgr
        h, w = bgr.shape[:2]
        rad = np.deg2rad(abs(angle_deg))
        # Compute maximum inscribed axis-aligned rectangle after rotation to avoid black corners
        cos_a, sin_a = np.cos(rad), np.sin(rad)
        scale = (w * cos_a + h * sin_a) / float(w) if w >= h else (h * cos_a + w * sin_a) / float(h)
        mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle_deg, scale)
        return cv2.warpAffine(bgr, mat, (w, h), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REFLECT_101)

    @staticmethod
    def compute_rgb_histogram_data(bgr: np.ndarray) -> dict:
        small = cv2.resize(bgr, (240, 135))
        b_h = cv2.calcHist([small], [0], None, [64], [0, 256]).flatten()
        g_h = cv2.calcHist([small], [1], None, [64], [0, 256]).flatten()
        r_h = cv2.calcHist([small], [2], None, [64], [0, 256]).flatten()
        peak = max(float(b_h.max()), float(g_h.max()), float(r_h.max()), 1.0)
        return {
            "r": [round(float(x) / peak, 3) for x in r_h],
            "g": [round(float(x) / peak, 3) for x in g_h],
            "b": [round(float(x) / peak, 3) for x in b_h]
        }
