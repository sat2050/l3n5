from typing import List, Optional
import cv2
import numpy as np

class AstrophotographyEngine:
    @staticmethod
    def align_rgb_atmospheric_dispersion(bgr: np.ndarray) -> np.ndarray:
        """Sub-pixel phase-correlation alignment of R and B channels to G (fixes atmospheric prism dispersion)."""
        if bgr is None or bgr.size == 0:
            raise ValueError('Could not decode image (check file path or RAW support).')
        b, g, r = cv2.split(bgr)
        g_f = g.astype(np.float32)
        win = cv2.createHanningWindow((bgr.shape[1], bgr.shape[0]), cv2.CV_32F)

        (dx_r, dy_r), _ = cv2.phaseCorrelate(g_f, r.astype(np.float32), win)
        (dx_b, dy_b), _ = cv2.phaseCorrelate(g_f, b.astype(np.float32), win)

        # Clamp shifts to plausible atmospheric dispersion range (<= 8 px)
        dx_r, dy_r = float(np.clip(dx_r, -8.0, 8.0)), float(np.clip(dy_r, -8.0, 8.0))
        dx_b, dy_b = float(np.clip(dx_b, -8.0, 8.0)), float(np.clip(dy_b, -8.0, 8.0))

        m_r = np.array([[1.0, 0.0, -dx_r], [0.0, 1.0, -dy_r]], dtype=np.float32)
        m_b = np.array([[1.0, 0.0, -dx_b], [0.0, 1.0, -dy_b]], dtype=np.float32)
        r_aligned = cv2.warpAffine(r, m_r, (bgr.shape[1], bgr.shape[0]), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        b_aligned = cv2.warpAffine(b, m_b, (bgr.shape[1], bgr.shape[0]), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        return cv2.merge([b_aligned, g, r_aligned])

    @staticmethod
    def registax_wavelet_sharpen(bgr: np.ndarray, fine_gain: float = 1.6, med_gain: float = 1.3, coarse_gain: float = 1.15) -> np.ndarray:
        """4-Layer A Trous Wavelet Sharpening for lunar craters & planetary cloud bands (protects dark space)."""
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        l, a, b = cv2.split(lab)

        # Mask out deep black sky (L < 18) so background sensor noise is never sharpened
        sky_mask = np.clip((l - 14.0) / 25.0, 0.0, 1.0)

        b1 = cv2.GaussianBlur(l, (3, 3), 0.8)
        b2 = cv2.GaussianBlur(l, (7, 7), 1.8)
        b3 = cv2.GaussianBlur(l, (15, 15), 3.6)

        w1 = l - b1       # Fine crater rims & rilles
        w2 = b1 - b2      # Medium crater walls
        w3 = b2 - b3      # Large ray systems & maria

        l_sharp = b3 + sky_mask * (fine_gain * w1 + med_gain * w2 + coarse_gain * w3)
        l_out = np.clip(l_sharp, 0.0, 255.0).astype(np.uint8)
        return cv2.cvtColor(cv2.merge([l_out, a.astype(np.uint8), b.astype(np.uint8)]), cv2.COLOR_LAB2BGR)

    @staticmethod
    def richardson_lucy_deconvolution(bgr: np.ndarray, iterations: int = 6, psf_sigma: float = 1.15) -> np.ndarray:
        """Reverses 600mm telephoto diffraction & seeing blur via iterative Richardson-Lucy deconvolution."""
        if iterations <= 0:
            return bgr
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        l, a, b = cv2.split(lab)
        obs = np.maximum(l / 255.0, 1e-4)
        est = obs.copy()
        k = max(3, int(round(psf_sigma * 4)) | 1)

        for _ in range(iterations):
            conv = np.maximum(cv2.GaussianBlur(est, (k, k), psf_sigma), 1e-4)
            rel_blur = obs / conv
            est = est * cv2.GaussianBlur(rel_blur, (k, k), psf_sigma)

        sky_mask = np.clip((l - 14.0) / 25.0, 0.0, 1.0)
        l_deconv = l * (1.0 - sky_mask) + (np.clip(est, 0.0, 1.0) * 255.0) * sky_mask
        return cv2.cvtColor(cv2.merge([np.clip(l_deconv, 0, 255).astype(np.uint8), a.astype(np.uint8), b.astype(np.uint8)]), cv2.COLOR_LAB2BGR)

    @classmethod
    def enhance_lunar_or_planet(
        cls,
        bgr: np.ndarray,
        wavelet_strength: float = 0.6,
        deconv_iters: int = 5,
        mineral_color: float = 0.35,
        defringe_limb: bool = True
    ) -> np.ndarray:
        """Complete 150-600mm Contemporary Lunar/Planetary Enhancement Pipeline."""
        out = cls.align_rgb_atmospheric_dispersion(bgr)

        # Suppress high-contrast purple/green chromatic fringe along the bright lunar limb
        if defringe_limb:
            gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
            edges = cv2.Canny(gray, 90, 210)
            limb_mask = (cv2.dilate(edges, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 0)
            hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV).astype(np.float32)
            hsv[:, :, 1][limb_mask] *= 0.22
            out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

        if deconv_iters > 0:
            out = cls.richardson_lucy_deconvolution(out, iterations=deconv_iters, psf_sigma=1.1)

        if wavelet_strength > 0.01:
            fg = 1.0 + 1.1 * wavelet_strength
            mg = 1.0 + 0.65 * wavelet_strength
            cg = 1.0 + 0.30 * wavelet_strength
            out = cls.registax_wavelet_sharpen(out, fine_gain=fg, med_gain=mg, coarse_gain=cg)

        # Mineral Moon saturation (reveals titanium blue & iron oxide orange geology)
        if mineral_color > 0.01:
            hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV).astype(np.float32)
            # Protect dark sky from color noise
            sky_w = np.clip((hsv[:, :, 2] - 25.0) / 40.0, 0.0, 1.0)
            hsv[:, :, 1] = np.clip(hsv[:, :, 1] * (1.0 + mineral_color * 1.4 * sky_w), 0.0, 255.0)
            out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

        return out

    @classmethod
    def lucky_imaging_stack(cls, frames_bgr: List[np.ndarray], keep_top_pct: float = 0.25) -> Optional[np.ndarray]:
        """AutoStakkert-style Lucky Imaging: picks sharpest seeing frames, aligns sub-pixel, stacks & sharpens."""
        valid = [im for im in frames_bgr if im is not None and im.size > 0]
        if not valid:
            return None
        if len(valid) == 1:
            return cls.enhance_lunar_or_planet(valid[0])

        scored = []
        for im in valid:
            g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
            sharp = float(cv2.Laplacian(g, cv2.CV_64F).var())
            scored.append((sharp, im))
        scored.sort(key=lambda x: x[0], reverse=True)

        keep_n = max(1, int(round(len(scored) * keep_top_pct)))
        top_frames = [x[1] for x in scored[:keep_n]]
        ref = top_frames[0]
        ref_g = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY).astype(np.float32)
        h, w = ref.shape[:2]
        win = cv2.createHanningWindow((w, h), cv2.CV_32F)

        acc = ref.astype(np.float32)
        for frm in top_frames[1:]:
            if frm.shape[:2] != (h, w):
                frm = cv2.resize(frm, (w, h))
            fg = cv2.cvtColor(frm, cv2.COLOR_BGR2GRAY).astype(np.float32)
            (dx, dy), _ = cv2.phaseCorrelate(ref_g, fg, win)
            m = np.array([[1.0, 0.0, -dx], [0.0, 1.0, -dy]], dtype=np.float32)
            aligned = cv2.warpAffine(frm, m, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
            acc += aligned.astype(np.float32)

        stacked = np.clip(acc / float(len(top_frames)), 0.0, 255.0).astype(np.uint8)
        return cls.enhance_lunar_or_planet(stacked, wavelet_strength=0.75, deconv_iters=6, mineral_color=0.45)
