import cv2
import numpy as np
from typing import Optional, Tuple

class EyeEnhanceService:
    ELIGIBLE_CATEGORIES = {"wildlife", "marine_life", "turtle", "fish", "shark_ray", "cephalopod", "cephalopod_or_cuttlefish"}

    def __init__(
        self,
        enabled: bool = True,
        sharpen_strength: float = 0.65,
        iris_brighten: float = 1.18,
        add_catchlight: bool = True
    ):
        self.enabled = enabled
        self.sharpen_strength = sharpen_strength
        self.iris_brighten = iris_brighten
        self.add_catchlight = add_catchlight

    def detect_animal_eye(
        self,
        bgr: np.ndarray,
        subject_bbox: Optional[Tuple[int, int, int, int]] = None
    ) -> Optional[Tuple[int, int, int]]:
        h, w = bgr.shape[:2]
        if subject_bbox is None or subject_bbox[2] < 40 or subject_bbox[3] < 40:
            return None
        bx, by, bw, bh = subject_bbox
        bx, by = max(0, min(w - 20, bx)), max(0, min(h - 20, by))
        bw, bh = max(20, min(w - bx, bw)), max(20, min(h - by, bh))
        head_h = max(24, int(bh * 0.65))
        roi = bgr[by:by + head_h, bx:bx + bw]
        if roi.size == 0:
            return None

        scale = 320.0 / max(bw, head_h)
        rw, rh = max(32, int(bw * scale)), max(32, int(head_h * scale))
        gray = cv2.cvtColor(cv2.resize(roi, (rw, rh)), cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 1.2)

        min_r = max(3, int(min(rw, rh) * 0.035))
        max_r = max(min_r + 3, int(min(rw, rh) * 0.16))
        circles = cv2.HoughCircles(
            blurred, cv2.HOUGH_GRADIENT, dp=1.2,
            minDist=max(12, min_r * 3), param1=85, param2=18,
            minRadius=min_r, maxRadius=max_r
        )
        if circles is None:
            return None

        best_eye, best_score = None, -1.0
        for cx, cy, r in np.round(circles[0, :]).astype(int):
            if cx - r < 2 or cy - r < 2 or cx + r >= rw - 2 or cy + r >= rh - 2:
                continue
            p_patch = gray[max(0, cy - max(1, r // 2)):cy + max(1, r // 2) + 1,
                           max(0, cx - max(1, r // 2)):cx + max(1, r // 2) + 1]
            o_patch = gray[max(0, cy - r):cy + r + 1,
                           max(0, cx - r):cx + r + 1]
            if p_patch.size == 0 or o_patch.size == 0:
                continue
            p_luma, o_luma = float(np.mean(p_patch)), float(np.mean(o_patch))
            diff = o_luma - p_luma
            if p_luma < 125 and diff > 7.5:
                score = diff + (125.0 - p_luma) * 0.3
                if score > best_score:
                    best_score = score
                    best_eye = (bx + int(cx / scale), by + int(cy / scale), max(4, int(r / scale)))
        return best_eye

    def enhance_subject_eye(
        self,
        bgr: np.ndarray,
        category: str,
        subject_bbox: Optional[Tuple[int, int, int, int]] = None
    ) -> Tuple[np.ndarray, bool]:
        if not self.enabled or category.lower() not in self.ELIGIBLE_CATEGORIES:
            return bgr, False
        eye = self.detect_animal_eye(bgr, subject_bbox)
        if eye is None:
            return bgr, False
        cx, cy, r = eye
        h, w = bgr.shape[:2]
        pad = int(r * 2.2)
        x1, y1, x2, y2 = max(0, cx - pad), max(0, cy - pad), min(w, cx + pad), min(h, cy + pad)
        roi = bgr[y1:y2, x1:x2].astype(np.float32)
        if roi.size == 0:
            return bgr, False

        blur_roi = cv2.GaussianBlur(roi, (0, 0), sigmaX=max(1.0, r * 0.25))
        sharp = cv2.addWeighted(roi, 1.0 + self.sharpen_strength, blur_roi, -self.sharpen_strength, 0)
        lab = cv2.cvtColor(np.clip(sharp, 0, 255).astype(np.uint8), cv2.COLOR_BGR2LAB).astype(np.float32)
        l_ch = lab[:, :, 0]
        w_iris = np.clip((l_ch - 45.0) / 145.0, 0.0, 1.0)
        lab[:, :, 0] = np.clip(l_ch * (1.0 + (self.iris_brighten - 1.0) * w_iris), 0, 255)
        enh_roi = cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2BGR).astype(np.float32)

        yy, xx = np.ogrid[y1:y2, x1:x2]
        alpha = (np.clip(1.0 - (np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / max(1.0, pad)), 0.0, 1.0) ** 1.5)[:, :, np.newaxis]
        res = bgr.copy()
        res[y1:y2, x1:x2] = np.clip(roi * (1.0 - alpha) + enh_roi * alpha, 0, 255).astype(np.uint8)

        if self.add_catchlight and r >= 5:
            overlay = res.copy()
            cl_x = max(1, cx - max(1, int(r * 0.32)))
            cl_y = max(1, cy - max(1, int(r * 0.32)))
            cv2.circle(overlay, (cl_x, cl_y), max(1, int(r * 0.16)), (255, 255, 255), -1, lineType=cv2.LINE_AA)
            cv2.addWeighted(overlay, 0.55, res, 0.45, 0, res)
        return res, True
