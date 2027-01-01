from typing import List
import cv2
import numpy as np

class LensOpticsEngine:
    @staticmethod
    def fisheye_dewarp(bgr: np.ndarray, strength: float = 0.0) -> np.ndarray:
        """Straightens GoPro SuperView/Wide barrel distortion (strength: 0.0 to 1.0)."""
        if strength <= 0.01:
            return bgr
        h, w = bgr.shape[:2]
        f_len = float(w)
        cam_mat = np.array([[f_len, 0.0, w / 2.0], [0.0, f_len, h / 2.0], [0.0, 0.0, 1.0]], dtype=np.float32)
        k1 = -0.32 * strength
        k2 = 0.10 * strength
        dist_coeffs = np.array([k1, k2, 0.0, 0.0], dtype=np.float32)
        new_cam, _ = cv2.getOptimalNewCameraMatrix(cam_mat, dist_coeffs, (w, h), 0.0)
        return cv2.undistort(bgr, cam_mat, dist_coeffs, None, new_cam)

    @staticmethod
    def remove_chromatic_aberration(bgr: np.ndarray, shift_px: float = 1.2) -> np.ndarray:
        """Radial R/B channel alignment to eliminate purple/green edge fringing."""
        if shift_px <= 0.05:
            return bgr
        h, w = bgr.shape[:2]
        b, g, r = cv2.split(bgr)
        scale_r = 1.0 - (shift_px / max(w, 1))
        scale_b = 1.0 + (shift_px / max(w, 1))
        m_r = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), 0.0, scale_r)
        m_b = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), 0.0, scale_b)
        r_corr = cv2.warpAffine(r, m_r, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        b_corr = cv2.warpAffine(b, m_b, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return cv2.merge([b_corr, g, r_corr])

    @staticmethod
    def temporal_frame_denoise(frame_window: List[np.ndarray]) -> np.ndarray:
        """Multi-frame temporal averaging for low-light underwater/dusk clips."""
        if not frame_window:
            raise ValueError("Empty frame window")
        if len(frame_window) == 1:
            return frame_window[0]
        return cv2.fastNlMeansDenoisingColoredMulti(frame_window, len(frame_window) // 2, len(frame_window), None, 6, 6, 7, 15)
