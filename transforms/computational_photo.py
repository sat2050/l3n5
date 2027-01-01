from typing import List, Optional
import cv2
import numpy as np

class ComputationalPhotoEngine:
    @staticmethod
    def merge_bracketed_hdr(images_bgr: List[np.ndarray]) -> Optional[np.ndarray]:
        valid = [im for im in images_bgr if im is not None and im.size > 0]
        if len(valid) < 2:
            return valid[0] if valid else None
        h, w = valid[0].shape[:2]
        aligned = [cv2.resize(im, (w, h)) for im in valid]
        merge_mertens = cv2.createMergeMertens(contrast_weight=1.0, saturation_weight=1.0, exposure_weight=0.8)
        hdr_f32 = merge_mertens.process(aligned)
        return (np.clip(hdr_f32, 0.0, 1.0) * 255.0).astype(np.uint8)

    @staticmethod
    def macro_focus_stack(images_bgr: List[np.ndarray]) -> Optional[np.ndarray]:
        valid = [im for im in images_bgr if im is not None and im.size > 0]
        if len(valid) < 2:
            return valid[0] if valid else None
        h, w = valid[0].shape[:2]
        stack = [cv2.resize(im, (w, h)) for im in valid]
        # Compute local high-frequency Laplacian sharpness energy map per frame
        energies = []
        for im in stack:
            gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
            lap = np.abs(cv2.Laplacian(cv2.GaussianBlur(gray, (3, 3), 0), cv2.CV_32F))
            energies.append(cv2.GaussianBlur(lap, (15, 15), 0))
        best_idx = np.argmax(np.stack(energies, axis=0), axis=0)
        out = np.zeros_like(stack[0])
        for idx, im in enumerate(stack):
            mask = (best_idx == idx)
            out[mask] = im[mask]
        return cv2.medianBlur(out, 3)

    @staticmethod
    def stitch_panorama(images_bgr: List[np.ndarray]) -> Optional[np.ndarray]:
        valid = [im for im in images_bgr if im is not None and im.size > 0]
        if len(valid) < 2:
            return valid[0] if valid else None
        stitcher = cv2.Stitcher_create(cv2.Stitcher_PANORAMA)
        status, pano = stitcher.stitch(valid)
        return pano if status == cv2.Stitcher_OK else None
