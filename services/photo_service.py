import os
from dataclasses import dataclass
import cv2
import numpy as np
from PIL import Image
from typing import List, Tuple, Optional
from ultralytics import YOLO
from models import ColorConfig, CatalogRecord
from services.color_service import ColorService
from services.eye_enhance_service import EyeEnhanceService
from services.taxonomy_service import TaxonomyService
from services.face_service import FaceService
from services.lens_service import LensService
from services.media_scanner import MediaScanner
from services.metadata_service import MetadataService
from services.logging_service import LoggingService

try:
    import rawpy
except ImportError:
    rawpy = None

try:
    import pillow_heif
    pillow_heif.register_heif_opener()
except ImportError:
    pillow_heif = None

@dataclass
class _Candidate:
    stem: str
    paths: List[str]
    primary_path: str
    bgr: np.ndarray
    category: str
    bbox: Optional[Tuple[int, int, int, int]]
    is_underwater: bool
    is_astro: bool
    sharpness: float
    quality: float
    dhash: int

class PhotoService:
    RAW_EXTS = (".cr3", ".cr2")
    HEIF_EXTS = (".hif", ".heif", ".heic")
    COCO_MAP = {
        0: "human", 1: "city", 2: "city", 3: "city", 5: "city", 7: "city",
        8: "marine_life", 9: "city", 14: "wildlife", 15: "wildlife", 16: "wildlife",
        17: "wildlife", 18: "wildlife", 19: "wildlife", 20: "wildlife", 21: "wildlife",
        22: "wildlife", 23: "wildlife"
    }

    def __init__(
        self,
        output_dir: str = "./processed",
        dive_site: str = "Unknown Location",
        db_path: str = "./z0s0_catalog.db",
        general_model_path: str = "yolov8s.pt",
        marine_model_path: Optional[str] = None,
        blur_threshold: float = 110.0,
        subject_blur_threshold: float = 85.0,
        lens_profile: str = "none",
        color_mode: str = "raw",
        magenta_tint: int = 8,
        enable_face: bool = False,
        enable_eye: bool = False
    ):
        self.output_dir = output_dir
        self.dive_site = dive_site
        self.blur_threshold = blur_threshold
        self.subject_blur_threshold = subject_blur_threshold
        self.color = ColorService() if color_mode == "seathru" else None
        self.eye_enhancer = EyeEnhanceService(enabled=enable_eye)
        self.taxonomy = TaxonomyService()
        self.lens = LensService(profile=lens_profile)
        self.face_svc = FaceService(db_path=db_path) if enable_face else None
        self.logger = LoggingService.get_logger("PhotoService")
        os.makedirs(self.output_dir, exist_ok=True)
        self.wildlife_prompts = ["jellyfish", "marine invertebrate", "fish", "bird", "mammal", "reptile", "person"]
        self.is_world_model = False
        try:
            self.general_yolo = YOLO("yolov8s-worldv2.pt")
            if hasattr(self.general_yolo, "set_classes"):
                self.general_yolo.set_classes(self.wildlife_prompts)
                self.is_world_model = True
        except Exception:
            self.general_yolo = YOLO(general_model_path)
        self.marine_yolo = (
            YOLO(marine_model_path)
            if marine_model_path and os.path.exists(marine_model_path)
            else None
        )

    def decode_image(self, fpath: str) -> Optional[np.ndarray]:
        ext = os.path.splitext(fpath)[1].lower()
        try:
            if ext in self.RAW_EXTS:
                if rawpy is None:
                    return None
                with rawpy.imread(fpath) as raw:
                    rgb16 = raw.postprocess(
                        use_camera_wb=True,
                        output_bps=16,
                        demosaic_algorithm=rawpy.DemosaicAlgorithm.AHD,
                        highlight_mode=rawpy.HighlightMode.Blend
                    )
                return cv2.cvtColor(rgb16, cv2.COLOR_RGB2BGR)
            elif ext in self.HEIF_EXTS:
                return cv2.cvtColor(np.array(Image.open(fpath).convert("RGB")), cv2.COLOR_RGB2BGR)
            img = cv2.imread(fpath, cv2.IMREAD_COLOR)
            if img is not None:
                return img
            return cv2.cvtColor(np.array(Image.open(fpath).convert("RGB")), cv2.COLOR_RGB2BGR)
        except Exception as e:
            self.logger.error(f"Failed decoding '{fpath}': {e}")
            return None

    def check_sharpness(
        self,
        bgr: np.ndarray,
        bbox: Optional[Tuple[int, int, int, int]] = None,
        is_astro: bool = False
    ) -> Tuple[bool, float]:
        h, w = bgr.shape[:2]
        sc = 1280.0 / max(w, h)
        gray = cv2.cvtColor(cv2.resize(bgr, (int(w * sc), int(h * sc))), cv2.COLOR_BGR2GRAY)
        if is_astro:
            _, mask = cv2.threshold(gray, 160, 255, cv2.THRESH_BINARY)
            coords = cv2.findNonZero(mask)
            if coords is None:
                return False, 0.0
            x, y, bw, bh = cv2.boundingRect(coords)
            roi = gray[max(0, y - 24):min(gray.shape[0], y + bh + 24),
                       max(0, x - 24):min(gray.shape[1], x + bw + 24)]
            v = float(cv2.Laplacian(roi, cv2.CV_64F).var())
            return v >= (self.subject_blur_threshold * 0.65), round(v, 2)
        if bbox is not None and bbox[2] > 20 and bbox[3] > 20:
            sx, sy, sw, sh = int(bbox[0] * sc), int(bbox[1] * sc), int(bbox[2] * sc), int(bbox[3] * sc)
            roi = gray[max(0, sy):min(gray.shape[0], sy + sh),
                       max(0, sx):min(gray.shape[1], sx + sw)]
            if roi.size > 0:
                v = float(cv2.Laplacian(roi, cv2.CV_64F).var())
                return v >= self.subject_blur_threshold, round(v, 2)
        v = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        return v >= self.blur_threshold, round(v, 2)

    def _classify(self, bgr: np.ndarray) -> Tuple[Optional[str], Optional[Tuple[int, int, int, int]], bool]:
        h, w = bgr.shape[:2]
        small = cv2.resize(bgr, (320, 180))
        b, g, r = cv2.split(small.astype(np.float32))
        mr, mg, mb = float(np.mean(r)), float(np.mean(g)), float(np.mean(b))
        is_uw = (mr < 0.48 * (0.5 * (mb + mg))) and (mb > 75 or mg > 75)

        if is_uw and self.marine_yolo is not None:
            for res in self.marine_yolo.predict(bgr, imgsz=640, conf=0.30, verbose=False):
                if len(res.boxes) > 0:
                    x1, y1, x2, y2 = map(int, res.boxes[0].xyxy[0])
                    return "marine_life", (x1, y1, x2 - x1, y2 - y1), True

        best_lbl = None
        best_box = None
        best_c = 0.0
        for res in self.general_yolo.predict(bgr, imgsz=640, conf=0.26, verbose=False):
            for box in res.boxes:
                cid = int(box.cls[0])
                conf = float(box.conf[0])
                if self.is_world_model and cid < len(self.wildlife_prompts):
                    raw_name = self.wildlife_prompts[cid]
                    lbl = "human" if raw_name in ("person", "portrait") else raw_name.replace(" ", "_")
                elif cid in self.COCO_MAP:
                    lbl = res.names.get(cid, self.COCO_MAP[cid]).replace(" ", "_")
                else:
                    continue
                # Prioritize birds/animals over human if both appear
                eff_conf = conf * (0.75 if lbl == "human" else 1.0)
                if eff_conf > best_c:
                    best_c = eff_conf
                    best_lbl = lbl
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    best_box = (x1, y1, x2 - x1, y2 - y1)
        if best_lbl is not None:
            if best_lbl != 'human' and best_box is not None:
                bx, by, bw, bh = best_box
                crop = bgr[max(0, by):min(h, by + bh), max(0, bx):min(w, bx + bw)]
                if crop.size > 0:
                    sp_lbl, _ = self.taxonomy.classify_crop(crop, best_lbl)
                    if sp_lbl:
                        best_lbl = sp_lbl
            return best_lbl, best_box, is_uw

        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        if float(np.mean(gray < 45)) > 0.72:
            _, br = cv2.threshold(gray, 175, 255, cv2.THRESH_BINARY)
            n, _, stats, _ = cv2.connectedComponentsWithStats(br)
            blobs = [stats[i] for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= 2]
            if len(blobs) >= 12:
                return "stars", None, False
            if 1 <= len(blobs) <= 5:
                lg = max(blobs, key=lambda s: s[cv2.CC_STAT_AREA])
                if lg[cv2.CC_STAT_AREA] >= 25:
                    moon_box = (
                        int(lg[cv2.CC_STAT_LEFT] * w / 320.0),
                        int(lg[cv2.CC_STAT_TOP] * h / 180.0),
                        int(lg[cv2.CC_STAT_WIDTH] * w / 320.0),
                        int(lg[cv2.CC_STAT_HEIGHT] * h / 180.0)
                    )
                    return "moon", moon_box, False

        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        edges = float(np.mean(cv2.Canny(gray, 60, 150) > 0))
        if edges < 0.015 and float(np.mean(hsv[:, :, 1])) < 45:
            return None, None, is_uw
        if is_uw and edges >= 0.02:
            return "marine_life", None, True
        if float(np.mean((hsv[:, :, 0] >= 35) & (hsv[:, :, 0] <= 85) & (hsv[:, :, 1] > 45))) > 0.22:
            return "nature", None, False
        if edges >= 0.025:
            return "landscape", None, False
        return None, None, is_uw

    @staticmethod
    def compute_dhash(bgr: np.ndarray) -> int:
        g = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (9, 8), interpolation=cv2.INTER_AREA)
        bits = "".join("1" if v else "0" for v in (g[:, 1:] > g[:, :-1]).flatten())
        return int(bits, 2)

    def scan_and_process_directory(
        self,
        image_dir: str,
        deduplicate_bursts: bool = True,
        burst_hamming_threshold: int = 8,
        scanned_prints: bool = False,
        override_year: Optional[int] = None
    ) -> Tuple[List[CatalogRecord], List[str], List[str]]:
        _, all_files = MediaScanner.find_media_recursive(image_dir)
        grouped = {}
        for fp in all_files:
            key = (os.path.dirname(os.path.abspath(fp)), os.path.splitext(os.path.basename(fp))[0])
            grouped.setdefault(key, []).append(fp)

        def _prio(p: str) -> int:
            ext = os.path.splitext(p)[1].lower()
            return 0 if ext == ".cr3" else (1 if ext == ".cr2" else (2 if ext in self.HEIF_EXTS else 3))

        cands, purge = [], []
        for (pdir, stem), paths in grouped.items():
            primary = sorted(paths, key=_prio)[0]
            bgr = self.decode_image(primary)
            if bgr is None:
                continue
            bgr = self.lens.undistort_frame(bgr)
            cat, bbox, is_uw = self._classify(bgr)
            if cat is None and not scanned_prints:
                purge.extend(paths)
                continue
            if cat is None and scanned_prints:
                cat = "human"
            is_astro = cat in ("moon", "stars")
            ok, sharp = self.check_sharpness(bgr, bbox, is_astro)
            if not ok and not (scanned_prints and sharp >= 2.0):
                purge.extend(paths)
                continue
            q = sharp * (1.35 if self.eye_enhancer.detect_animal_eye(bgr, bbox) else 1.0)
            uid = f"{os.path.basename(pdir)}_{stem}"
            cands.append(_Candidate(uid, paths, primary, bgr, cat, bbox, is_uw, is_astro, sharp, q, self.compute_dhash(bgr)))

        if deduplicate_bursts and not scanned_prints and cands:
            groups = [[cands[0]]]
            for c in cands[1:]:
                prev = groups[-1][-1]
                if c.category == prev.category and ((c.dhash ^ prev.dhash).bit_count() <= burst_hamming_threshold):
                    groups[-1].append(c)
                else:
                    groups.append([c])
            winners = []
            for g in groups:
                best = max(g, key=lambda x: x.quality)
                winners.append(best)
                for loser in g:
                    if loser.stem != best.stem:
                        purge.extend(loser.paths)
        else:
            winners = cands

        records, kept = [], []
        for c in winners:
            meta = MetadataService.extract_photo_metadata(c.primary_path)
            if override_year:
                meta.capture_year = int(override_year)
                meta.capture_date = f"{int(override_year)}-01-01 12:00:00"
            site = self.dive_site if self.dive_site != "Unknown Location" else (MetadataService.resolve_place_from_gps(meta.gps_coords) or self.dive_site)
            if c.is_underwater:
                small = cv2.resize(c.bgr, (320, 180))
                b, g, r = cv2.split(small.astype(np.float32))
                d = float(np.clip(1.0 - (np.mean(r) / (0.5 * (np.mean(b) + np.mean(g)) + 1e-5)), 0.0, 1.0))
                rb = round(float(np.clip(0.12 + d * 0.45, 0.12, 0.55)), 3)
                cl = round(float(np.clip(1.5 + d * 1.5, 1.5, 3.0)), 2)
                graded = self.color.grade_frame(c.bgr, ColorConfig(True, rb, 1.12, cl))
                if graded.dtype == np.uint16:
                    graded = (graded / 257).astype(np.uint8)
            else:
                rb, cl = 0.0, 1.5
                if c.is_astro:
                    graded = cv2.convertScaleAbs(c.bgr, alpha=1.08, beta=-4)
                else:
                    lab = cv2.cvtColor(c.bgr, cv2.COLOR_BGR2LAB)
                    l, a, b_ch = cv2.split(lab)
                    l = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8)).apply(l)
                    graded = cv2.cvtColor(cv2.merge([l, a, b_ch]), cv2.COLOR_LAB2BGR)

            if scanned_prints:
                graded = cv2.fastNlMeansDenoisingColored(graded, None, 5, 5, 7, 21)

            graded, eye_ok = self.eye_enhancer.enhance_subject_eye(graded, c.category, c.bbox)
            people = self.face_svc.identify_or_auto_enroll(graded, c.primary_path) if (self.face_svc is not None and c.category == "human") else []

            pid = f"R5MK2_{c.stem}"
            out_jpg = os.path.join(self.output_dir, f"{pid}_final.jpg")
            thumb_jpg = os.path.join(self.output_dir, f"{pid}_thumb.jpg")
            cv2.imwrite(out_jpg, graded, [cv2.IMWRITE_JPEG_QUALITY, 95])
            MetadataService.preserve_exif_to_jpeg(c.primary_path, out_jpg)
            h, w = graded.shape[:2]
            cv2.imwrite(thumb_jpg, cv2.resize(graded, (800, int(h * 800 / w))), [cv2.IMWRITE_JPEG_QUALITY, 88])
            decade_tag = f"decade:{(meta.capture_year // 10) * 10}s"
            tags = [f"sharpness:{c.sharpness}", decade_tag] + (["scanned_print"] if scanned_prints else []) + (["eye_enhanced"] if eye_ok else []) + people
            records.append(CatalogRecord(
                clip_id=pid, file_path=out_jpg, thumbnail_path=thumb_jpg, source_file=c.primary_path,
                dive_site=site, detected_label=c.category, duration_sec=0.0, resolution=f"{w}x{h}",
                is_vertical=(h > w), red_boost=rb, clahe_clip=cl, file_size_mb=os.path.getsize(out_jpg) / (1024 * 1024),
                media_type="photo", camera_model=meta.camera_model, lens_model=meta.lens_model,
                focal_length=meta.focal_length, aperture=meta.aperture, shutter_speed=meta.shutter_speed,
                iso=meta.iso, gps_coords=meta.gps_coords, people=", ".join(people),
                capture_year=meta.capture_year, capture_date=meta.capture_date, sharpness_score=c.sharpness,
                tags=", ".join(tags)
            ))
            kept.extend(c.paths)

        return records, kept, purge

    @staticmethod
    def split_album_page(bgr: np.ndarray, min_area_ratio: float = 0.06) -> List[np.ndarray]:
        h, w = bgr.shape[:2]
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        # Detect non-white paper prints on a bright scanner lid
        _, mask = cv2.threshold(gray, 238, 255, cv2.THRESH_BINARY_INV)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15)))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        crops = []
        for cnt in sorted(contours, key=lambda c: (cv2.boundingRect(c)[1] // 100, cv2.boundingRect(c)[0])):
            x, y, bw, bh = cv2.boundingRect(cnt)
            if (bw * bh) >= (w * h * min_area_ratio) and (bw * bh) <= (w * h * 0.90):
                crops.append(bgr[y:y + bh, x:x + bw])
        return crops if len(crops) >= 2 else [bgr]
