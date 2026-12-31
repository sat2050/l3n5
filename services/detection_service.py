import os
import cv2
import numpy as np
from typing import List, Tuple, Optional
from ultralytics import YOLO
from models import ClipJob, ColorConfig, TrackingConfig
from services.media_scanner import MediaScanner
from services.logging_service import LoggingService

class DetectionService:
    DEFAULT_MARINE_PROMPTS = [
        "cuttlefish", "mating cuttlefish", "octopus", "squid",
        "sea turtle", "manta ray", "stingray", "shark",
        "nudibranch", "moray eel", "reef fish", "scuba diver"
    ]

    def __init__(
        self,
        model_path: str = "yolov8s-worldv2.pt",
        conf_threshold: float = 0.22,
        sample_fps: float = 3.0,
        custom_prompts: Optional[List[str]] = None
    ):
        self.logger = LoggingService.get_logger("DetectionService")
        self.conf_threshold = conf_threshold
        self.sample_fps = sample_fps
        self.prompts = custom_prompts or self.DEFAULT_MARINE_PROMPTS
        self.is_world_model = False

        try:
            self.model = YOLO(model_path)
            if hasattr(self.model, "set_classes"):
                self.model.set_classes(self.prompts)
                self.is_world_model = True
                self.logger.info(f"Loaded YOLO-World v2 with {len(self.prompts)} marine taxonomy prompts.")
        except Exception as e:
            self.logger.warning(f"YOLO-World load fallback ({e}); loading yolov8s.pt.")
            self.model = YOLO("yolov8s.pt")

    @staticmethod
    def _fmt_ts(seconds: float) -> str:
        hrs, rem = divmod(max(0.0, seconds), 3600)
        mins, secs = divmod(rem, 60)
        return f"{int(hrs):02d}:{int(mins):02d}:{secs:06.3f}"

    def _detect_cephalopod_or_salience(
        self,
        frame: np.ndarray,
        prev_gray: Optional[np.ndarray] = None
    ) -> Tuple[bool, Tuple[int, int, int, int], str]:
        h, w = frame.shape[:2]
        small = cv2.resize(frame, (320, 180))
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

        color_mask = cv2.bitwise_not(cv2.inRange(hsv, (80, 40, 20), (135, 255, 255)))
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(gray)
        edges = cv2.Canny(clahe, 70, 170)
        texture_mask = cv2.dilate(edges, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)), iterations=2)

        motion_mask = np.zeros_like(gray)
        if prev_gray is not None and prev_gray.shape == gray.shape:
            diff = cv2.absdiff(gray, prev_gray)
            _, motion_mask = cv2.threshold(diff, 18, 255, cv2.THRESH_BINARY)
            motion_mask = cv2.dilate(motion_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))

        combined = cv2.bitwise_or(color_mask, cv2.bitwise_and(texture_mask, motion_mask))
        if prev_gray is None:
            combined = cv2.bitwise_or(color_mask, texture_mask)

        combined = cv2.morphologyEx(
            combined, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        )
        contours, _ = cv2.findContours(combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return False, (0, 0, 0, 0), ""

        largest = max(contours, key=cv2.contourArea)
        area_ratio = cv2.contourArea(largest) / (320.0 * 180.0)
        if 0.015 <= area_ratio <= 0.85:
            x, y, bw, bh = cv2.boundingRect(largest)
            bbox = (int(x * w / 320.0), int(y * h / 180.0), int(bw * w / 320.0), int(bh * h / 180.0))
            roi_gray = gray[y:y + bh, x:x + bw]
            label = "cephalopod_or_cuttlefish" if (roi_gray.size > 0 and float(np.std(roi_gray)) > 48.0) else "reef_subject"
            return True, bbox, label
        return False, (0, 0, 0, 0), ""

    def scan_directory(
        self,
        video_dir: str = ".",
        min_clip_sec: float = 2.5,
        merge_gap_sec: float = 2.5,
        pad_sec: float = 1.5
    ) -> Tuple[List[ClipJob], List[str]]:
        video_files, _ = MediaScanner.find_media_recursive(video_dir)
        self.logger.info(f"Found {len(video_files)} video(s) to scan in '{video_dir}'...")
        all_jobs, empty_videos = [], []

        for v_idx, vpath in enumerate(video_files, 1):
            self.logger.info(f"Scanning video [{v_idx}/{len(video_files)}]: {os.path.basename(vpath)}")
            cap = cv2.VideoCapture(vpath)
            if not cap.isOpened():
                continue
            fps = cap.get(cv2.CAP_PROP_FPS) or 60.0
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            dur = total_frames / fps
            step = max(1, int(round(fps / self.sample_fps)))
            hits = []
            prev_small_gray = None

            for fidx in range(0, total_frames, step):
                cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
                ret, frame = cap.read()
                if not ret:
                    break
                ts = fidx / fps
                curr_small_gray = cv2.cvtColor(cv2.resize(frame, (320, 180)), cv2.COLOR_BGR2GRAY)

                # Merge overlapping boxes (e.g., two mating cuttlefish side-by-side) into one pair bounding box
                pair_boxes = []
                best_conf = 0.0
                best_lbl = "marine_life"

                for r in self.model.predict(frame, imgsz=640, conf=self.conf_threshold, verbose=False):
                    for b in r.boxes:
                        cid = int(b.cls[0])
                        conf = float(b.conf[0])
                        lbl_name = (
                            self.prompts[cid]
                            if (self.is_world_model and cid < len(self.prompts))
                            else r.names.get(cid, "marine_life")
                        )
                        if lbl_name == "boat":
                            continue
                        x1, y1, x2, y2 = map(int, b.xyxy[0])
                        pair_boxes.append((x1, y1, x2, y2))
                        if conf > best_conf:
                            best_conf = conf
                            best_lbl = lbl_name.replace(" ", "_")

                if pair_boxes:
                    ux1 = min(b[0] for b in pair_boxes)
                    uy1 = min(b[1] for b in pair_boxes)
                    ux2 = max(b[2] for b in pair_boxes)
                    uy2 = max(b[3] for b in pair_boxes)
                    if len(pair_boxes) >= 2 and "cuttlefish" in best_lbl:
                        best_lbl = "mating_cuttlefish"
                    hits.append((ts, (ux1, uy1, ux2 - ux1, uy2 - uy1), best_lbl))
                else:
                    ok, sbox, slbl = self._detect_cephalopod_or_salience(frame, prev_small_gray)
                    if ok:
                        hits.append((ts, sbox, slbl))

                prev_small_gray = curr_small_gray

            cap.release()
            if not hits:
                empty_videos.append(vpath)
                continue

            segs = []
            s0, e0, b0, l0 = hits[0][0], hits[0][0], hits[0][1], hits[0][2]
            for ts, bx, lb in hits[1:]:
                if ts - e0 <= merge_gap_sec:
                    e0 = ts
                    if lb not in ("reef_subject", "marine_life"):
                        l0 = lb
                else:
                    segs.append((s0, e0, b0, l0))
                    s0, e0, b0, l0 = ts, ts, bx, lb
            segs.append((s0, e0, b0, l0))

            parent_tag = os.path.basename(os.path.dirname(os.path.abspath(vpath)))
            stem = os.path.splitext(os.path.basename(vpath))[0]
            cnt = 1
            frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 3840
            for st, en, bx, lb in segs:
                ps, pe = max(0.0, st - pad_sec), min(dur, en + pad_sec)
                if pe - ps < min_clip_sec:
                    continue
                # Pair-aware zoom: avoid over-cropping wide mating pairs
                zoom = 1.0 if (bx[2] > frame_w * 0.42) else 1.12
                all_jobs.append(ClipJob(
                    id=f"{parent_tag}_{stem}_auto{cnt:02d}",
                    source_file=vpath,
                    start_time=self._fmt_ts(ps),
                    end_time=self._fmt_ts(pe),
                    detected_label=lb,
                    color=ColorConfig(auto_depth=True),
                    tracking=TrackingConfig(enabled=True, initial_bbox=bx, crop_zoom=zoom)
                ))
                cnt += 1
            if cnt == 1:
                empty_videos.append(vpath)

        return all_jobs, empty_videos
