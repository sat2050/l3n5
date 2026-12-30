import os
import cv2
import numpy as np
from typing import List, Tuple, Optional
from ultralytics import YOLO
from models import ClipJob, ColorConfig, TrackingConfig
from services.media_scanner import MediaScanner
from services.logging_service import LoggingService

class DetectionService:
    MARINE_CANDIDATE_CLASSES = {
        0: "diver",
        14: "marine_bird_or_ray",
        15: "marine_creature",
        16: "marine_creature",
        21: "large_marine_animal",
        23: "marine_mammal_or_turtle"
    }

    def __init__(self, model_path: str = "yolov8n.pt", conf_threshold: float = 0.25, sample_fps: float = 3.0):
        self.logger = LoggingService.get_logger("DetectionService")
        self.conf_threshold = conf_threshold
        self.sample_fps = sample_fps
        self.model = YOLO(model_path)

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
            bbox = (
                int(x * w / 320.0),
                int(y * h / 180.0),
                int(bw * w / 320.0),
                int(bh * h / 180.0)
            )
            roi_gray = gray[y:y + bh, x:x + bw]
            label = "cephalopod_or_cuttlefish" if (roi_gray.size > 0 and float(np.std(roi_gray)) > 48.0) else "reef_subject"
            return True, bbox, label

        return False, (0, 0, 0, 0), ""

    def scan_directory(
        self,
        video_dir: str = ".",
        min_clip_sec: float = 2.0,
        merge_gap_sec: float = 2.5,
        pad_sec: float = 1.5
    ) -> Tuple[List[ClipJob], List[str]]:
        video_files, _ = MediaScanner.find_media_recursive(video_dir)
        all_jobs = []
        empty_videos = []

        for vpath in video_files:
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

                best_box = None
                best_conf = 0.0
                best_lbl = "marine_life"
                for r in self.model.predict(frame, imgsz=640, conf=self.conf_threshold, verbose=False):
                    for b in r.boxes:
                        cid = int(b.cls[0])
                        conf = float(b.conf[0])
                        if conf > best_conf and cid != 8:
                            x1, y1, x2, y2 = map(int, b.xyxy[0])
                            best_box = (x1, y1, x2 - x1, y2 - y1)
                            best_conf = conf
                            best_lbl = self.MARINE_CANDIDATE_CLASSES.get(cid, r.names.get(cid, "marine_life"))

                if best_box is not None:
                    hits.append((ts, best_box, best_lbl))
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
                    if lb == "cephalopod_or_cuttlefish":
                        l0 = lb
                else:
                    segs.append((s0, e0, b0, l0))
                    s0, e0, b0, l0 = ts, ts, bx, lb
            segs.append((s0, e0, b0, l0))

            parent_tag = os.path.basename(os.path.dirname(os.path.abspath(vpath)))
            stem = os.path.splitext(os.path.basename(vpath))[0]
            cnt = 1
            for st, en, bx, lb in segs:
                ps = max(0.0, st - pad_sec)
                pe = min(dur, en + pad_sec)
                if pe - ps < min_clip_sec:
                    continue
                all_jobs.append(ClipJob(
                    id=f"{parent_tag}_{stem}_auto{cnt:02d}",
                    source_file=vpath,
                    start_time=self._fmt_ts(ps),
                    end_time=self._fmt_ts(pe),
                    detected_label=lb,
                    color=ColorConfig(auto_depth=True),
                    tracking=TrackingConfig(enabled=True, initial_bbox=bx, crop_zoom=1.15)
                ))
                cnt += 1
            if cnt == 1:
                empty_videos.append(vpath)

        return all_jobs, empty_videos
