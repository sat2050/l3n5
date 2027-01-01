import os
import uuid
import cv2
import numpy as np
from typing import List, Tuple, Optional
from ultralytics import YOLO
from models import ClipJob, ColorConfig, TrackingConfig
from services.media_scanner import MediaScanner
from services.logging_service import LoggingService

class DetectionService:
    DEFAULT_MARINE_PROMPTS = [
        "nudibranch", "seahorse", "pygmy seahorse", "cuttlefish",
        "mating cuttlefish", "octopus", "squid", "shark", "reef shark",
        "manta ray", "stingray", "stonefish", "scorpionfish", "frogfish",
        "snapper", "pufferfish", "boxfish", "trevally", "moray eel",
        "sea turtle", "moon", "crescent moon", "planet", "saturn", "jupiter", "nebula", "milky way", "small reef fish", "scuba diver"
    ]

    def __init__(
        self,
        model_path: str = "yolov8s-worldv2.pt",
        conf_threshold: float = 0.32,
        sample_fps: float = 3.0,
        custom_prompts: Optional[List[str]] = None,
        specialist_model_path: Optional[str] = "marine_yolov8s.pt",
        dataset_dir: str = "./marine_dataset",
        harvest_samples: bool = False,
        pseudo_label_conf: float = 0.72
    ):
        self.logger = LoggingService.get_logger("DetectionService")
        self.conf_threshold = conf_threshold
        self.sample_fps = sample_fps
        self.prompts = custom_prompts or self.DEFAULT_MARINE_PROMPTS
        self.dataset_dir = dataset_dir
        self.harvest_samples = harvest_samples
        self.pseudo_label_conf = pseudo_label_conf
        self.is_world_model = False
        self.specialist_model = None

        try:
            self.model = YOLO(model_path)
            if hasattr(self.model, "set_classes"):
                self.model.set_classes(self.prompts)
                self.is_world_model = True
                self.logger.info(f"Loaded YOLO-World v2 with {len(self.prompts)} reef/macro prompts.")
        except Exception as e:
            self.logger.warning(f"YOLO-World load fallback ({e}); loading yolov8s.pt.")
            self.model = YOLO("yolov8s.pt")

        if specialist_model_path and os.path.exists(specialist_model_path):
            try:
                self.specialist_model = YOLO(specialist_model_path)
                self.logger.info(f"Loaded fine-tuned marine specialist model: {specialist_model_path}")
            except Exception as e:
                self.logger.warning(f"Could not load specialist model '{specialist_model_path}': {e}")

        if self.harvest_samples:
            os.makedirs(os.path.join(self.dataset_dir, "images", "train"), exist_ok=True)
            os.makedirs(os.path.join(self.dataset_dir, "labels", "train"), exist_ok=True)
            os.makedirs(os.path.join(self.dataset_dir, "review_queue"), exist_ok=True)

    @staticmethod
    def _fmt_ts(seconds: float) -> str:
        hrs, rem = divmod(max(0.0, seconds), 3600)
        mins, secs = divmod(rem, 60)
        return f"{int(hrs):02d}:{int(mins):02d}:{secs:06.3f}"

    def _harvest_training_sample(
        self,
        frame: np.ndarray,
        boxes_with_cls: List[Tuple[int, Tuple[int, int, int, int], float]],
        is_uncertain: bool = False
    ) -> None:
        if not self.harvest_samples or not boxes_with_cls:
            return
        h, w = frame.shape[:2]
        uid = uuid.uuid4().hex[:12]
        if is_uncertain:
            img_path = os.path.join(self.dataset_dir, "review_queue", f"camo_{uid}.jpg")
            lbl_path = os.path.join(self.dataset_dir, "review_queue", f"camo_{uid}.txt")
        else:
            img_path = os.path.join(self.dataset_dir, "images", "train", f"auto_{uid}.jpg")
            lbl_path = os.path.join(self.dataset_dir, "labels", "train", f"auto_{uid}.txt")

        cv2.imwrite(img_path, frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
        lines = []
        for cid, (x1, y1, x2, y2), _ in boxes_with_cls:
            cx = ((x1 + x2) / 2.0) / w
            cy = ((y1 + y2) / 2.0) / h
            bw = (x2 - x1) / w
            bh = (y2 - y1) / h
            lines.append(f"{cid} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
        with open(lbl_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")

    def _detect_cryptic_reef_organism(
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
            _, motion_mask = cv2.threshold(diff, 16, 255, cv2.THRESH_BINARY)
            motion_mask = cv2.dilate(motion_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))

        combined = cv2.bitwise_or(color_mask, cv2.bitwise_and(texture_mask, motion_mask))
        if prev_gray is None:
            combined = cv2.bitwise_or(color_mask, texture_mask)

        combined = cv2.morphologyEx(
            combined, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        )
        contours, _ = cv2.findContours(combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return False, (0, 0, 0, 0), ""

        largest = max(contours, key=cv2.contourArea)
        area_ratio = cv2.contourArea(largest) / (320.0 * 180.0)

        if 0.005 <= area_ratio <= 0.85:
            x, y, bw, bh = cv2.boundingRect(largest)
            bbox = (int(x * w / 320.0), int(y * h / 180.0), int(bw * w / 320.0), int(bh * h / 180.0))
            roi_gray = gray[y:y + bh, x:x + bw]
            roi_sat = hsv[y:y + bh, x:x + bw, 1]
            if area_ratio < 0.03 and roi_sat.size > 0 and float(np.mean(roi_sat)) > 95.0:
                label = "macro_nudibranch_or_reef"
            elif roi_gray.size > 0 and float(np.std(roi_gray)) > 48.0:
                label = "cephalopod_or_cuttlefish"
            else:
                label = "cryptic_reef_organism"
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
            frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 3840
            dur = total_frames / fps
            step = max(1, int(round(fps / self.sample_fps)))
            hits = []
            prev_small_gray = None
            harvested_this_video = 0

            for fidx in range(0, total_frames, step):
                cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
                ret, frame = cap.read()
                if not ret:
                    break
                ts = fidx / fps
                curr_small_gray = cv2.cvtColor(cv2.resize(frame, (320, 180)), cv2.COLOR_BGR2GRAY)

                pair_boxes = []
                labeled_boxes = []
                high_conf_boxes = []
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
                        if conf >= self.pseudo_label_conf and cid < len(self.prompts):
                            high_conf_boxes.append((cid, (x1, y1, x2, y2), conf))
                        if conf > best_conf:
                            best_conf = conf
                            best_lbl = lbl_name.replace(" ", "_")

                if self.specialist_model is not None:
                    for r in self.specialist_model.predict(frame, imgsz=640, conf=self.conf_threshold, half=True, verbose=False):
                        for b in r.boxes:
                            cid = int(b.cls[0])
                            conf = float(b.conf[0])
                            lbl_name = r.names.get(cid, "reef_organism")
                            x1, y1, x2, y2 = map(int, b.xyxy[0])
                            pair_boxes.append((x1, y1, x2, y2))
                            if conf >= self.pseudo_label_conf:
                                high_conf_boxes.append((cid, (x1, y1, x2, y2), conf))
                            if conf * 1.15 > best_conf:
                                best_conf = conf * 1.15
                                best_lbl = lbl_name.replace(" ", "_")

                if high_conf_boxes and harvested_this_video < 12 and (fidx % (step * 6) == 0):
                    self._harvest_training_sample(frame, high_conf_boxes, is_uncertain=False)
                    harvested_this_video += 1

                if pair_boxes:
                    # Focus on the marine organism rather than merging with a nearby scuba diver
                    organism_boxes = [
                        (ox1, oy1, ox2, oy2, lbl, cf)
                        for (ox1, oy1, ox2, oy2, lbl, cf) in labeled_boxes
                        if lbl not in ("scuba_diver", "diver", "human")
                    ]
                    target_list = organism_boxes if organism_boxes else labeled_boxes
                    hero = max(target_list, key=lambda x: x[5])
                    hx1, hy1, hx2, hy2, h_lbl, h_cf = hero

                    # Only merge boxes if multiple cuttlefish are present
                    cf_boxes = [b for b in organism_boxes if "cuttlefish" in b[4]]
                    if len(cf_boxes) >= 2:
                        hx1 = min(b[0] for b in cf_boxes)
                        hy1 = min(b[1] for b in cf_boxes)
                        hx2 = max(b[2] for b in cf_boxes)
                        hy2 = max(b[3] for b in cf_boxes)
                        h_lbl = "mating_cuttlefish"

                    hits.append((ts, (hx1, hy1, hx2 - hx1, hy2 - hy1), h_lbl, h_cf))
                else:
                    ok, sbox, slbl = self._detect_cryptic_reef_organism(frame, prev_small_gray)
                    if ok:
                        hits.append((ts, sbox, slbl))
                        if harvested_this_video < 8 and (fidx % (step * 8) == 0):
                            bx, by, bw, bh = sbox
                            self._harvest_training_sample(frame, [(0, (bx, by, bx + bw, by + bh), 0.5)], is_uncertain=True)
                            harvested_this_video += 1

                prev_small_gray = curr_small_gray

            cap.release()
            if not hits:
                empty_videos.append(vpath)
                continue

            segs = []
            cur_group = [hits[0]]
            for item in hits[1:]:
                if item[0] - cur_group[-1][0] <= merge_gap_sec:
                    cur_group.append(item)
                else:
                    segs.append(cur_group)
                    cur_group = [item]
            segs.append(cur_group)

            voted_segs = []
            for grp in segs:
                votes = {}
                for _, _, lb, cf in grp:
                    weight = cf * (0.4 if lb in ("reef_subject", "marine_life", "cryptic_reef_organism") else 1.0)
                    votes[lb] = votes.get(lb, 0.0) + weight
                best_clip_lbl = max(votes.items(), key=lambda kv: kv[1])[0]
                mid_box = grp[len(grp) // 2][1]
                voted_segs.append((grp[0][0], grp[-1][0], mid_box, best_clip_lbl))

            parent_tag = os.path.basename(os.path.dirname(os.path.abspath(vpath)))
            stem = os.path.splitext(os.path.basename(vpath))[0]
            cnt = 1
            for st, en, bx, lb in voted_segs:
                ps = max(0.0, st - pad_sec)
                pe = min(dur, en + pad_sec)
                if pe - ps < min_clip_sec:
                    continue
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
