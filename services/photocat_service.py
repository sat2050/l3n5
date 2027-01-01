import hashlib
import os
import shutil
from datetime import datetime
from typing import Dict, List, Optional
import cv2
import numpy as np
from send2trash import send2trash
from services.media_scanner import MediaScanner
from services.metadata_service import MetadataService
from services.transform_service import TransformService
from services.logging_service import LoggingService

class PhotoCatService:
    SCREEN_DIMS = {(1080, 1920), (1920, 1080), (1170, 2532), (1284, 2778), (1290, 2796), (1440, 3120), (2560, 1440), (3840, 2160)}

    def __init__(self, target_dir: str = "."):
        self.target_dir = os.path.abspath(target_dir)
        self.logger = LoggingService.get_logger("PhotoCatService")

    @staticmethod
    def _dhash_and_stats(fp: str) -> Optional[dict]:
        bgr = cv2.imread(fp)
        if bgr is None:
            return None
        h, w = bgr.shape[:2]
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        sg = cv2.resize(gray, (9, 8))
        bits = "".join("1" if sg[r, c] > sg[r, c + 1] else "0" for r in range(8) for c in range(8))
        hero = TransformService.score_perceptual_hero_quality(bgr)
        mean_luma = float(np.mean(gray))
        std_luma = float(np.std(gray))
        is_screenshot = ((w, h) in PhotoCatService.SCREEN_DIMS and std_luma < 45.0) or "screenshot" in os.path.basename(fp).lower()
        is_blank = mean_luma < 14.0 or mean_luma > 245.0 or std_luma < 8.0
        return {
            "dhash": bits, "w": w, "h": h, "hero_score": hero["hero_score"],
            "sharpness": hero["sharpness"], "is_screenshot": is_screenshot, "is_blank": is_blank
        }

    @staticmethod
    def _hamming(h1: str, h2: str) -> int:
        return sum(a != b for a, b in zip(h1, h2))

    def analyze_clutter_and_duplicates(self, folder: str = "", sim_threshold: int = 8) -> dict:
        root = os.path.abspath(folder) if folder.strip() else self.target_dir
        _, pics = MediaScanner.find_media_recursive(root)
        records = []
        for p in pics:
            ap = os.path.abspath(p)
            st = self._dhash_and_stats(ap)
            if st:
                st["path"] = ap
                st["name"] = os.path.basename(ap)
                st["size_mb"] = round(os.path.getsize(ap) / (1024 * 1024), 2)
                records.append(st)

        # Group visually similar / burst / duplicate images and pick the highest Hero Score as Best Shot
        visited = set()
        similar_groups = []
        junk_files = []
        reclaim_mb = 0.0

        for i, rec in enumerate(records):
            if rec["is_screenshot"] or rec["is_blank"] or rec["sharpness"] < 35.0:
                reason = "screenshot" if rec["is_screenshot"] else ("blank_exposure" if rec["is_blank"] else "blurry")
                junk_files.append({"path": rec["path"], "name": rec["name"], "size_mb": rec["size_mb"], "reason": reason})
                reclaim_mb += rec["size_mb"]
                visited.add(i)

        for i, rec in enumerate(records):
            if i in visited:
                continue
            cluster = [rec]
            visited.add(i)
            for j in range(i + 1, len(records)):
                if j not in visited and self._hamming(rec["dhash"], records[j]["dhash"]) <= sim_threshold:
                    cluster.append(records[j])
                    visited.add(j)
            if len(cluster) > 1:
                cluster.sort(key=lambda x: (x["hero_score"], x["w"] * x["h"]), reverse=True)
                best = cluster[0]
                dups = cluster[1:]
                reclaim_mb += sum(d["size_mb"] for d in dups)
                similar_groups.append({
                    "best": {"path": best["path"], "name": best["name"], "hero_score": best["hero_score"]},
                    "duplicates": [{"path": d["path"], "name": d["name"], "size_mb": d["size_mb"], "hero_score": d["hero_score"]} for d in dups]
                })

        return {
            "folder": root,
            "total_photos": len(records),
            "similar_groups": similar_groups,
            "junk_files": junk_files,
            "reclaimable_mb": round(reclaim_mb, 2)
        }

    def clean_duplicates_and_junk(self, paths: List[str]) -> dict:
        trashed = 0
        freed_mb = 0.0
        for p in paths:
            if p and os.path.exists(p):
                freed_mb += os.path.getsize(p) / (1024 * 1024)
                send2trash(os.path.abspath(p))
                trashed += 1
        return {"ok": True, "trashed": trashed, "freed_mb": round(freed_mb, 2)}

    def organize_and_batch_rename(
        self,
        src_folder: str,
        dest_root: str,
        site_tag: str = "Trip",
        max_dim: int = 0,
        copy_mode: bool = True
    ) -> dict:
        _, pics = MediaScanner.find_media_recursive(src_folder)
        os.makedirs(dest_root, exist_ok=True)
        organized = 0

        for idx, p in enumerate(sorted(pics), 1):
            meta = MetadataService.extract_photo_metadata(p)
            dt_str = (meta.capture_date or "").replace(":", "").replace("-", "").replace(" ", "_")[:8]
            if not dt_str:
                dt_str = datetime.fromtimestamp(os.path.getmtime(p)).strftime("%Y%m%d")
            yr = dt_str[:4]
            ym = f"{dt_str[:4]}-{dt_str[4:6]}"
            cam = (meta.camera_model or "Cam").replace(" ", "")[:14]
            ext = os.path.splitext(p)[1].lower()
            clean_site = site_tag.strip().replace(" ", "_") or "Media"

            sub_dir = os.path.join(dest_root, yr, f"{ym}_{clean_site}")
            os.makedirs(sub_dir, exist_ok=True)
            new_name = f"{dt_str}_{clean_site}_{cam}_{idx:04d}{ext}"
            out_path = os.path.join(sub_dir, new_name)

            if max_dim > 0 and ext in (".jpg", ".jpeg", ".png", ".webp"):
                bgr = cv2.imread(p)
                if bgr is not None:
                    h, w = bgr.shape[:2]
                    if max(h, w) > max_dim:
                        scale = max_dim / float(max(h, w))
                        bgr = cv2.resize(bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
                    out_jpg = os.path.splitext(out_path)[0] + ".jpg"
                    cv2.imwrite(out_jpg, bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
                    organized += 1
                    continue

            if copy_mode:
                shutil.copy2(p, out_path)
            else:
                shutil.move(p, out_path)
            organized += 1

        return {"ok": True, "organized": organized, "dest_root": os.path.abspath(dest_root)}
