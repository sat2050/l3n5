from typing import Optional
import sqlite3
import json
import mimetypes
import os
import re
import shutil
import subprocess
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs
import cv2
import numpy as np
from send2trash import send2trash
from models import CatalogRecord
from services.media_scanner import MediaScanner
from services.media_service import MediaService
from services.metadata_service import MetadataService
from services.catalog_service import CatalogService
from services.logging_service import LoggingService
from services.transform_service import TransformService
from services.photocat_service import PhotoCatService
from services.sidecar_service import SidecarService
from transforms.registry import TransformPipeline

class DumpEditorService:
    def __init__(self, dump_dir: str = ".", output_dir: str = "./processed", db_path: str = "./z0s0_catalog.db", default_site: str = "Unknown Location", port: int = 8766):
        self.dump_dir = os.path.abspath(dump_dir)
        self.output_dir = output_dir
        self.db_path = db_path
        self.default_site = default_site
        self.port = port
        self.catalog = CatalogService(db_path)
        self.logger = LoggingService.get_logger("DumpEditorService")
        os.makedirs(self.output_dir, exist_ok=True)
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS dump_analysis_cache ("
                "file_path TEXT PRIMARY KEY, file_size INTEGER, mtime REAL, "
                "sharpness REAL, quality TEXT, hero_score REAL, auto_focal TEXT, species TEXT)"
            )


    @staticmethod
    def _fmt_ts(sec: float) -> str:
        hrs, rem = divmod(max(0.0, float(sec)), 3600)
        mins, secs = divmod(rem, 60)
        return f"{int(hrs):02d}:{int(mins):02d}:{secs:06.3f}"

    @staticmethod
    def _decode_photo_preview_jpeg(fp: str) -> bytes:
        ext = os.path.splitext(fp)[1].lower()
        try:
            if ext in (".cr3", ".cr2"):
                import rawpy
                with rawpy.imread(fp) as raw:
                    rgb = raw.postprocess(use_camera_wb=True, half_size=True, output_bps=8)
                bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            elif ext in (".hif", ".heif", ".heic"):
                import pillow_heif
                from PIL import Image
                pillow_heif.register_heif_opener()
                bgr = cv2.cvtColor(np.array(Image.open(fp).convert("RGB")), cv2.COLOR_RGB2BGR)
            else:
                bgr = cv2.imread(fp, cv2.IMREAD_COLOR)
            if bgr is not None:
                h, w = bgr.shape[:2]
                if w > 1920:
                    bgr = cv2.resize(bgr, (1920, int(h * 1920 / w)))
                ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
                if ok:
                    return buf.tobytes()
        except Exception:
            pass
        return b""

    def list_dump_files(self, folder: str = "") -> list:
        target = os.path.abspath(folder) if folder.strip() else self.dump_dir
        if not os.path.exists(target):
            return []
        self.dump_dir = target
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            cache = {r["file_path"]: dict(r) for r in conn.execute("SELECT * FROM dump_analysis_cache").fetchall()}

        vids, pics = MediaScanner.find_media_recursive(target)
        items = []
        for idx, fp, ftype in [(i, v, "video") for i, v in enumerate(vids)] + [(len(vids) + i, p, "photo") for i, p in enumerate(pics)]:
            ap = os.path.abspath(fp)
            st = os.stat(ap)
            c = cache.get(ap)
            valid = bool(c and c["file_size"] == st.st_size and abs(c["mtime"] - st.st_mtime) < 1.0)
            items.append({
                "index": idx, "path": ap, "name": os.path.basename(ap),
                "folder": os.path.basename(os.path.dirname(ap)), "type": ftype,
                "size_mb": round(st.st_size / (1024 * 1024), 1),
                "sharpness": c["sharpness"] if valid else None,
                "quality": c["quality"] if valid else "unscanned",
                "hero_score": c["hero_score"] if valid else None,
                "auto_focal": c["auto_focal"] if valid else "",
                "species": c["species"] if valid else "",
                "sidecar": SidecarService.load(ap)
            })
        return items

    def analyze_file_quality(self, fp: str, ftype: str) -> dict:
        if not os.path.exists(fp):
            return {"sharpness": 0.0, "quality": "missing", "hero_score": 0, "species": "", "auto_focal": ""}
        bgr = None
        if ftype == "video":
            cap = cv2.VideoCapture(fp)
            tf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, tf // 2))
            ret, bgr = cap.read()
            cap.release()
        else:
            jpg = self._decode_photo_preview_jpeg(fp)
            if jpg:
                bgr = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            return {"sharpness": 0.0, "quality": "unreadable", "hero_score": 0, "species": "", "auto_focal": ""}
        metrics = TransformService.score_perceptual_hero_quality(bgr)
        species = self.auto_detect_photo_label(fp) if ftype == "photo" else ""
        ap = os.path.abspath(fp)
        st = os.stat(ap)
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO dump_analysis_cache (file_path, file_size, mtime, sharpness, quality, hero_score, auto_focal, species) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (ap, st.st_size, st.st_mtime, metrics["sharpness"], metrics["tier"], metrics["hero_score"], metrics["auto_focal"], species)
            )
        return {"sharpness": metrics["sharpness"], "quality": metrics["tier"], "hero_score": metrics["hero_score"], "auto_focal": metrics["auto_focal"], "species": species}

    def auto_detect_photo_label(self, fp: str) -> str:
        try:
            from ultralytics import YOLO
            from services.taxonomy_service import TaxonomyService
            if not hasattr(self, "_yolo_world"):
                self._prompts = ["jellyfish", "marine invertebrate", "fish", "bird", "mammal", "reptile", "person"]
                self._yolo_world = YOLO("yolov8s-worldv2.pt")
                if hasattr(self._yolo_world, "set_classes"):
                    self._yolo_world.set_classes(self._prompts)
                self._taxonomy = TaxonomyService()
            jpg = self._decode_photo_preview_jpeg(fp)
            if not jpg:
                return "no_preview"
            bgr = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
            h, w = bgr.shape[:2]
            best_grp, best_box, best_c = "", None, 0.0
            for r in self._yolo_world.predict(bgr, imgsz=1280, conf=0.14, verbose=False):
                for b in r.boxes:
                    cid, cf = int(b.cls[0]), float(b.conf[0])
                    if cid < len(self._prompts):
                        grp = self._prompts[cid]
                        eff = cf * (0.7 if grp == "person" else 1.0)
                        if eff > best_c:
                            best_c, best_grp, best_box = eff, grp, tuple(map(int, b.xyxy[0]))
            if not best_grp:
                return "unidentified"
            if best_grp == "person":
                return "person"
            x1, y1, x2, y2 = best_box
            crop = bgr[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]
            sp_lbl, _ = self._taxonomy.classify_crop(crop if crop.size > 0 else bgr, best_grp)
            return sp_lbl
        except Exception as e:
            return f"err:{type(e).__name__}"

    def grab_video_frame(self, src_path: str, ts_sec: float, label: str, site: str, people: str, tags: str, focal: str = "") -> dict:
        if not os.path.exists(src_path):
            return {"ok": False, "error": "Video not found."}
        cap = cv2.VideoCapture(src_path)
        cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, ts_sec) * 1000.0)
        ret, frm = cap.read()
        cap.release()
        if not ret or frm is None:
            return {"ok": False, "error": "Failed reading frame."}
        parent = os.path.basename(os.path.dirname(os.path.abspath(src_path)))
        stem = os.path.splitext(os.path.basename(src_path))[0]
        lbl = (label or "still_grab").strip().replace(" ", "_")
        cid = f"{parent}_{stem}_still_{int(ts_sec * 10)}"
        out_jpg = os.path.join(self.output_dir, f"{cid}_final.jpg")
        out_thm = os.path.join(self.output_dir, f"{cid}_thumb.jpg")
        cv2.imwrite(out_jpg, frm, [cv2.IMWRITE_JPEG_QUALITY, 95])
        h, w = frm.shape[:2]
        cv2.imwrite(out_thm, cv2.resize(frm, (800, max(1, int(h * 800 / w)))), [cv2.IMWRITE_JPEG_QUALITY, 90])
        meta = MetadataService.extract_video_metadata(src_path)
        tag_list = [lbl, "frame_grab"] + ([f"focal:{focal}"] if focal else []) + [t.strip() for t in tags.split(",") if t.strip()]
        self.catalog.upsert_clip(CatalogRecord(clip_id=cid, file_path=out_jpg, thumbnail_path=out_thm, source_file=src_path, dive_site=site.strip() or self.default_site, detected_label=lbl, duration_sec=0.0, resolution=f"{w}x{h}", is_vertical=(h > w), red_boost=0.0, clahe_clip=0.0, file_size_mb=os.path.getsize(out_jpg) / (1024 * 1024), media_type="photo", camera_model=meta.camera_model, people=people.strip(), capture_year=meta.capture_year, tags=", ".join(tag_list)))
        return {"ok": True, "created": cid}

    def _apply_grade_dict(self, bgr: np.ndarray, grade: dict, focal: str = "") -> np.ndarray:
        if not grade:
            return bgr
        bgr = TransformService.level_horizon_crop(bgr, float((grade or {}).get("horizon", 0.0)))
        f_xy = tuple(map(float, focal.split(","))) if (focal and "," in focal) else None
        from transforms.hsl_curves import HSLCurvesEngine
        from transforms.astrophotography import AstrophotographyEngine
        if float(grade.get('astro_wavelet', 0.0)) > 0.01:
            bgr = AstrophotographyEngine.enhance_lunar_or_planet(
                bgr, wavelet_strength=float(grade.get('astro_wavelet', 0.6)),
                deconv_iters=int(round(float(grade.get('astro_wavelet', 0.6)) * 8)),
                mineral_color=float(grade.get('mineral_moon', 0.35))
            )
        bgr = HSLCurvesEngine.apply_lift_gamma_gain(bgr, float(grade.get('lift', 0.0)), float(grade.get('gamma', 0.0)), float(grade.get('gain', 0.0)))
        bgr = HSLCurvesEngine.apply_8channel_hsl(bgr, grade.get('hsl', {}))
        return TransformService.full_color_grade(
            bgr,
            exposure=float(grade.get("exposure", 0.0)),
            contrast=float(grade.get("contrast", 0.0)),
            highlights=float(grade.get("highlights", 0.0)),
            shadows=float(grade.get("shadows", 0.0)),
            temp=float(grade.get("temp", 0.0)),
            tint=float(grade.get("tint", 0.0)),
            vibrance=float(grade.get("vibrance", 0.0)),
            saturation=float(grade.get("saturation", 0.0)),
            clarity=float(grade.get("clarity", 0.0)),
            dehaze=float(grade.get("dehaze", 0.0)),
            denoise=float(grade.get("denoise", 0.0)),
            bokeh=float(grade.get("bokeh", 0.0)),
            vignette=float(grade.get("vignette", 0.0)),
            lut_preset=str(grade.get("lut", "none")),
            focal_xy=f_xy
        )

    def export_segments(self, src_path: str, segments: list, site: str, people: str, tags: str, focal: str = "", speed: float = 1.0, grade: Optional[dict] = None) -> dict:
        if not os.path.exists(src_path):
            return {"ok": False, "error": "Source file not found."}
        parent = os.path.basename(os.path.dirname(os.path.abspath(src_path)))
        stem = os.path.splitext(os.path.basename(src_path))[0]
        media = MediaService(self.output_dir)
        meta = MetadataService.extract_video_metadata(src_path)
        resolved_site = site.strip() or self.default_site
        has_grade = bool(grade and any(
            (k == "lut" and v != "none") or (k != "lut" and abs(float(v)) > 0.01)
            for k, v in grade.items()
        ))
        created = []
        for idx, seg in enumerate(segments, 1):
            st, en = float(seg.get("start", 0.0)), float(seg.get("end", 0.0))
            lbl = (seg.get("label") or "marine_life").strip().replace(" ", "_")
            if en - st < 0.4:
                continue
            cid = f"{parent}_{stem}_cut{idx:02d}_{int(st)}_{int(en)}"
            out_mp4 = os.path.join(self.output_dir, f"{cid}_final.mp4")
            out_thm = os.path.join(self.output_dir, f"{cid}_thumb.jpg")
            tmp = media.trim_lossless(src_path, self._fmt_ts(st), self._fmt_ts(en), cid)
            if not os.path.exists(tmp):
                continue

            if has_grade:
                cap_in = cv2.VideoCapture(tmp)
                fps_in = cap_in.get(cv2.CAP_PROP_FPS) or 60.0
                w_in, h_in = int(cap_in.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap_in.get(cv2.CAP_PROP_FRAME_HEIGHT))
                graded_tmp = os.path.join(self.output_dir, f"{cid}_graded_tmp.mp4")
                pipe = media.open_render_pipe(tmp, graded_tmp, fps_in)
                while True:
                    ret, frm = cap_in.read()
                    if not ret:
                        break
                    g_frm = self._apply_grade_dict(frm, grade, focal)
                    if (g_frm.shape[1], g_frm.shape[0]) != (media.out_w, media.out_h):
                        g_frm = cv2.resize(g_frm, (media.out_w, media.out_h), interpolation=cv2.INTER_LANCZOS4)
                    pipe.stdin.write(g_frm.tobytes())
                pipe.stdin.close()
                pipe.wait()
                cap_in.release()
                os.remove(tmp)
                tmp = graded_tmp

            if abs(speed - 1.0) > 0.05:
                pts = round(1.0 / speed, 3)
                subprocess.run(["ffmpeg", "-y", "-i", tmp, "-vf", f"setpts={pts}*PTS", "-an", "-c:v", "hevc_nvenc", "-cq", "18", out_mp4], capture_output=True)
                os.remove(tmp)
            else:
                shutil.move(tmp, out_mp4)

            cap = cv2.VideoCapture(out_mp4)
            fps = cap.get(cv2.CAP_PROP_FPS) or 60.0
            total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, total_f // 2))
            ret, frm = cap.read()
            if ret:
                cv2.imwrite(out_thm, frm, [cv2.IMWRITE_JPEG_QUALITY, 92])
            cap.release()
            all_tags = [lbl, f"{w}x{h}", "manual_cut"] + ([f"lut:{grade.get('lut')}"] if grade and grade.get("lut") != "none" else []) + [t.strip() for t in tags.split(",") if t.strip()]
            self.catalog.upsert_clip(CatalogRecord(clip_id=cid, file_path=out_mp4, thumbnail_path=out_thm, source_file=src_path, dive_site=resolved_site, detected_label=lbl, duration_sec=round((en - st) / speed, 2), resolution=f"{w}x{h}", is_vertical=(h > w), red_boost=0.0, clahe_clip=0.0, file_size_mb=os.path.getsize(out_mp4) / (1024 * 1024), media_type="video", camera_model=meta.camera_model, gps_coords=meta.gps_coords, people=people.strip(), capture_year=meta.capture_year, capture_date=meta.capture_date, fps=fps, tags=", ".join(all_tags)))
            created.append(cid)
        return {"ok": True, "created": created}

    def keep_photo(self, src_path: str, label: str, site: str, people: str, tags: str, focal: str = "", rotate: int = 0, aspect: str = "original", grade: Optional[dict] = None) -> dict:
        if not os.path.exists(src_path):
            return {"ok": False, "error": "Photo not found."}
        parent = os.path.basename(os.path.dirname(os.path.abspath(src_path)))
        stem = os.path.splitext(os.path.basename(src_path))[0]
        lbl = (label or "wildlife").strip().replace(" ", "_")
        cid = f"{parent}_{stem}_keep"
        out_jpg = os.path.join(self.output_dir, f"{cid}_final.jpg")
        out_thm = os.path.join(self.output_dir, f"{cid}_thumb.jpg")
        img = None
        jpg_bytes = self._decode_photo_preview_jpeg(src_path)
        if jpg_bytes:
            img = cv2.imdecode(np.frombuffer(jpg_bytes, np.uint8), cv2.IMREAD_COLOR)
            if rotate == 90:
                img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
            elif rotate == 180:
                img = cv2.rotate(img, cv2.ROTATE_180)
            elif rotate == 270:
                img = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
            f_xy = tuple(map(float, focal.split(","))) if (focal and "," in focal) else None
            if img is not None:
                img = TransformService.level_horizon_crop(img, float((grade or {}).get("horizon", 0.0)))
            img = TransformService.smart_aspect_crop(img, aspect=aspect, focal_xy=f_xy)
            img = self._apply_grade_dict(img, grade or {}, focal)
            cv2.imwrite(out_jpg, img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        else:
            shutil.copy2(src_path, out_jpg)
            img = cv2.imread(out_jpg)
        h, w = (img.shape[0], img.shape[1]) if img is not None else (0, 0)
        if img is not None:
            cv2.imwrite(out_thm, cv2.resize(img, (800, max(1, int(h * 800 / max(w, 1))))), [cv2.IMWRITE_JPEG_QUALITY, 90])
        meta = MetadataService.extract_photo_metadata(src_path)
        all_tags = [lbl, "manual_keep"] + ([f"focal:{focal}"] if focal else []) + [t.strip() for t in tags.split(",") if t.strip()]
        self.catalog.upsert_clip(CatalogRecord(clip_id=cid, file_path=out_jpg, thumbnail_path=out_thm, source_file=src_path, dive_site=site.strip() or self.default_site, detected_label=lbl, duration_sec=0.0, resolution=f"{w}x{h}", is_vertical=(h > w), red_boost=0.0, clahe_clip=0.0, file_size_mb=os.path.getsize(out_jpg) / (1024 * 1024), media_type="photo", camera_model=meta.camera_model, lens_model=meta.lens_model, people=people.strip(), capture_year=meta.capture_year, capture_date=meta.capture_date, tags=", ".join(all_tags)))
        return {"ok": True, "created": [cid]}


    def bulk_action(self, action: str, paths: list, label: str = "", site: str = "", people: str = "", tags: str = "") -> dict:
        count = 0
        for p in paths:
            if action == "trash" and p and os.path.exists(p):
                send2trash(os.path.abspath(p))
                count += 1
            elif action == "keep_photo" and p and os.path.exists(p):
                if self.keep_photo(p, label, site, people, tags).get("ok"):
                    count += 1
        return {"ok": True, "count": count}

    def generate_dump_report(
        self,
        folder: str = "",
        site: str = "",
        auto_trash_rejects: bool = False,
        auto_keep_heroes: bool = False,
        aspect: str = "original",
        dehaze: float = 0.0,
        denoise: float = 0.0,
        contrast: float = 0.0,
        tint: int = 0
    ) -> dict:
        items = self.list_dump_files(folder)
        resolved_site = site.strip() or self.default_site
        results = []
        counts = {"hero": 0, "good": 0, "reject": 0, "trashed": 0, "kept_heroes": 0}

        for item in items:
            metrics = self.analyze_file_quality(item["path"], item["type"])
            row = {**item, **metrics}
            tier = row.get("quality", "reject")
            if tier in counts:
                counts[tier] += 1

            if auto_trash_rejects and tier == "reject" and os.path.exists(row["path"]):
                send2trash(os.path.abspath(row["path"]))
                row["action"] = "trashed"
                counts["trashed"] += 1
            elif auto_keep_heroes and tier == "hero" and row["type"] == "photo":
                res = self.keep_photo(
                    row["path"], row.get("species") or "wildlife", resolved_site,
                    "", "cli_hero", row.get("auto_focal", ""), 0,
                    aspect, dehaze, denoise, contrast, tint
                )
                if res.get("ok"):
                    row["action"] = "cataloged_hero"
                    counts["kept_heroes"] += 1
            else:
                row["action"] = "analyzed"
            results.append(row)

        results.sort(key=lambda x: x.get("hero_score") or 0.0, reverse=True)
        json_out = os.path.join(self.output_dir, "dump_analysis_report.json")
        html_out = os.path.join(self.output_dir, "dump_analysis_report.html")

        summary = {
            "dump_dir": self.dump_dir,
            "site": resolved_site,
            "total_files": len(results),
            "counts": counts,
            "items": results
        }
        with open(json_out, "w", encoding="utf-8", newline="") as f:
            json.dump(summary, f, indent=2)

        rows_html = []
        for r in results:
            badge_bg = "#065f46" if r["quality"] == "hero" else ("#1e40af" if r["quality"] == "good" else "#7f1d1d")
            rows_html.append(
                f"<tr><td>{r['name']}</td><td>{r['type'].upper()}</td>"
                f"<td><span style='background:{badge_bg};padding:2px 8px;border-radius:10px'>{r['quality'].upper()} ({r.get('hero_score', 0)})</span></td>"
                f"<td>{r.get('sharpness', 0)}</td><td>{r.get('species') or '-'}</td>"
                f"<td>{r.get('auto_focal') or '-'}</td><td>{r['size_mb']} MB</td><td>{r['action']}</td></tr>"
            )

        html_doc = (
            "<!DOCTYPE html><html><head><meta charset='utf-8'><title>L3N5_z0s0 Dump Analysis Report</title>"
            "<style>body{background:#061117;color:#e2f1f8;font-family:system-ui,sans-serif;padding:24px}"
            "table{width:100%;border-collapse:collapse;margin-top:16px;background:#0a1c26}"
            "th,td{padding:10px;border-bottom:1px solid #1e495e;text-align:left;font-size:0.86rem}"
            "th{background:#0f2936;color:#38bdf8}</style></head><body>"
            f"<h2 style='color:#38bdf8'>Camera Dump Analysis Report — {resolved_site}</h2>"
            f"<p>Folder: <code>{self.dump_dir}</code> | Total: <b>{len(results)}</b> | "
            f"Hero: <b>{counts['hero']}</b> | Good: <b>{counts['good']}</b> | Reject: <b>{counts['reject']}</b> | "
            f"Auto-Kept Heroes: <b>{counts['kept_heroes']}</b> | Trashed: <b>{counts['trashed']}</b></p>"
            "<table><thead><tr><th>File</th><th>Type</th><th>Hero Tier</th><th>Sharpness</th><th>Species (BioCLIP)</th><th>Auto Focal</th><th>Size</th><th>Action</th></tr></thead>"
            f"<tbody>{''.join(rows_html)}</tbody></table></body></html>"
        )
        with open(html_out, "w", encoding="utf-8", newline="") as f:
            f.write(html_doc)

        summary["json_report"] = os.path.abspath(json_out)
        summary["html_report"] = os.path.abspath(html_out)
        return summary

    def _get_browser_playable_video(self, fp: str) -> str:
        try:
            probe = subprocess.run(
                ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=codec_name,pix_fmt", "-of", "default=noprint_wrappers=1:nokey=1", fp],
                capture_output=True, text=True, timeout=10
            )
            info = probe.stdout.lower()
            # If already 8-bit H.264, stream original directly
            if "h264" in info and "10le" not in info:
                return fp

            import hashlib
            st = os.stat(fp)
            key = hashlib.md5(f"{fp}_{st.st_size}_{st.st_mtime}".encode("utf-8")).hexdigest()[:12]
            proxy_dir = os.path.join(self.output_dir, "_preview_proxies")
            os.makedirs(proxy_dir, exist_ok=True)
            proxy_mp4 = os.path.join(proxy_dir, f"proxy_{key}.mp4")
            if os.path.exists(proxy_mp4) and os.path.getsize(proxy_mp4) > 1024:
                return proxy_mp4

            # Fast GPU NVENC 720p H.264 proxy for instant browser playback & scrubbing
            cmd = [
                "ffmpeg", "-y", "-v", "error", "-i", fp,
                "-vf", "scale=-2:720", "-c:v", "h264_nvenc", "-preset", "p1", "-cq", "24",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                "-c:a", "aac", "-b:a", "128k", proxy_mp4
            ]
            res = subprocess.run(cmd, capture_output=True)
            if res.returncode != 0 or not os.path.exists(proxy_mp4):
                cmd[cmd.index("h264_nvenc")] = "libx264"
                cmd[cmd.index("p1")] = "ultrafast"
                subprocess.run(cmd, capture_output=True)
            return proxy_mp4 if os.path.exists(proxy_mp4) else fp
        except Exception:
            return fp

    def render_exact_graded_preview(self, fp: str, ftype: str, ts_sec: float, grade: dict, focal: str = "", horizon: float = 0.0) -> dict:
        if not os.path.exists(fp):
            return {"ok": False}
        bgr = None
        if ftype == "video":
            cap = cv2.VideoCapture(fp)
            cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, ts_sec) * 1000.0)
            ret, bgr = cap.read()
            cap.release()
        else:
            jpg = self._decode_photo_preview_jpeg(fp)
            if jpg:
                bgr = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            return {"ok": False}

        h, w = bgr.shape[:2]
        if w > 1280:
            bgr = cv2.resize(bgr, (1280, int(h * 1280 / w)))
        raw_small = bgr.copy()
        leveled = TransformService.level_horizon_crop(bgr, angle_deg=horizon)
        graded = self._apply_grade_dict(leveled, grade, focal)
        hist = TransformService.compute_rgb_histogram_data(graded)

        import base64
        _, b_raw = cv2.imencode(".jpg", raw_small, [cv2.IMWRITE_JPEG_QUALITY, 85])
        _, b_grd = cv2.imencode(".jpg", graded, [cv2.IMWRITE_JPEG_QUALITY, 88])
        return {
            "ok": True,
            "raw_b64": base64.b64encode(b_raw.tobytes()).decode("ascii"),
            "graded_b64": base64.b64encode(b_grd.tobytes()).decode("ascii"),
            "hist": hist
        }

    def auto_find_video_cuts(self, fp: str) -> list:
        if not os.path.exists(fp):
            return []
        from services.detection_service import DetectionService
        det = DetectionService(conf_threshold=0.30, sample_fps=2.0, harvest_samples=False)
        jobs, _ = det.scan_directory(os.path.dirname(fp), min_clip_sec=2.0, merge_gap_sec=2.5, pad_sec=1.0)
        ap = os.path.abspath(fp)
        cuts = []
        for j in jobs:
            if os.path.abspath(j.source_file) == ap:
                p1 = [float(x) for x in j.start_time.split(":")]
                p2 = [float(x) for x in j.end_time.split(":")]
                s_sec = round(p1[0] * 3600 + p1[1] * 60 + p1[2], 1)
                e_sec = round(p2[0] * 3600 + p2[1] * 60 + p2[2], 1)
                cuts.append({"start": s_sec, "end": e_sec, "label": j.detected_label})
        return cuts

    def manage_user_presets(self, action: str, name: str = "", grade: Optional[dict] = None) -> dict:
        pfile = os.path.join("config", "user_grade_presets.json")
        os.makedirs("config", exist_ok=True)
        presets = {}
        if os.path.exists(pfile):
            with open(pfile, "r", encoding="utf-8") as f:
                presets = json.load(f)
        if action == "save" and name.strip() and grade:
            presets[name.strip()] = grade
            with open(pfile, "w", encoding="utf-8", newline="\n") as f:
                json.dump(presets, f, indent=2)
        return presets

    def _build_html(self) -> str:
        with open(os.path.join('web', 'dump_studio.html'), 'r', encoding='utf-8') as f:
            return f.read()


    def serve(self) -> None:
        svc = self
        page = self._build_html().encode("utf-8")

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                pass

            def do_GET(self):
                u = urlparse(self.path)
                if u.path.startswith("/static/"):
                    fp_s = os.path.join("web", os.path.basename(u.path))
                    if os.path.exists(fp_s):
                        ctype = "text/css" if fp_s.endswith(".css") else "application/javascript"
                        with open(fp_s, "rb") as sf:
                            data = sf.read()
                        self.send_response(200)
                        self.send_header("Content-Type", ctype)
                        self.end_headers()
                        self.wfile.write(data)
                    else:
                        self.send_error(404)
                elif u.path == "/":
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.end_headers()
                    self.wfile.write(page)
                elif u.path == "/api/files":
                    flist = svc.list_dump_files(parse_qs(u.query).get("dir", [""])[0])
                    payload = json.dumps({"dir": svc.dump_dir, "site": svc.default_site, "files": flist}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(payload)
                elif u.path == "/api/photocat_scan":
                    res = PhotoCatService(svc.dump_dir).analyze_clutter_and_duplicates()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(json.dumps(res).encode("utf-8"))
                elif u.path == "/api/analyze":
                    qs = parse_qs(u.query)
                    res = svc.analyze_file_quality(qs.get("path", [""])[0], qs.get("type", ["photo"])[0])
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(json.dumps(res).encode("utf-8"))
                elif u.path == "/api/detect_photo":
                    lbl = svc.auto_detect_photo_label(parse_qs(u.query).get("path", [""])[0])
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(json.dumps({"label": lbl}).encode("utf-8"))
                elif u.path == "/stream":
                    fp = parse_qs(u.query).get("path", [""])[0]
                    if not fp or not os.path.exists(fp):
                        self.send_error(404)
                        return
                    if os.path.splitext(fp)[1].lower() in (".cr3", ".cr2", ".hif", ".heif", ".heic"):
                        jpg_bytes = svc._decode_photo_preview_jpeg(fp)
                        if jpg_bytes:
                            self.send_response(200)
                            self.send_header("Content-Type", "image/jpeg")
                            self.send_header("Content-Length", str(len(jpg_bytes)))
                            self.end_headers()
                            self.wfile.write(jpg_bytes)
                            return
                    if os.path.splitext(fp)[1].lower() in (".mp4", ".mov", ".m4v", ".mkv"):
                        fp = svc._get_browser_playable_video(fp)
                    fsize = os.path.getsize(fp)
                    ctype = mimetypes.guess_type(fp)[0] or "application/octet-stream"
                    rng = self.headers.get("Range")
                    if rng:
                        m = re.match(r"bytes=(\d+)-(\d*)", rng)
                        s, e = int(m.group(1)), int(m.group(2)) if m.group(2) else fsize - 1
                        self.send_response(206)
                        self.send_header("Content-Type", ctype)
                        self.send_header("Accept-Ranges", "bytes")
                        self.send_header("Content-Range", f"bytes {s}-{e}/{fsize}")
                        self.send_header("Content-Length", str(e - s + 1))
                        self.end_headers()
                        with open(fp, "rb") as f:
                            f.seek(s)
                            self.wfile.write(f.read(e - s + 1))
                    else:
                        self.send_response(200)
                        self.send_header("Content-Type", ctype)
                        self.send_header("Accept-Ranges", "bytes")
                        self.send_header("Content-Length", str(fsize))
                        self.end_headers()
                        with open(fp, "rb") as f:
                            self.wfile.write(f.read())

            def do_POST(self):
                length = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
                if self.path == "/api/export":
                    res = svc.export_segments(body["path"], body["segments"], body.get("site", ""), body.get("people", ""), body.get("tags", ""), body.get("focal", ""), float(body.get("speed", 1.0)), body.get("grade", {}))
                elif self.path == "/api/grab_still":
                    res = svc.grab_video_frame(body["path"], float(body.get("ts", 0)), body.get("label", ""), body.get("site", ""), body.get("people", ""), body.get("tags", ""), body.get("focal", ""))
                elif self.path == "/api/keep_photo":
                    res = svc.keep_photo(body["path"], body.get("label", ""), body.get("site", ""), body.get("people", ""), body.get("tags", ""), body.get("focal", ""), int(body.get("rotate", 0)), body.get("aspect", "original"), body.get("grade", {}))
                elif self.path == "/api/sidecar_save":
                    res = {"ok": True, "sidecar": SidecarService.save(body["path"], body.get("data", {}))}
                elif self.path == "/api/sidecar_batch_grade":
                    cnt = SidecarService.batch_apply_grade(body.get("paths", []), body.get("grade", {}))
                    res = {"ok": True, "count": cnt}
                elif self.path == "/api/photocat_clean":
                    res = PhotoCatService(svc.dump_dir).clean_duplicates_and_junk(body.get("paths", []))
                elif self.path == "/api/bulk":
                    res = svc.bulk_action(body.get("action", ""), body.get("paths", []), body.get("label", ""), body.get("site", ""), body.get("people", ""), body.get("tags", ""))
                elif self.path == "/api/trash":
                    p = body.get("path", "")
                    if p and os.path.exists(p):
                        send2trash(os.path.abspath(p))
                    res = {"ok": True}
                elif self.path == "/api/preview_grade":
                    res = svc.render_exact_graded_preview(body["path"], body.get("type", "photo"), float(body.get("ts", 0)), body.get("grade", {}), body.get("focal", ""), float(body.get("horizon", 0)))
                elif self.path == "/api/auto_cuts":
                    res = {"cuts": svc.auto_find_video_cuts(body["path"])}
                elif self.path == "/api/presets":
                    res = {"presets": svc.manage_user_presets(body.get("action", "list"), body.get("name", ""), body.get("grade"))}
                else:
                    res = {"ok": False}
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps(res).encode("utf-8"))

        url = f"http://127.0.0.1:{self.port}"
        print(f"L3N5_z0s0 Pro Dump Studio running at {url} (Press Ctrl+C to stop)")
        webbrowser.open(url)
        ThreadingHTTPServer(("127.0.0.1", self.port), Handler).serve_forever()
