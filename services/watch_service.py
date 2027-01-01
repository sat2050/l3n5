import json
import os
import shutil
import sqlite3
import subprocess
import time
import urllib.request
from typing import Dict, List, Optional, Tuple
import cv2
from send2trash import send2trash
from models import PipelineSettings, CatalogRecord
from services.media_scanner import MediaScanner
from services.dump_editor_service import DumpEditorService
from services.detection_service import DetectionService
from services.photo_service import PhotoService
from services.media_service import MediaService
from services.catalog_service import CatalogService
from services.metadata_service import MetadataService
from services.logging_service import LoggingService

class WatchService:
    TEMP_SUFFIXES = (".tmp", ".part", ".crdownload", ".partial", ".sync", ".rclone", ".!qb")

    def __init__(
        self,
        watch_dir: str,
        settings: PipelineSettings,
        ai_cfg: dict,
        settle_sec: int = 12,
        poll_interval_sec: int = 10,
        free_cloud_space: bool = False,
        cold_archive_dir: str = "",
        webhook_url: str = "",
        telegram_token: str = "",
        telegram_chat_id: str = "",
        build_daily_reel: bool = True
    ):
        self.watch_dir = os.path.abspath(watch_dir)
        self.settings = settings
        self.ai_cfg = ai_cfg
        self.settle_sec = settle_sec
        self.poll_interval_sec = poll_interval_sec
        self.free_cloud_space = free_cloud_space
        self.cold_archive_dir = os.path.abspath(cold_archive_dir) if cold_archive_dir else ""
        self.webhook_url = webhook_url.strip()
        self.telegram_token = telegram_token.strip()
        self.telegram_chat_id = telegram_chat_id.strip()
        self.build_daily_reel = build_daily_reel
        self.mobile_dir = os.path.join(self.settings.output_dir, "mobile_stories")
        os.makedirs(self.mobile_dir, exist_ok=True)
        self.logger = LoggingService.get_logger("WatchService")
        self._init_ledger()

    def _init_ledger(self) -> None:
        with sqlite3.connect(self.settings.db_path) as conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS sync_ledger ("
                "file_path TEXT PRIMARY KEY, file_size INTEGER, mtime REAL, status TEXT, processed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)"
            )

    def _is_already_processed(self, fp: str, size: int, mtime: float) -> bool:
        with sqlite3.connect(self.settings.db_path) as conn:
            row = conn.execute("SELECT file_size, mtime FROM sync_ledger WHERE file_path=?", (fp,)).fetchone()
        return bool(row and row[0] == size and abs(row[1] - mtime) < 1.0)

    def _mark_processed(self, fp: str, size: int, mtime: float, status: str) -> None:
        with sqlite3.connect(self.settings.db_path) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO sync_ledger (file_path, file_size, mtime, status) VALUES (?, ?, ?, ?)",
                (fp, size, mtime, status)
            )

    def _is_file_settled(self, fp: str) -> Optional[Tuple[int, float]]:
        name = os.path.basename(fp).lower()
        if name.startswith(".") or name.startswith("~") or name.endswith(self.TEMP_SUFFIXES):
            return None
        try:
            st1 = os.stat(fp)
            if st1.st_size <= 0 or (time.time() - st1.st_mtime) < self.settle_sec:
                return None
            time.sleep(1.0)
            st2 = os.stat(fp)
            return (st2.st_size, st2.st_mtime) if st1.st_size == st2.st_size else None
        except OSError:
            return None

    @staticmethod
    def _render_mobile_vertical_proxy(src_mp4: str, out_mobile_mp4: str, focal_xy: Optional[Tuple[float, float]] = None) -> bool:
        fx = focal_xy[0] if focal_xy else 0.5
        crop_expr = f"crop=ih*9/16:ih:max(0\\,min(iw-ih*9/16\\,iw*{fx:.2f}-ih*9/32)):0,scale=720:1280"
        cmd = [
            "ffmpeg", "-y", "-v", "error", "-i", src_mp4,
            "-vf", crop_expr, "-c:v", "hevc_nvenc", "-cq", "24", "-c:a", "aac", "-b:a", "128k",
            out_mobile_mp4
        ]
        res = subprocess.run(cmd, capture_output=True)
        if res.returncode != 0:
            cmd[cmd.index("hevc_nvenc")] = "libx264"
            res = subprocess.run(cmd, capture_output=True)
        return res.returncode == 0 and os.path.exists(out_mobile_mp4)

    def _send_to_phone(self, text_msg: str, media_path: str = "") -> None:
        self.logger.info(f"[Travel Memory Alert] {text_msg}")
        if self.webhook_url:
            try:
                req = urllib.request.Request(self.webhook_url, data=text_msg.encode("utf-8"), headers={"Title": "Trip Memory Ready!"})
                urllib.request.urlopen(req, timeout=10)
            except Exception:
                pass
        if self.telegram_token and self.telegram_chat_id:
            try:
                api_url = f"https://telegram.org{self.telegram_token}/sendMessage"
                payload = json.dumps({"chat_id": self.telegram_chat_id, "text": text_msg}).encode("utf-8")
                req = urllib.request.Request(api_url, data=payload, headers={"Content-Type": "application/json"})
                urllib.request.urlopen(req, timeout=10)
            except Exception:
                pass

    def _send_discord_update(self, title: str, description: str, video_path: str = "") -> None:
        if not self.webhook_url:
            return
        try:
            # Supports Discord Webhooks (JSON embed) as well as ntfy.sh plain text
            if "https://discord.com" in self.webhook_url or "https://discordapp.com" in self.webhook_url:
                payload = json.dumps({
                    "username": "L3N5_z0s0 Travel Studio",
                    "embeds": [{"title": title, "description": description, "color": 3718392}]
                }).encode("utf-8")
                req = urllib.request.Request(self.webhook_url, data=payload, headers={"Content-Type": "application/json", "User-Agent": "L3N5_z0s0/1.0"})
                urllib.request.urlopen(req, timeout=10)

                # Upload first 9:16 mobile proxy (< 24 MB) directly to Discord chat if available
                if video_path and os.path.exists(video_path) and os.path.getsize(video_path) < 24 * 1024 * 1024:
                    boundary = "----L3N5Boundary7MA4YWxkTrZu0gW"
                    with open(video_path, "rb") as vf:
                        vbytes = vf.read()
                    body = (
                        f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{os.path.basename(video_path)}\"\r\n"
                        f"Content-Type: video/mp4\r\n\r\n"
                    ).encode("utf-8") + vbytes + f"\r\n--{boundary}--\r\n".encode("utf-8")
                    ureq = urllib.request.Request(
                        self.webhook_url, data=body,
                        headers={"Content-Type": f"multipart/form-data; boundary={boundary}", "User-Agent": "L3N5_z0s0/1.0"}
                    )
                    urllib.request.urlopen(ureq, timeout=25)
            else:
                req = urllib.request.Request(self.webhook_url, data=f"{title}: {description}".encode("utf-8"), headers={"Title": title})
                urllib.request.urlopen(req, timeout=10)
        except Exception as e:
            self.logger.warning(f"Discord/Webhook alert failed: {e}")

    def export_trip_map_and_checklist(self, output_html: str = "") -> str:
        out_path = output_html or os.path.join(self.settings.output_dir, "trip_map.html")
        items = CatalogService(self.settings.db_path).search()
        species_counts: Dict[str, int] = {}
        pins = []

        for c in items:
            lbl = c.get("detected_label", "wildlife")
            species_counts[lbl] = species_counts.get(lbl, 0) + 1
            gps = (c.get("gps_coords") or "").strip()
            if "," in gps:
                try:
                    lat, lon = map(float, gps.split(",")[:2])
                    pins.append({"lat": lat, "lon": lon, "title": f"{lbl} - {c.get('dive_site', '')}", "date": c.get("capture_date", "")})
                except ValueError:
                    pass

        checklist_html = "".join(
            f"<div style='background:#0f2936;border:1px solid #1e495e;padding:8px 12px;border-radius:10px;display:flex;justify-content:space-between'>"
            f"<span><b>{sp.replace('_', ' ').title()}</b></span><span style='color:#38bdf8;font-weight:700'>x{cnt}</span></div>"
            for sp, cnt in sorted(species_counts.items(), key=lambda x: -x[1])
        )
        pins_json = json.dumps(pins)
        center = f"[{pins[0]['lat']}, {pins[0]['lon']}]" if pins else "[12.0, 92.9]"

        doc = (
            "<!DOCTYPE html><html><head><meta charset='utf-8'><title>L3N5_z0s0 Trip Map</title>"
            "<link rel='stylesheet' href='https://unpkg.com>"
            "<script src='https://unpkg.com'></script>"
            "<style>body{margin:0;background:#061117;color:#e2f1f8;font-family:system-ui,sans-serif;display:flex;height:100vh}"
            "#side{width:340px;padding:18px;overflow-y:auto;background:#0a1c26;border-right:1px solid #1e495e;display:flex;flex-direction:column;gap:10px}"
            "#map{flex:1;height:100vh}</style></head><body>"
            f"<div id='side'><h2 style='margin:0;color:#38bdf8'>Trip Wildlife Checklist</h2>"
            f"<div style='font-size:0.85rem;color:#94a3b8'>{len(items)} Memories | {len(species_counts)} Species | {len(pins)} GPS Pins</div>"
            f"{checklist_html}</div><div id='map'></div><script>"
            f"const map=L.map('map').setView({center}, 6);"
            "L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png',{attribution:'OSM'}).addTo(map);"
            f"const pins={pins_json}; pins.forEach(p=>L.marker([p.lat,p.lon]).addTo(map).bindPopup('<b>'+p.title+'</b><br>'+p.date));"
            "</script></body></html>"
        )
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        with open(out_path, "w", encoding="utf-8", newline="\n") as f:
            f.write(doc)
        return os.path.abspath(out_path)

    def _reclaim_synced_file(self, fp: str) -> float:
        if not self.free_cloud_space or not os.path.exists(fp):
            return 0.0
        freed_mb = os.path.getsize(fp) / (1024 * 1024)
        if self.cold_archive_dir:
            rel = os.path.relpath(fp, self.watch_dir)
            dest = os.path.join(self.cold_archive_dir, rel)
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            shutil.move(fp, dest)
        else:
            send2trash(os.path.abspath(fp))
        return freed_mb

    def scan_once(self) -> dict:
        os.makedirs(self.watch_dir, exist_ok=True)
        vids, pics = MediaScanner.find_media_recursive(self.watch_dir)
        ready_vids, ready_pics = [], []

        for vp in vids:
            ap = os.path.abspath(vp)
            st = self._is_file_settled(ap)
            if st and not self._is_already_processed(ap, st[0], st[1]):
                ready_vids.append((ap, st[0], st[1]))

        for pp in pics:
            ap = os.path.abspath(pp)
            st = self._is_file_settled(ap)
            if st and not self._is_already_processed(ap, st[0], st[1]):
                ready_pics.append((ap, st[0], st[1]))

        if not ready_vids and not ready_pics:
            return {"videos": 0, "photos": 0, "heroes": 0, "mobile_stories": 0, "freed_mb": 0.0}

        editor = DumpEditorService(self.watch_dir, self.settings.output_dir, self.settings.db_path, self.settings.dive_site)
        cat = CatalogService(self.settings.db_path)
        det_cfg = self.ai_cfg.get("detection", {})
        det = DetectionService(
            model_path=det_cfg.get("yolo_world_model", "yolov8s-worldv2.pt"),
            conf_threshold=det_cfg.get("confidence_threshold", 0.32),
            sample_fps=det_cfg.get("video_sample_fps", 3.0),
            custom_prompts=det_cfg.get("marine_prompts"),
            harvest_samples=False
        )
        media = MediaService(self.settings.output_dir, self.settings.target_resolution, self.settings.fps, self.settings.ffmpeg_encoder)

        heroes_kept, mobile_stories, freed_mb = 0, 0, 0.0
        new_clip_paths, mobile_paths, spotted_species = [], [], set()
        seen_hashes = set()

        for pp, sz, mt in ready_pics:
            sub_site = os.path.basename(os.path.dirname(pp))
            site = sub_site.replace("_", " ") if os.path.dirname(pp) != self.watch_dir else self.settings.dive_site
            img = cv2.imread(pp)
            is_dup = False
            if img is not None:
                sg = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (9, 8))
                dh = "".join("1" if sg[r, c] > sg[r, c + 1] else "0" for r in range(8) for c in range(8))
                if any(sum(a != b for a, b in zip(dh, h)) <= 6 for h in seen_hashes):
                    is_dup = True
                else:
                    seen_hashes.add(dh)

            if not is_dup:
                metrics = editor.analyze_file_quality(pp, "photo")
                if metrics["quality"] in ("hero", "good"):
                    sp = metrics.get("species") or "wildlife"
                    res = editor.keep_photo(pp, sp, site, "", f"travel_sync,{metrics['quality']}", metrics.get("auto_focal", ""), 0, "original", {"tint": round(self.settings.magenta_tint / 25.0, 2)})
                    if res.get("ok"):
                        heroes_kept += 1
                        spotted_species.add(sp)
                self._mark_processed(pp, sz, mt, metrics["quality"])
            else:
                self._mark_processed(pp, sz, mt, "burst_duplicate")
            freed_mb += self._reclaim_synced_file(pp)

        for vp, sz, mt in ready_vids:
            sub_site = os.path.basename(os.path.dirname(vp))
            site = sub_site.replace("_", " ") if os.path.dirname(vp) != self.watch_dir else self.settings.dive_site
            jobs, _ = det.scan_directory(os.path.dirname(vp), det_cfg.get("min_clip_sec", 2.5), det_cfg.get("merge_gap_sec", 2.5), det_cfg.get("pad_sec", 1.5))
            vid_jobs = [j for j in jobs if os.path.abspath(j.source_file) == vp]
            for j in vid_jobs:
                raw_cut = media.trim_lossless(j.source_file, j.start_time, j.end_time, j.id)
                final_out = os.path.join(self.settings.output_dir, f"{j.id}_final.mp4")
                if os.path.exists(raw_cut):
                    shutil.move(raw_cut, final_out)
                    new_clip_paths.append(final_out)
                    spotted_species.add(j.detected_label)
                    mob_out = os.path.join(self.mobile_dir, f"{j.id}_story_9x16.mp4")
                    if self._render_mobile_vertical_proxy(final_out, mob_out):
                        mobile_stories += 1
                        mobile_paths.append(mob_out)
                    thm_out = os.path.join(self.settings.output_dir, f"{j.id}_thumb.jpg")
                    cap = cv2.VideoCapture(final_out)
                    fps = cap.get(cv2.CAP_PROP_FPS) or 60.0
                    tf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, tf // 2))
                    ret, frm = cap.read()
                    if ret:
                        cv2.imwrite(thm_out, frm, [cv2.IMWRITE_JPEG_QUALITY, 92])
                    cap.release()
                    meta = MetadataService.extract_video_metadata(vp)
                    cat.upsert_clip(CatalogRecord(
                        clip_id=j.id, file_path=final_out, thumbnail_path=thm_out, source_file=vp,
                        dive_site=site, detected_label=j.detected_label, duration_sec=round(tf / max(fps, 1.0), 2),
                        resolution=f"{w}x{h}", is_vertical=False, red_boost=0.0, clahe_clip=0.0,
                        file_size_mb=os.path.getsize(final_out) / (1024 * 1024), media_type="video",
                        camera_model=meta.camera_model, gps_coords=meta.gps_coords,
                        capture_year=meta.capture_year, capture_date=meta.capture_date, fps=fps,
                        tags=f"{j.detected_label}, travel_sync, mobile_story"
                    ))
                    heroes_kept += 1
            self._mark_processed(vp, sz, mt, f"clips:{len(vid_jobs)}")
            freed_mb += self._reclaim_synced_file(vp)

        if self.build_daily_reel and len(new_clip_paths) >= 2:
            media.build_smart_highlight_reel(new_clip_paths, f"day_recap_{int(time.time())}.mp4", 3.0, "fade", 0.5, self.settings.music_track, self.settings.music_volume)

        self.export_trip_map_and_checklist()
        sp_summary = ", ".join(sorted(spotted_species)) or "scenic"
        desc = f"**{heroes_kept}** Hero memories (`{sp_summary}`) | **{mobile_stories}** 9:16 phone stories | Cloud freed: **{freed_mb / 1024.0:.2f} GB**"
        first_story = mobile_paths[0] if mobile_paths else ""
        self._send_discord_update("Travel Sync Complete!", desc, first_story)
        self._send_to_phone(desc.replace("**", "").replace("`", ""))
        return {"videos": len(ready_vids), "photos": len(ready_pics), "heroes": heroes_kept, "mobile_stories": mobile_stories, "freed_mb": round(freed_mb, 1)}

    def run_forever(self) -> None:
        print(f"L3N5_z0s0 Travel Memory Watcher active on '{self.watch_dir}' (Discord + Mobile Stories enabled). Press Ctrl+C to stop.")
        while True:
            try:
                self.scan_once()
            except Exception as e:
                self.logger.error(f"Watch cycle error: {e}")
            time.sleep(self.poll_interval_sec)
