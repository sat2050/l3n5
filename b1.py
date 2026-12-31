import os
import textwrap

TARGET = os.path.join("services", "studio_ui_service.py")

PART1 = textwrap.dedent("""\
    import json
    import mimetypes
    import os
    import re
    import shutil
    import sqlite3
    import webbrowser
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from urllib.parse import urlparse, parse_qs
    import cv2
    from send2trash import send2trash
    from models import CatalogRecord
    from services.catalog_service import CatalogService
    from services.media_service import MediaService
    from services.logging_service import LoggingService

    class StudioUIService:
        def __init__(self, db_path: str = "./z0s0_catalog.db", output_dir: str = "./processed", port: int = 8765):
            self.db_path = db_path
            self.output_dir = output_dir
            self.port = port
            self.catalog = CatalogService(db_path)
            self.logger = LoggingService.get_logger("StudioUIService")

        @staticmethod
        def _fmt_ts(sec: float) -> str:
            hrs, rem = divmod(max(0.0, float(sec)), 3600)
            mins, secs = divmod(rem, 60)
            return f"{int(hrs):02d}:{int(mins):02d}:{secs:06.3f}"

        def update_metadata(self, clip_id: str, label: str, site: str, people: str, tags: str) -> bool:
            with sqlite3.connect(self.db_path) as conn:
                cur = conn.execute(
                    "UPDATE clips SET detected_label=?, dive_site=?, people=?, tags=? WHERE clip_id=?",
                    (label.strip(), site.strip(), people.strip(), tags.strip(), clip_id)
                )
                row = conn.execute(
                    "SELECT clip_id, dive_site, detected_label, people, capture_year, camera_model, lens_model, tags FROM clips WHERE clip_id=?",
                    (clip_id,)
                ).fetchone()
                if row:
                    conn.execute("DELETE FROM clips_fts WHERE clip_id=?", (clip_id,))
                    conn.execute("INSERT INTO clips_fts VALUES (?, ?, ?, ?, ?, ?, ?, ?)", row)
                return cur.rowcount > 0

        def trim_existing_clip(self, clip_id: str, start_sec: float, end_sec: float) -> dict:
            if end_sec - start_sec < 0.5:
                return {"ok": False, "error": "Selection must be at least 0.5 seconds."}
            with sqlite3.connect(self.db_path) as conn:
                conn.row_factory = sqlite3.Row
                row = conn.execute("SELECT * FROM clips WHERE clip_id=?", (clip_id,)).fetchone()
            if not row:
                return {"ok": False, "error": "Clip not found."}

            src = row["file_path"]
            if not os.path.exists(src):
                return {"ok": False, "error": "Source file missing on disk."}

            new_id = f"{clip_id}_t{int(start_sec)}_{int(end_sec)}"
            out_mp4 = os.path.join(self.output_dir, f"{new_id}_final.mp4")
            out_thm = os.path.join(self.output_dir, f"{new_id}_thumb.jpg")

            media = MediaService(self.output_dir)
            tmp = media.trim_lossless(src, self._fmt_ts(start_sec), self._fmt_ts(end_sec), new_id)
            if not os.path.exists(tmp):
                return {"ok": False, "error": "FFmpeg trim failed."}
            shutil.move(tmp, out_mp4)

            cap = cv2.VideoCapture(out_mp4)
            fps = cap.get(cv2.CAP_PROP_FPS) or 60.0
            total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, total_f // 2))
            ret, frm = cap.read()
            if ret:
                cv2.imwrite(out_thm, frm, [cv2.IMWRITE_JPEG_QUALITY, 90])
            cap.release()

            rec = CatalogRecord(
                clip_id=new_id, file_path=out_mp4, thumbnail_path=out_thm,
                source_file=row["source_file"], dive_site=row["dive_site"],
                detected_label=row["detected_label"], duration_sec=round(end_sec - start_sec, 2),
                resolution=row["resolution"], is_vertical=bool(row["is_vertical"]),
                red_boost=row["red_boost"], clahe_clip=row["clahe_clip"],
                file_size_mb=os.path.getsize(out_mp4) / (1024 * 1024),
                media_type="video", camera_model=row["camera_model"] or "",
                people=row["people"] or "", capture_year=row["capture_year"] or 2026,
                fps=fps, tags=row["tags"] or ""
            )
            self.catalog.upsert_clip(rec)
            return {"ok": True, "new_id": new_id}

        def delete_clip(self, clip_id: str) -> bool:
            with sqlite3.connect(self.db_path) as conn:
                conn.row_factory = sqlite3.Row
                row = conn.execute("SELECT file_path, thumbnail_path FROM clips WHERE clip_id=?", (clip_id,)).fetchone()
                if not row:
                    return False
                for fp in (row["file_path"], row["thumbnail_path"]):
                    if fp and os.path.exists(fp):
                        send2trash(os.path.abspath(fp))
                conn.execute("DELETE FROM clips WHERE clip_id=?", (clip_id,))
                conn.execute("DELETE FROM clips_fts WHERE clip_id=?", (clip_id,))
            return True
""")

os.makedirs(os.path.dirname(TARGET), exist_ok=True)
with open(TARGET, "w", encoding="utf-8", newline="\n") as f:
    f.write(PART1)
print("[1/4] Wrote backend methods to services/studio_ui_service.py.")
