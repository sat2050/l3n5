import html
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional, Dict, Any
from models import CatalogRecord

class CatalogService:
    def __init__(self, db_path: str = "./z0s0_catalog.db"):
        self.db_path = db_path
        os.makedirs(os.path.dirname(os.path.abspath(self.db_path)), exist_ok=True)
        self._init_db()

    def _conn(self) -> sqlite3.Connection:
        c = sqlite3.connect(self.db_path)
        c.row_factory = sqlite3.Row
        return c

    def _init_db(self) -> None:
        schema = (
            "CREATE TABLE IF NOT EXISTS clips ("
            "id INTEGER PRIMARY KEY AUTOINCREMENT, "
            "clip_id TEXT UNIQUE NOT NULL, "
            "file_path TEXT NOT NULL, "
            "thumbnail_path TEXT DEFAULT '', "
            "source_file TEXT NOT NULL, "
            "dive_site TEXT DEFAULT '', "
            "detected_label TEXT DEFAULT 'marine_life', "
            "people TEXT DEFAULT '', "
            "capture_year INTEGER DEFAULT 2026, "
            "capture_date TEXT DEFAULT '', "
            "media_type TEXT DEFAULT 'video', "
            "camera_model TEXT DEFAULT '', "
            "lens_model TEXT DEFAULT '', "
            "focal_length TEXT DEFAULT '', "
            "aperture TEXT DEFAULT '', "
            "shutter_speed TEXT DEFAULT '', "
            "iso TEXT DEFAULT '', "
            "gps_coords TEXT DEFAULT '', "
            "duration_sec REAL DEFAULT 0.0, "
            "resolution TEXT DEFAULT '', "
            "fps REAL DEFAULT 0.0, "
            "is_vertical INTEGER DEFAULT 0, "
            "red_boost REAL DEFAULT 0.0, "
            "clahe_clip REAL DEFAULT 0.0, "
            "sharpness_score REAL DEFAULT 0.0, "
            "file_size_mb REAL DEFAULT 0.0, "
            "tags TEXT DEFAULT '', "
            "created_at TEXT NOT NULL);"
            "CREATE VIRTUAL TABLE IF NOT EXISTS clips_fts USING fts5("
            "clip_id, dive_site, detected_label, people, capture_year, media_type, camera_model, lens_model, tags, "
            "content='clips', content_rowid='id');"
            "CREATE TRIGGER IF NOT EXISTS clips_ai AFTER INSERT ON clips BEGIN "
            "INSERT INTO clips_fts(rowid, clip_id, dive_site, detected_label, people, capture_year, media_type, camera_model, lens_model, tags) "
            "VALUES (new.id, new.clip_id, new.dive_site, new.detected_label, new.people, CAST(new.capture_year AS TEXT), new.media_type, new.camera_model, new.lens_model, new.tags); "
            "END;"
        )
        with self._conn() as c:
            c.executescript(schema)

    def upsert_clip(self, r: CatalogRecord) -> None:
        ts = r.created_at or datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        sql = (
            "INSERT INTO clips ("
            "clip_id, file_path, thumbnail_path, source_file, dive_site, detected_label, "
            "people, capture_year, capture_date, media_type, camera_model, lens_model, "
            "focal_length, aperture, shutter_speed, iso, gps_coords, duration_sec, "
            "resolution, fps, is_vertical, red_boost, clahe_clip, sharpness_score, "
            "file_size_mb, tags, created_at"
            ") VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?) "
            "ON CONFLICT(clip_id) DO UPDATE SET "
            "file_path=excluded.file_path, tags=excluded.tags, people=excluded.people"
        )
        vals = (
            r.clip_id,
            os.path.abspath(r.file_path),
            os.path.abspath(r.thumbnail_path) if r.thumbnail_path else "",
            os.path.basename(r.source_file),
            r.dive_site,
            r.detected_label,
            r.people,
            r.capture_year,
            r.capture_date,
            r.media_type,
            r.camera_model,
            r.lens_model,
            r.focal_length,
            r.aperture,
            r.shutter_speed,
            r.iso,
            r.gps_coords,
            r.duration_sec,
            r.resolution,
            r.fps,
            1 if r.is_vertical else 0,
            r.red_boost,
            r.clahe_clip,
            r.sharpness_score,
            r.file_size_mb,
            r.tags,
            ts
        )
        with self._conn() as c:
            c.execute(sql, vals)

    def search(
        self,
        query: Optional[str] = None,
        species: Optional[str] = None,
        person: Optional[str] = None,
        year: Optional[int] = None,
        dive_site: Optional[str] = None,
        lens: Optional[str] = None,
        media_type: Optional[str] = None,
        vertical_only: bool = False
    ) -> List[Dict[str, Any]]:
        sql = "SELECT c.* FROM clips c"
        conds = []
        params = []
        if query and query.strip():
            sql += " JOIN clips_fts fts ON c.id = fts.rowid"
            conds.append("clips_fts MATCH ?")
            params.append(" ".join(f"{t.strip()}*" for t in query.split() if t.strip()))
        if species:
            conds.append("c.detected_label LIKE ?")
            params.append(f"%{species}%")
        if person:
            conds.append("c.people LIKE ?")
            params.append(f"%{person}%")
        if year:
            conds.append("c.capture_year = ?")
            params.append(int(year))
        if dive_site:
            conds.append("c.dive_site LIKE ?")
            params.append(f"%{dive_site}%")
        if lens:
            conds.append("c.lens_model LIKE ?")
            params.append(f"%{lens}%")
        if media_type:
            conds.append("c.media_type = ?")
            params.append(media_type.lower())
        if vertical_only:
            conds.append("c.is_vertical = 1")
        if conds:
            sql += " WHERE " + " AND ".join(conds)
        sql += " ORDER BY c.capture_date DESC, c.id DESC"
        with self._conn() as c:
            return [dict(row) for row in c.execute(sql, params).fetchall()]

    def export_html_gallery(
        self,
        output_html: str = "./processed/gallery.html",
        records: Optional[List[Dict[str, Any]]] = None
    ) -> str:
        items = records if records is not None else self.search()
        os.makedirs(os.path.dirname(os.path.abspath(output_html)), exist_ok=True)
        cards = []
        for c in items:
            t_uri = Path(c["thumbnail_path"]).as_uri() if c.get("thumbnail_path") and os.path.exists(c["thumbnail_path"]) else ""
            m_uri = Path(c["file_path"]).as_uri() if c.get("file_path") and os.path.exists(c["file_path"]) else ""
            p_badge = f"<div>Person: {html.escape(c['people'])}</div>" if c.get("people") else ""
            cards.append(
                f'<div style="background:#0d222c;padding:12px;border-radius:10px;">'
                f'<a href="{m_uri}" target="_blank"><img src="{t_uri}" style="width:100%;border-radius:6px;"></a>'
                f'<div style="margin-top:6px;"><b>{html.escape(c["clip_id"])}</b> — '
                f'{html.escape(c["detected_label"])} ({html.escape(c["dive_site"])}, {c["capture_year"]})</div>'
                f'{p_badge}</div>'
            )
        doc = (
            f'<!DOCTYPE html><html><body style="background:#071318;color:#e2f1f8;font-family:sans-serif;padding:24px;">'
            f'<h2>L3N5_z0s0 Visual Catalog ({len(items)} items)</h2>'
            f'<div style="display:grid;grid-template-columns:repeat(auto-fill,minmax(260px,1fr));gap:16px;">'
            f'{"".join(cards)}</div></body></html>'
        )
        with open(output_html, "w", encoding="utf-8") as f:
            f.write(doc)
        return os.path.abspath(output_html)
