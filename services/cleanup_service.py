import html
import os
import subprocess
from pathlib import Path
from typing import List, Set
from models import ClipJob, CatalogRecord
from services.logging_service import LoggingService

try:
    from send2trash import send2trash
except ImportError:
    send2trash = None

class CleanupService:
    def __init__(self, output_dir: str, use_recycle_bin: bool = True):
        self.output_dir = output_dir
        self.use_recycle_bin = use_recycle_bin
        self.logger = LoggingService.get_logger("CleanupService")

    @staticmethod
    def _is_valid_video(fpath: str) -> bool:
        if not os.path.exists(fpath) or os.path.getsize(fpath) < 10240:
            return False
        res = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=nb_frames,duration",
             "-of", "default=noprint_wrappers=1", fpath],
            capture_output=True, text=True
        )
        return res.returncode == 0

    def _safe_delete(self, fpath: str) -> bool:
        np_path = os.path.normpath(fpath)
        try:
            if self.use_recycle_bin and send2trash is not None:
                try:
                    send2trash(np_path)
                    return True
                except Exception:
                    pass
            os.remove(np_path)
            return True
        except Exception as e:
            self.logger.error(f"Delete failed '{np_path}': {e}")
            return False

    def build_rejected_preview_html(
        self,
        rejected_paths: List[str],
        out_html: str = "./processed/rejected_preview.html"
    ) -> str:
        os.makedirs(os.path.dirname(os.path.abspath(out_html)), exist_ok=True)
        cards = []
        for p in rejected_paths:
            if not os.path.exists(p):
                continue
            uri = Path(p).as_uri()
            name = html.escape(os.path.basename(p))
            ext = os.path.splitext(p)[1].lower()
            if ext in (".jpg", ".jpeg", ".png"):
                preview = f'<img src="{uri}" style="width:100%;border-radius:6px;">'
            else:
                preview = f'<div style="padding:20px;background:#1e293b;border-radius:6px;">{ext.upper()} File</div>'
            cards.append(
                f'<div style="background:#1c1917;padding:12px;border-radius:10px;border:1px solid #7f1d1d;">'
                f'{preview}<div style="margin-top:8px;font-size:0.85rem;">{name}</div></div>'
            )
        doc = (
            f'<!DOCTYPE html><html><body style="background:#0c0a09;color:#fecaca;font-family:sans-serif;padding:24px;">'
            f'<h2>Rejected / Blurry / Duplicate Preview ({len(cards)} files)</h2>'
            f'<div style="display:grid;grid-template-columns:repeat(auto-fill,minmax(240px,1fr));gap:14px;">'
            f'{"".join(cards)}</div></body></html>'
        )
        with open(out_html, "w", encoding="utf-8") as f:
            f.write(doc)
        return os.path.abspath(out_html)

    def purge_unwanted_and_processed_raw(
        self,
        jobs: List[ClipJob],
        empty_files: List[str],
        dry_run: bool = False
    ) -> None:
        targets: Set[str] = {os.path.abspath(f) for f in empty_files if os.path.exists(f)}
        by_src = {}
        for j in jobs:
            by_src.setdefault(os.path.abspath(j.source_file), []).append(j)
        for src, sjobs in by_src.items():
            if os.path.exists(src) and all(
                self._is_valid_video(os.path.join(self.output_dir, f"{j.id}_final.mp4"))
                for j in sjobs
            ):
                targets.add(src)
        for fp in sorted(targets):
            if not dry_run:
                self._safe_delete(fp)

    def purge_raw_photos(
        self,
        records: List[CatalogRecord],
        rejected_files: List[str],
        dry_run: bool = False
    ) -> None:
        targets: Set[str] = {os.path.abspath(f) for f in rejected_files if os.path.exists(f)}
        for r in records:
            if os.path.exists(r.file_path) and os.path.getsize(r.file_path) > 10240 and os.path.exists(r.source_file):
                targets.add(os.path.abspath(r.source_file))
        for fp in sorted(targets):
            if not dry_run:
                self._safe_delete(fp)
