import base64
import os
from typing import List, Dict
import cv2
from services.catalog_service import CatalogService

class ExpeditionLogbookExporter:
    def __init__(self, db_path: str = "./z0s0_catalog.db", output_dir: str = "./processed"):
        self.db_path = db_path
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)

    @staticmethod
    def _img_to_b64(fp: str, max_w: int = 720) -> str:
        if not fp or not os.path.exists(fp):
            return ""
        bgr = cv2.imread(fp)
        if bgr is None:
            return ""
        h, w = bgr.shape[:2]
        if w > max_w:
            bgr = cv2.resize(bgr, (max_w, max(1, int(h * max_w / w))))
        ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 84])
        return base64.b64encode(buf.tobytes()).decode("ascii") if ok else ""

    def build_logbook(self, title: str = "L3N5_z0s0 Wildlife & Dive Expedition Logbook", out_name: str = "expedition_logbook.html") -> str:
        items = CatalogService(self.db_path).search()
        cards = []
        for idx, c in enumerate(items[:40]):
            thm = c.get("thumbnail_path") or c.get("file_path") or ""
            b64 = self._img_to_b64(thm)
            if not b64:
                continue
            sp = (c.get("detected_label") or "wildlife").replace("_", " ").title()
            site = c.get("dive_site") or "Unknown Site"
            cam = c.get("camera_model") or "Camera"
            dt = c.get("capture_date") or str(c.get("capture_year") or "")
            cards.append(
                f"<div class='card'><img src='data:image/jpeg;base64,{b64}' alt='{sp}'>"
                f"<div class='meta'><span class='pill'>{sp}</span><h3>{site}</h3>"
                f"<p>{cam} • {c.get('resolution', '')} • {dt}</p></div></div>"
            )

        html_doc = (
            "<!DOCTYPE html><html><head><meta charset='utf-8'><title>" + title + "</title>"
            "<style>body{margin:0;background:#050d12;color:#e2f1f8;font-family:system-ui,sans-serif;padding:28px}"
            "h1{color:#38bdf8;margin-bottom:4px}.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(320px,1fr));gap:18px;margin-top:20px}"
            ".card{background:#0a1c26;border:1px solid #1b4357;border-radius:12px;overflow:hidden}"
            ".card img{width:100%;height:220px;object-fit:cover;display:block}.meta{padding:14px}"
            ".pill{background:#065f46;color:#6ee7b7;padding:3px 9px;border-radius:12px;font-size:0.75rem;font-weight:700}"
            "h3{margin:8px 0 4px;font-size:1.05rem}p{margin:0;font-size:0.8rem;color:#94a3b8}</style></head><body>"
            f"<h1>{title}</h1><div>Offline Field Archive • {len(cards)} Cataloged Encounters</div>"
            f"<div class='grid'>{''.join(cards)}</div></body></html>"
        )
        out_path = os.path.join(self.output_dir, out_name)
        with open(out_path, "w", encoding="utf-8", newline="\n") as f:
            f.write(html_doc)
        return os.path.abspath(out_path)
