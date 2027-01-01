from collections import Counter
from datetime import datetime
from typing import Dict, List
from services.catalog_service import CatalogService

class AnalyticsService:
    def __init__(self, db_path: str = "./z0s0_catalog.db"):
        self.db_path = db_path

    def generate_insights(self, today_mm_dd: str = "") -> dict:
        items = CatalogService(self.db_path).search()
        if not today_mm_dd:
            today_mm_dd = datetime.now().strftime("%m-%d")

        species_ctr = Counter()
        site_ctr = Counter()
        camera_ctr = Counter()
        on_this_day = []
        total_mb = 0.0

        for c in items:
            species_ctr[c.get("detected_label") or "unknown"] += 1
            site_ctr[c.get("dive_site") or "Unknown"] += 1
            camera_ctr[c.get("camera_model") or "Unknown"] += 1
            total_mb += float(c.get("file_size_mb") or 0.0)
            cdate = str(c.get("capture_date") or "")
            if today_mm_dd and today_mm_dd in cdate:
                on_this_day.append({"clip_id": c.get("clip_id"), "species": c.get("detected_label"), "site": c.get("dive_site"), "date": cdate})

        return {
            "total_assets": len(items),
            "total_catalog_mb": round(total_mb, 1),
            "top_species": species_ctr.most_common(10),
            "top_sites": site_ctr.most_common(10),
            "top_cameras": camera_ctr.most_common(5),
            "on_this_day": on_this_day
        }
