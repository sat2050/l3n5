import json
import os
from typing import Dict, List

class SidecarService:
    @staticmethod
    def sidecar_path(media_path: str) -> str:
        return os.path.abspath(media_path) + ".z0s0.json"

    @classmethod
    def load(cls, media_path: str) -> dict:
        sp = cls.sidecar_path(media_path)
        if os.path.exists(sp):
            try:
                with open(sp, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                pass
        return {"rating": 0, "color_label": "", "focal": "", "aspect": "original", "rotate": 0, "grade": {}, "segments": []}

    @classmethod
    def save(cls, media_path: str, payload: dict) -> dict:
        sp = cls.sidecar_path(media_path)
        cur = cls.load(media_path)
        cur.update({k: v for k, v in payload.items() if v is not None})
        with open(sp, "w", encoding="utf-8", newline="\n") as f:
            json.dump(cur, f, indent=2)
        return cur

    @classmethod
    def batch_apply_grade(cls, media_paths: List[str], grade: dict) -> int:
        count = 0
        for p in media_paths:
            if p and os.path.exists(p):
                cls.save(p, {"grade": grade})
                count += 1
        return count
