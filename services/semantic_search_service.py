import os
import sqlite3
from typing import List, Dict
import cv2
import numpy as np
from PIL import Image
from services.logging_service import LoggingService

try:
    import torch
    import open_clip
except ImportError:
    torch = None
    open_clip = None

class SemanticSearchService:
    _model = None
    _preprocess = None
    _tokenizer = None
    _device = "cpu"
    _loaded = False

    def __init__(self, db_path: str = "./z0s0_catalog.db"):
        self.db_path = db_path
        self.logger = LoggingService.get_logger("SemanticSearchService")
        self._init_table()
        if not SemanticSearchService._loaded:
            self._load_clip()

    def _init_table(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS clip_embeddings ("
                "clip_id TEXT PRIMARY KEY, dim INTEGER, vec BLOB)"
            )

    @classmethod
    def _load_clip(cls) -> None:
        cls._loaded = True
        if torch is None or open_clip is None:
            return
        try:
            cls._device = "cuda" if torch.cuda.is_available() else "cpu"
            m, _, pre = open_clip.create_model_and_transforms("hf-hub:imageomics/bioclip")
            cls._model = m.to(cls._device).eval()
            cls._preprocess = pre
            cls._tokenizer = open_clip.get_tokenizer("hf-hub:imageomics/bioclip")
        except Exception:
            cls._model = None

    def _embed_image(self, img_path: str) -> np.ndarray:
        bgr = cv2.imread(img_path)
        if bgr is None:
            return np.zeros(64, dtype=np.float32)
        if self._model is not None and self._preprocess is not None and torch is not None:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            t = self._preprocess(Image.fromarray(rgb)).unsqueeze(0).to(self._device)
            with torch.no_grad():
                v = self._model.encode_image(t)
                v = (v / v.norm(dim=-1, keepdim=True))[0].cpu().numpy().astype(np.float32)
            return v
        hist = cv2.calcHist([bgr], [0, 1, 2], None, [4, 4, 4], [0, 256, 0, 256, 0, 256]).flatten().astype(np.float32)
        norm = np.linalg.norm(hist)
        return hist / norm if norm > 0 else hist

    def index_catalog(self) -> int:
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute("SELECT clip_id, thumbnail_path, file_path FROM clips").fetchall()
            existing = {r[0] for r in conn.execute("SELECT clip_id FROM clip_embeddings").fetchall()}
            added = 0
            for r in rows:
                cid = r["clip_id"]
                if cid in existing:
                    continue
                target = r["thumbnail_path"] if (r["thumbnail_path"] and os.path.exists(r["thumbnail_path"])) else r["file_path"]
                if not target or not os.path.exists(target):
                    continue
                vec = self._embed_image(target)
                conn.execute("INSERT OR REPLACE INTO clip_embeddings VALUES (?, ?, ?)", (cid, len(vec), vec.tobytes()))
                added += 1
        return added

    def search_by_text(self, query: str, top_k: int = 20) -> List[Dict]:
        self.index_catalog()
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            clips = {r["clip_id"]: dict(r) for r in conn.execute("SELECT * FROM clips").fetchall()}
            embs = conn.execute("SELECT clip_id, dim, vec FROM clip_embeddings").fetchall()

        if not embs:
            return []

        q_vec = None
        if self._model is not None and self._tokenizer is not None and torch is not None:
            tok = self._tokenizer([query]).to(self._device)
            with torch.no_grad():
                tv = self._model.encode_text(tok)
                q_vec = (tv / tv.norm(dim=-1, keepdim=True))[0].cpu().numpy().astype(np.float32)

        scored = []
        q_low = query.lower()
        for cid, dim, blob in embs:
            if cid not in clips:
                continue
            c_vec = np.frombuffer(blob, dtype=np.float32)
            if q_vec is not None and len(c_vec) == len(q_vec):
                sim = float(np.dot(q_vec, c_vec))
            else:
                sim = 0.5 if q_low in str(clips[cid]).lower() else 0.05
            item = {**clips[cid], "semantic_score": round(sim, 3)}
            scored.append(item)

        scored.sort(key=lambda x: x["semantic_score"], reverse=True)
        return scored[:top_k]
