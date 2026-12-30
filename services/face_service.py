import os
import sqlite3
import cv2
import numpy as np
from typing import List, Tuple, Dict, Any
from services.logging_service import LoggingService

try:
    from insightface.app import FaceAnalysis
except ImportError:
    FaceAnalysis = None

class FaceService:
    def __init__(
        self,
        db_path: str = "./z0s0_catalog.db",
        model_dir: str = "./models_cache",
        cosine_threshold: float = 0.36,
        auto_enroll: bool = True
    ):
        self.db_path = db_path
        self.model_dir = model_dir
        self.cosine_threshold = cosine_threshold
        self.auto_enroll = auto_enroll
        self.logger = LoggingService.get_logger("FaceService")
        self.app = None
        self.haar = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )

        os.makedirs(self.model_dir, exist_ok=True)
        os.makedirs(os.path.dirname(os.path.abspath(self.db_path)), exist_ok=True)
        self._init_db()

        if FaceAnalysis is not None:
            try:
                self.app = FaceAnalysis(
                    name="buffalo_l",
                    root=self.model_dir,
                    providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
                )
                self.app.prepare(ctx_id=0, det_size=(640, 640))
                self.logger.info("Initialized InsightFace (ArcFace buffalo_l) for cross-decade recognition.")
            except Exception as e:
                self.logger.warning(f"InsightFace init failed ({e}); using Haar fallback.")
                self.app = None

    def _init_db(self) -> None:
        sql = (
            "CREATE TABLE IF NOT EXISTS known_faces ("
            "id INTEGER PRIMARY KEY AUTOINCREMENT, "
            "person_name TEXT NOT NULL, "
            "angle_tag TEXT DEFAULT 'front', "
            "is_auto INTEGER DEFAULT 0, "
            "embedding BLOB NOT NULL, "
            "source_image TEXT DEFAULT '', "
            "created_at TEXT DEFAULT CURRENT_TIMESTAMP)"
        )
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(sql)

    def _next_person_id(self, conn: sqlite3.Connection) -> str:
        rows = conn.execute(
            "SELECT DISTINCT person_name FROM known_faces WHERE person_name LIKE 'Person_%'"
        ).fetchall()
        nums = [int(r[0].replace("Person_", "")) for r in rows if r[0].replace("Person_", "").isdigit()]
        m = max(nums) if nums else 0
        return f"Person_{m + 1:02d}"

    @staticmethod
    def _fallback_embedding(face_crop: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(cv2.resize(face_crop, (64, 64)), cv2.COLOR_BGR2GRAY)
        eq = cv2.equalizeHist(gray).flatten().astype(np.float32)
        norm = np.linalg.norm(eq)
        return (eq / norm if norm > 0 else eq).reshape(1, -1)

    @staticmethod
    def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
        va, vb = a.flatten(), b.flatten()
        if va.shape != vb.shape:
            return -1.0
        denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
        return float(np.dot(va, vb) / denom) if denom > 0 else -1.0

    def extract_face_embeddings(
        self,
        bgr: np.ndarray,
        min_face_px: int = 36
    ) -> List[Tuple[Tuple[int, int, int, int], np.ndarray]]:
        out = []
        if self.app is not None:
            faces = self.app.get(bgr)
            for f in faces:
                x1, y1, x2, y2 = map(int, f.bbox)
                bw, bh = x2 - x1, y2 - y1
                if bw < min_face_px or bh < min_face_px or f.normed_embedding is None:
                    continue
                emb = f.normed_embedding.astype(np.float32).reshape(1, -1)
                out.append(((x1, y1, bw, bh), emb))
            return out

        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        rects = self.haar.detectMultiScale(gray, scaleFactor=1.12, minNeighbors=5, minSize=(min_face_px, min_face_px))
        for bx, by, bw, bh in rects:
            crop = bgr[by:by + bh, bx:bx + bw]
            if crop.size > 0:
                out.append(((int(bx), int(by), int(bw), int(bh)), self._fallback_embedding(crop)))
        return out

    def enroll_person(self, person_name: str, image_path: str, era_or_angle_tag: str = "front") -> int:
        bgr = cv2.imread(image_path)
        if bgr is None:
            return 0
        ext = self.extract_face_embeddings(bgr, min_face_px=28)
        if not ext:
            return 0
        _, best_emb = max(ext, key=lambda x: x[0][2] * x[0][3])
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "INSERT INTO known_faces (person_name, angle_tag, is_auto, embedding, source_image) VALUES (?, ?, 0, ?, ?)",
                (person_name.strip(), era_or_angle_tag, best_emb.astype(np.float32).tobytes(), os.path.basename(image_path))
            )
        self.logger.info(f"Enrolled '{person_name}' [era/angle={era_or_angle_tag}] from {os.path.basename(image_path)}")
        return 1

    def rename_person(self, old_name: str, new_name: str) -> int:
        oc, nc = old_name.strip(), new_name.strip()
        with sqlite3.connect(self.db_path) as conn:
            cur = conn.execute(
                "UPDATE known_faces SET person_name = ?, is_auto = 0 WHERE person_name = ?",
                (nc, oc)
            )
            return cur.rowcount

    def list_enrolled_people(self) -> List[Dict[str, Any]]:
        with sqlite3.connect(self.db_path) as conn:
            rows = conn.execute(
                "SELECT person_name, COUNT(*), GROUP_CONCAT(DISTINCT angle_tag), MAX(is_auto) "
                "FROM known_faces GROUP BY person_name ORDER BY person_name"
            ).fetchall()
        return [
            {"person_name": r[0], "angle_count": r[1], "angles": r[2], "is_auto": bool(r[3])}
            for r in rows
        ]

    def identify_or_auto_enroll(self, bgr: np.ndarray, source_label: str = "") -> List[str]:
        ext = self.extract_face_embeddings(bgr)
        if not ext:
            return []
        matched = set()
        thresh = self.cosine_threshold if self.app is not None else 0.72
        with sqlite3.connect(self.db_path) as conn:
            known = [
                (n, np.frombuffer(b, dtype=np.float32).reshape(1, -1))
                for n, b in conn.execute("SELECT person_name, embedding FROM known_faces").fetchall()
            ]
            for _, q_emb in ext:
                best_s, best_n = -1.0, None
                for n, r_emb in known:
                    s = self._cosine_sim(q_emb, r_emb)
                    if s >= thresh and s > best_s:
                        best_s, best_n = s, n
                if best_n:
                    matched.add(best_n)
                elif self.auto_enroll:
                    nid = self._next_person_id(conn)
                    conn.execute(
                        "INSERT INTO known_faces (person_name, angle_tag, is_auto, embedding, source_image) VALUES (?, 'auto', 1, ?, ?)",
                        (nid, q_emb.astype(np.float32).tobytes(), os.path.basename(source_label))
                    )
                    known.append((nid, q_emb))
                    matched.add(nid)
        return sorted(matched)
