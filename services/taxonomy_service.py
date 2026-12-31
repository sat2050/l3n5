import csv
import json
import os
import urllib.request
from typing import Dict, List, Optional, Tuple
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

class TaxonomyService:
    _clip_model = None
    _clip_preprocess = None
    _clip_tokenizer = None
    _clip_device = "cpu"
    _init_done = False

    def __init__(self, taxonomy_path: str = "./data/organisms_taxonomy.json"):
        self.taxonomy_path = taxonomy_path
        self.logger = LoggingService.get_logger("TaxonomyService")
        self.taxonomy: Dict[str, List[str]] = self._load_taxonomy()
        self._text_cache: Dict[str, Tuple[List[str], "torch.Tensor"]] = {}
        if not TaxonomyService._init_done:
            self._init_bioclip()

    def _load_taxonomy(self) -> Dict[str, List[str]]:
        if not os.path.exists(self.taxonomy_path):
            return {}
        if self.taxonomy_path.lower().endswith(".csv"):
            grouped: Dict[str, List[str]] = {}
            with open(self.taxonomy_path, "r", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    grp = (row.get("group") or "wildlife").strip().lower()
                    sp = (row.get("species") or "").strip()
                    if sp:
                        grouped.setdefault(grp, []).append(sp)
            return grouped
        with open(self.taxonomy_path, "r", encoding="utf-8") as f:
            return json.load(f)

    @classmethod
    def _init_bioclip(cls) -> None:
        cls._init_done = True
        if torch is None or open_clip is None:
            return
        try:
            cls._clip_device = "cuda" if torch.cuda.is_available() else "cpu"
            model, _, preprocess = open_clip.create_model_and_transforms("hf-hub:imageomics/bioclip")
            cls._clip_model = model.to(cls._clip_device).eval()
            cls._clip_preprocess = preprocess
            cls._clip_tokenizer = open_clip.get_tokenizer("hf-hub:imageomics/bioclip")
            LoggingService.get_logger("TaxonomyService").info(
                f"Loaded BioCLIP (TreeOfLife-10M) on [{cls._clip_device.upper()}]."
            )
        except Exception as e:
            LoggingService.get_logger("TaxonomyService").warning(f"BioCLIP unavailable ({e}); using fallback.")
            cls._clip_model = None

    def sync_from_worms_api(self, taxa_groups: Optional[List[Tuple[str, str]]] = None) -> int:
        targets = taxa_groups or [
            ("jellyfish", "Scyphozoa"), ("jellyfish", "Cubozoa"),
            ("marine_invertebrate", "Cephalopoda"), ("marine_invertebrate", "Nudibranchia"),
            ("fish", "Scorpaenidae"), ("fish", "Antennariidae"),
            ("fish", "Syngnathidae"), ("fish", "Elasmobranchii"), ("reptile", "Cheloniidae")
        ]
        added = 0
        for bucket, sci_taxon in targets:
            url = f"https://marinespecies.org{sci_taxon}?like=true&marine_only=true"
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "L3N5_z0s0/1.0"})
                with urllib.request.urlopen(req, timeout=15) as resp:
                    records = json.loads(resp.read().decode("utf-8"))
                existing = set(self.taxonomy.setdefault(bucket, []))
                for rec in records[:60]:
                    sci = rec.get("scientificname", "").strip()
                    if sci and sci not in existing:
                        self.taxonomy[bucket].append(sci)
                        existing.add(sci)
                        added += 1
            except Exception as e:
                self.logger.warning(f"WoRMS sync skipped for {sci_taxon}: {e}")

        os.makedirs(os.path.dirname(os.path.abspath(self.taxonomy_path)), exist_ok=True)
        with open(self.taxonomy_path, "w", encoding="utf-8", newline="") as f:
            json.dump(self.taxonomy, f, indent=2)
        self._text_cache.clear()
        return added

    def classify_crop(self, bgr_crop: np.ndarray, super_group: str = "") -> Tuple[str, float]:
        grp_key = super_group.lower().replace(" ", "_")
        candidates = self.taxonomy.get(grp_key) or [sp for lst in self.taxonomy.values() for sp in lst]
        if not candidates:
            return super_group or "organism", 0.0
        if self._clip_model is None or self._clip_preprocess is None or torch is None:
            return candidates[0].split("(")[0].strip().replace(" ", "_").lower(), 0.5

        cache_key = grp_key or "__all__"
        if cache_key not in self._text_cache:
            tokens = self._clip_tokenizer([f"a photo of {sp}" for sp in candidates]).to(self._clip_device)
            with torch.no_grad():
                t_emb = self._clip_model.encode_text(tokens)
                t_emb = t_emb / t_emb.norm(dim=-1, keepdim=True)
            self._text_cache[cache_key] = (candidates, t_emb)

        labels, text_features = self._text_cache[cache_key]
        rgb = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2RGB)
        img_t = self._clip_preprocess(Image.fromarray(rgb)).unsqueeze(0).to(self._clip_device)
        with torch.no_grad():
            i_emb = self._clip_model.encode_image(img_t)
            i_emb = i_emb / i_emb.norm(dim=-1, keepdim=True)
            probs = (100.0 * i_emb @ text_features.T).softmax(dim=-1)[0]
        best_idx = int(probs.argmax().item())
        clean = labels[best_idx].split("(")[0].strip().replace(" ", "_").lower()
        return clean, round(float(probs[best_idx].item()), 3)
