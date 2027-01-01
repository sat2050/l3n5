import json, os
from typing import Callable, Dict, List, Optional, Tuple
import numpy as np
from services.transform_service import TransformService
from transforms.hsl_curves import HSLCurvesEngine
from transforms.auto_reframe import AutoReframeAndMaskEngine
from transforms.lens_optics import LensOpticsEngine

class TransformPipeline:
    DEFAULT_ORDER = ["horizon", "denoise", "dehaze", "white_balance", "tone_exposure", "clarity", "bokeh", "vibrance", "lut", "vignette"]

    def __init__(self, enabled_modules: Optional[List[str]] = None, config_path: str = "./config/pipeline_modules.json"):
        if enabled_modules is not None:
            self.enabled = list(enabled_modules)
        elif os.path.exists(config_path):
            with open(config_path, "r", encoding="utf-8") as f:
                self.enabled = json.load(f).get("enabled_modules", list(self.DEFAULT_ORDER))
        else:
            self.enabled = list(self.DEFAULT_ORDER)
        self._registry: Dict[str, Callable] = {
            "horizon": lambda img, g, fx: TransformService.level_horizon_crop(img, float(g.get("horizon", 0.0))),
            "denoise": lambda img, g, fx: TransformService.full_color_grade(img, denoise=float(g.get("denoise", 0.0))),
            "dehaze": lambda img, g, fx: TransformService.full_color_grade(img, dehaze=float(g.get("dehaze", 0.0))),
            "white_balance": lambda img, g, fx: TransformService.bradford_white_balance(img, float(g.get("temp", 0.0)), float(g.get("tint", 0.0))),
            "tone_exposure": lambda img, g, fx: TransformService.full_color_grade(img, exposure=float(g.get("exposure", 0.0)), contrast=float(g.get("contrast", 0.0)), highlights=float(g.get("highlights", 0.0)), shadows=float(g.get("shadows", 0.0))),
            "clarity": lambda img, g, fx: TransformService.adobe_clarity_midtone_contrast(img, float(g.get("clarity", 0.0))),
            "bokeh": lambda img, g, fx: TransformService.simulated_subject_bokeh(img, float(g.get("bokeh", 0.0)), fx),
            "vibrance": lambda img, g, fx: TransformService.full_color_grade(img, vibrance=float(g.get("vibrance", 0.0)), saturation=float(g.get("saturation", 0.0))),
            "lut": lambda img, g, fx: TransformService.full_color_grade(img, lut_preset=str(g.get("lut", "none"))),
            "vignette": lambda img, g, fx: TransformService.full_color_grade(img, vignette=float(g.get("vignette", 0.0))),
        }

    def register(self, name: str, fn: Callable) -> None:
        self._registry[name] = fn
        if name not in self.enabled:
            self.enabled.append(name)

    def run(self, bgr: np.ndarray, grade: dict, focal_xy: Optional[Tuple[float, float]] = None) -> np.ndarray:
        out = bgr
        for mod in self.enabled:
            fn = self._registry.get(mod)
            if fn is not None:
                out = fn(out, grade, focal_xy)
        return out
