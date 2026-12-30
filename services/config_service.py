import json
import os
from typing import Dict, Any, Tuple
from models import PipelineSettings

class ConfigService:
    def __init__(self, config_dir: str = "./config"):
        self.config_dir = config_dir

    @staticmethod
    def _read(path: str) -> Dict[str, Any]:
        if not os.path.exists(path):
            return {}
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    def load_all(self) -> Tuple[PipelineSettings, Dict[str, Any], Dict[str, Any]]:
        s = self._read(os.path.join(self.config_dir, "settings.json"))
        ai = self._read(os.path.join(self.config_dir, "ai_models.json"))
        lens = self._read(os.path.join(self.config_dir, "lens_profiles.json"))

        paths = s.get("paths", {})
        hw = s.get("hardware", {})
        vid = s.get("video", {})
        reel = s.get("highlight_reel", {})
        safety = s.get("safety", {})
        eye_cfg = ai.get("eye_enhancement", {})

        is_vert = vid.get("vertical_reel", True)
        res = (
            vid.get("vertical_resolution", [1080, 1920])
            if is_vert
            else vid.get("widescreen_resolution", [3840, 2160])
        )

        settings = PipelineSettings(
            output_dir=paths.get("output_dir", "./processed"),
            log_dir=paths.get("log_dir", "./logs"),
            db_path=paths.get("db_path", "./z0s0_catalog.db"),
            vertical_reel=is_vert,
            output_resolution=tuple(res),
            fps=vid.get("fps", 60),
            gpu_type=hw.get("gpu_type", "nvidia"),
            gpu_model=hw.get("gpu_model", "GeForce RTX 5070"),
            ram_gb=hw.get("ram_gb", 16),
            max_workers=hw.get("max_workers", 2),
            use_cuda_decode=hw.get("use_cuda_decode", True),
            denoise_audio=vid.get("denoise_audio", True),
            lens_correction=lens.get("active_profile", "none"),
            lens_k1=lens.get("custom_k1"),
            enhance_eyes=eye_cfg.get("enabled", True),
            eye_sharpen_strength=eye_cfg.get("sharpen_strength", 0.65),
            resume=safety.get("resume_checkpoints", True),
            use_recycle_bin=safety.get("use_recycle_bin", True),
            merge_highlight_reel=reel.get("enabled", True),
            highlight_filename=reel.get("filename", "z0s0_highlight_reel.mp4"),
            reel_clip_sec=reel.get("max_clip_sec", 4.0),
            transition_type=reel.get("transition_type", "dissolve"),
            transition_sec=reel.get("transition_sec", 0.5),
            music_track=reel.get("music_track", ""),
            music_volume=reel.get("music_volume", 0.22),
            extra_config={
                "paths": paths,
                "hardware": hw,
                "video": vid,
                "highlight_reel": reel,
                "safety": safety,
                "ai": ai,
                "lens": lens
            }
        )
        return settings, ai, lens
