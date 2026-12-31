from dataclasses import dataclass, field, asdict
from typing import Tuple, Dict, Any, Optional

GPU_ENCODER_MAP = {
    "nvidia": "hevc_nvenc",
    "amd": "hevc_amf",
    "intel": "hevc_qsv",
    "cpu": "libx265"
}

@dataclass
class PipelineSettings:
    output_dir: str = "./processed"
    log_dir: str = "./logs"
    db_path: str = "./z0s0_catalog.db"
    dive_site: str = "Unknown Location"
    scanned_prints: bool = False
    override_year: Optional[int] = None
    vertical_reel: bool = True
    output_resolution: Tuple[int, int] = (3840, 2160)
    fps: int = 60
    gpu_type: str = "nvidia"
    gpu_model: str = "GeForce RTX 5070"
    ram_gb: int = 16
    max_workers: int = 2
    use_cuda_decode: bool = True
    denoise_audio: bool = True
    bypass_tracking: bool = True
    color_mode: str = "raw"
    magenta_tint: int = 8
    lens_correction: str = "none"
    lens_k1: Optional[float] = None
    enhance_eyes: bool = True
    eye_sharpen_strength: float = 0.65
    resume: bool = True
    use_recycle_bin: bool = True
    enable_lens_correction: bool = False
    enable_eye_enhancement: bool = False
    enable_face_recognition: bool = False
    bypass_preflight: bool = True
    merge_highlight_reel: bool = True
    highlight_filename: str = "z0s0_highlight_reel.mp4"
    reel_clip_sec: float = 4.0
    transition_type: str = "dissolve"
    transition_sec: float = 0.5
    music_track: str = ""
    music_volume: float = 0.22
    extra_config: Dict[str, Any] = field(default_factory=dict)

    @property
    def target_resolution(self) -> Tuple[int, int]:
        return (1080, 1920) if self.vertical_reel else self.output_resolution

    @property
    def ffmpeg_encoder(self) -> str:
        return GPU_ENCODER_MAP.get(self.gpu_type.lower(), "libx265")

    def get_safe_worker_count(self) -> Tuple[int, str]:
        max_by_ram = max(1, (self.ram_gb - 4) // 4)
        mu = self.gpu_model.upper()
        if self.gpu_type == "cpu":
            max_by_gpu = max_by_ram
        elif any(t in mu for t in ["5070", "5080", "5090", "4070", "4080", "4090"]):
            max_by_gpu = 6
        elif any(t in mu for t in ["1650", "1660", "3050", "6500", "A380"]):
            max_by_gpu = 2
        else:
            max_by_gpu = 3
        safe = min(max_by_ram, max_by_gpu)
        if self.max_workers > safe:
            return safe, f"Throttling {self.max_workers} -> {safe} workers for {self.ram_gb}GB RAM & {self.gpu_model}."
        return max(1, self.max_workers), ""

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["output_resolution"] = list(self.output_resolution)
        d.pop("extra_config", None)
        return d

@dataclass
class ColorConfig:
    auto_depth: bool = True
    red_boost: float = 0.35
    contrast: float = 1.15
    clahe_clip: float = 2.0

@dataclass
class TrackingConfig:
    enabled: bool = False
    initial_bbox: Tuple[int, int, int, int] = (0, 0, 0, 0)
    crop_zoom: float = 1.15

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["initial_bbox"] = list(self.initial_bbox)
        return d

@dataclass
class ClipJob:
    id: str
    source_file: str
    start_time: str
    end_time: str
    detected_label: str = "manual"
    people: str = ""
    color: ColorConfig = field(default_factory=ColorConfig)
    tracking: TrackingConfig = field(default_factory=TrackingConfig)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "source_file": self.source_file,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "detected_label": self.detected_label,
            "people": self.people,
            "color_grade": asdict(self.color),
            "subject_tracking": self.tracking.to_dict()
        }

@dataclass
class CatalogRecord:
    clip_id: str
    file_path: str
    thumbnail_path: str
    source_file: str
    dive_site: str
    detected_label: str
    duration_sec: float
    resolution: str
    is_vertical: bool
    red_boost: float
    clahe_clip: float
    file_size_mb: float
    media_type: str = "video"
    camera_model: str = "GoPro Hero 13"
    lens_model: str = ""
    focal_length: str = ""
    aperture: str = ""
    shutter_speed: str = ""
    iso: str = ""
    gps_coords: str = ""
    people: str = ""
    capture_year: int = 2026
    capture_date: str = ""
    sharpness_score: float = 0.0
    fps: float = 0.0
    tags: str = ""
    created_at: str = ""
