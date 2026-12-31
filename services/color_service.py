import cv2
import numpy as np
from typing import Optional, Tuple
from models import ColorConfig
from services.logging_service import LoggingService

try:
    import torch
    from PIL import Image
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation
except ImportError:
    torch = None
    AutoImageProcessor = None
    AutoModelForDepthEstimation = None

class ColorService:
    _depth_processor = None
    _depth_model = None
    _depth_device = "cpu"
    _depth_init_attempted = False

    def __init__(self, use_depth_anything: bool = False):
        self.logger = LoggingService.get_logger("ColorService")
        self.use_depth_anything = use_depth_anything
        self._locked_gains: Optional[Tuple[float, float, float]] = None
        self._locked_backscatter: Optional[np.ndarray] = None
        if self.use_depth_anything and not ColorService._depth_init_attempted:
            self._init_depth_model()

    @classmethod
    def _init_depth_model(cls) -> None:
        cls._depth_init_attempted = True
        if torch is None or AutoImageProcessor is None:
            return
        try:
            model_id = "depth-anything/Depth-Anything-V2-Small-hf"
            cls._depth_device = "cuda" if torch.cuda.is_available() else "cpu"
            cls._depth_processor = AutoImageProcessor.from_pretrained(model_id)
            cls._depth_model = AutoModelForDepthEstimation.from_pretrained(model_id).to(cls._depth_device).eval()
            LoggingService.get_logger("ColorService").info(
                f"Loaded Depth-Anything-V2-Small on [{cls._depth_device.upper()}] for Sea-thru attenuation."
            )
        except Exception as e:
            LoggingService.get_logger("ColorService").warning(
                f"Depth-Anything-V2 unavailable ({e}); using luminance-proxy range map."
            )
            cls._depth_model = None

    @staticmethod
    def _srgb_to_linear(img: np.ndarray) -> np.ndarray:
        x = np.clip(img, 0.0, 1.0)
        return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)

    @staticmethod
    def _linear_to_srgb(img: np.ndarray) -> np.ndarray:
        x = np.clip(img, 0.0, 1.0)
        return np.where(x <= 0.0031308, x * 12.92, 1.055 * (x ** (1.0 / 2.4)) - 0.055)

    @staticmethod
    def _aces_filmic(x: np.ndarray) -> np.ndarray:
        # Narkowicz ACES filmic curve prevents highlight clipping on white cuttlefish & sand
        a, b, c, d, e = 2.51, 0.03, 2.43, 0.59, 0.14
        return np.clip((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0)

    def _estimate_normalized_range_map(self, bgr: np.ndarray) -> np.ndarray:
        h, w = bgr.shape[:2]
        if self._depth_model is not None and self._depth_processor is not None and torch is not None:
            try:
                rgb = cv2.cvtColor(cv2.resize(bgr, (384, 216)), cv2.COLOR_BGR2RGB)
                inputs = self._depth_processor(images=Image.fromarray(rgb), return_tensors="pt")
                inputs = {k: v.to(self._depth_device) for k, v in inputs.items()}
                with torch.no_grad():
                    pred = self._depth_model(**inputs).predicted_depth
                disp = pred.squeeze().cpu().numpy().astype(np.float32)
                d_min, d_max = float(disp.min()), float(disp.max())
                if d_max - d_min > 1e-5:
                    # Depth Anything outputs inverse depth (proximity); invert to get distance z in [0.1, 1.0]
                    prox = (disp - d_min) / (d_max - d_min)
                    dist_map = 1.0 - (0.85 * prox)
                    return cv2.resize(dist_map, (w, h), interpolation=cv2.INTER_LINEAR)
            except Exception:
                pass

        # Fallback range proxy: water background is uniform cyan/blue, foreground has stronger local contrast
        small = cv2.resize(bgr, (160, 90)).astype(np.float32) / 255.0
        gray = cv2.cvtColor((small * 255).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        local_var = cv2.GaussianBlur((gray - cv2.GaussianBlur(gray, (15, 15), 0)) ** 2, (15, 15), 0)
        prox = np.clip(np.sqrt(local_var) * 6.0, 0.0, 0.85)
        return cv2.resize(1.0 - prox, (w, h), interpolation=cv2.INTER_LINEAR)

    def resolve_parameters(self, cap: cv2.VideoCapture, config: ColorConfig) -> ColorConfig:
        if not config.auto_depth:
            return config
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total <= 0:
            return config
        step = max(1, total // 12)
        deficits = []
        bs_samples = []
        gain_samples = []

        for idx in range(0, total, step):
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if not ret:
                continue
            small = cv2.resize(frame, (320, 180)).astype(np.float32) / 255.0
            lin = self._srgb_to_linear(small)
            bs = np.percentile(lin.reshape(-1, 3), 1.5, axis=0) * 0.75
            bs_samples.append(bs)

            direct = np.clip(lin - bs, 0.001, 1.0)
            mb, mg, mr = float(np.mean(direct[:, :, 0])), float(np.mean(direct[:, :, 1])), float(np.mean(direct[:, :, 2]))
            dom = max(mb, mg, 1e-4)
            deficits.append(np.clip(1.0 - (mr / dom), 0.0, 1.0))

            t_gray = (mb + mg + mr) / 3.0
            gain_samples.append([
                np.clip(t_gray / max(mb, 1e-4), 0.75, 1.30),
                np.clip(t_gray / max(mg, 1e-4), 0.70, 1.25),
                np.clip(t_gray / max(mr, 1e-4), 1.05, 2.60)
            ])

        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        if not deficits:
            return config

        # Temporally lock backscatter & white-balance gains across the entire clip to eliminate color flicker
        self._locked_backscatter = np.median(np.array(bs_samples), axis=0).astype(np.float32)
        med_gains = np.median(np.array(gain_samples), axis=0)
        self._locked_gains = (float(med_gains[0]), float(med_gains[1]), float(med_gains[2]))

        avg_d = float(np.mean(deficits))
        return ColorConfig(
            auto_depth=True,
            red_boost=round(float(np.clip(0.55 + avg_d * 0.45, 0.55, 1.0)), 3),
            contrast=max(config.contrast, 1.08),
            clahe_clip=round(float(np.clip(1.6 + avg_d * 1.2, 1.6, 2.8)), 2)
        )

    def grade_frame(self, frame: np.ndarray, params: ColorConfig) -> np.ndarray:
        is_16bit = (frame.dtype == np.uint16)
        max_val = 65535.0 if is_16bit else 255.0
        strength = float(np.clip(params.red_boost, 0.0, 1.0))

        srgb = frame.astype(np.float32) / max_val
        lin = self._srgb_to_linear(srgb)

        # 1. Sea-thru Backscatter Veil Subtraction: J_c = I_c - B_c
        bs = self._locked_backscatter if self._locked_backscatter is not None else (np.percentile(lin.reshape(-1, 3), 1.5, axis=0) * 0.75)
        bs_safe = np.minimum(bs, np.mean(lin.reshape(-1, 3), axis=0) * 0.35)
        direct = np.clip(lin - bs_safe * strength, 0.0005, 1.0)

        # 2. Range-Dependent Beer-Lambert Attenuation Recovery: exp(beta_c * z(x, y))
        z_map = self._estimate_normalized_range_map(
            (srgb * 255.0).astype(np.uint8) if is_16bit else frame
        )
        beta_b = 0.08 * strength
        beta_g = 0.14 * strength
        beta_r = 0.85 * strength

        att_b = np.exp(beta_b * z_map)
        att_g = np.exp(beta_g * z_map)
        att_r = np.exp(beta_r * z_map)

        restored = np.empty_like(direct)
        restored[:, :, 0] = direct[:, :, 0] * att_b
        restored[:, :, 1] = direct[:, :, 1] * att_g
        restored[:, :, 2] = direct[:, :, 2] * att_r

        # 3. Temporally Locked Illuminant White Balance
        if self._locked_gains is not None:
            gb, gg, gr = self._locked_gains
        else:
            mb = max(float(np.mean(restored[:, :, 0])), 1e-4)
            mg = max(float(np.mean(restored[:, :, 1])), 1e-4)
            mr = max(float(np.mean(restored[:, :, 2])), 1e-4)
            tg = (mb + mg + mr) / 3.0
            gb = float(np.clip(tg / mb, 0.75, 1.30))
            gg = float(np.clip(tg / mg, 0.70, 1.25))
            gr = float(np.clip(tg / mr, 1.05, 2.40))

        restored[:, :, 0] *= (1.0 - strength) + gb * strength
        restored[:, :, 1] *= (1.0 - strength) + gg * strength
        restored[:, :, 2] *= (1.0 - strength) + gr * strength

        # 4. ACES Filmic Tone Mapping + Gamma Encode back to sRGB
        mapped = self._aces_filmic(restored * 1.18)
        out_srgb = self._linear_to_srgb(mapped)

        if is_16bit:
            return np.clip(out_srgb * 65535.0, 0, 65535).astype(np.uint16)

        bgr_u8 = np.clip(out_srgb * 255.0, 0, 255).astype(np.uint8)
        lab = cv2.cvtColor(bgr_u8, cv2.COLOR_BGR2LAB)
        l, a, b_ch = cv2.split(lab)
        l = cv2.createCLAHE(clipLimit=params.clahe_clip, tileGridSize=(8, 8)).apply(l)
        a = np.clip(a.astype(np.float32) + (6.0 * strength), 0, 255).astype(np.uint8)
        final_bgr = cv2.cvtColor(cv2.merge([l, a, b_ch]), cv2.COLOR_LAB2BGR)
        return cv2.convertScaleAbs(final_bgr, alpha=params.contrast, beta=0)
