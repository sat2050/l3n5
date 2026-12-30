import os
import re
import subprocess
from dataclasses import dataclass
from datetime import datetime
from typing import Optional
import exifread
from PIL import Image, ExifTags

try:
    import reverse_geocoder as rg
except ImportError:
    rg = None

try:
    import piexif
except ImportError:
    piexif = None

@dataclass
class MediaMetadata:
    capture_date: str = ""
    capture_year: int = 2026
    camera_model: str = "Unknown Camera"
    lens_model: str = ""
    focal_length: str = ""
    aperture: str = ""
    shutter_speed: str = ""
    iso: str = ""
    gps_coords: str = ""

class MetadataService:
    @staticmethod
    def _dms_to_dec(dms, ref: str) -> Optional[float]:
        try:
            v = (
                (float(dms[0].num) / float(dms[0].den))
                + (float(dms[1].num) / float(dms[1].den)) / 60.0
                + (float(dms[2].num) / float(dms[2].den)) / 3600.0
            )
            return round(-v if ref in ("S", "W") else v, 6)
        except Exception:
            return None

    @classmethod
    def extract_photo_metadata(cls, file_path: str) -> MediaMetadata:
        meta = MediaMetadata(camera_model="Canon EOS R5 Mark II")
        try:
            with open(file_path, "rb") as f:
                tags = exifread.process_file(f, details=False)
            if tags:
                make = str(tags.get("Image Make", "")).strip()
                model = str(tags.get("Image Model", "")).strip()
                if model:
                    meta.camera_model = (
                        f"{make} {model}".strip()
                        if make and not model.lower().startswith(make.lower())
                        else model
                    )
                meta.lens_model = str(tags.get("EXIF LensModel", "")).strip()
                fl = tags.get("EXIF FocalLength")
                if fl and fl.values:
                    fv = float(fl.values[0].num) / float(fl.values[0].den)
                    meta.focal_length = f"{int(fv) if fv.is_integer() else round(fv, 1)}mm"
                fn = tags.get("EXIF FNumber")
                if fn and fn.values:
                    meta.aperture = f"f/{round(float(fn.values[0].num) / float(fn.values[0].den), 1)}"
                exp = tags.get("EXIF ExposureTime")
                if exp:
                    meta.shutter_speed = f"{exp}s"
                iso = tags.get("EXIF ISOSpeedRatings")
                if iso:
                    meta.iso = f"ISO {iso}"
                dt_tag = tags.get("EXIF DateTimeOriginal") or tags.get("Image DateTime")
                if dt_tag:
                    dt = datetime.strptime(str(dt_tag).strip().replace(":", "-", 2)[:19], "%Y-%m-%d %H:%M:%S")
                    meta.capture_date, meta.capture_year = dt.strftime("%Y-%m-%d %H:%M:%S"), dt.year
                lat_t, lon_t = tags.get("GPS GPSLatitude"), tags.get("GPS GPSLongitude")
                if lat_t and lon_t:
                    lat = cls._dms_to_dec(lat_t.values, str(tags.get("GPS GPSLatitudeRef", "N")))
                    lon = cls._dms_to_dec(lon_t.values, str(tags.get("GPS GPSLongitudeRef", "E")))
                    if lat is not None and lon is not None:
                        meta.gps_coords = f"{lat}, {lon}"
        except Exception:
            pass

        if not meta.capture_date:
            try:
                with Image.open(file_path) as img:
                    exif = img.getexif()
                    if exif:
                        tmap = {ExifTags.TAGS.get(k, k): v for k, v in exif.items()}
                        if "DateTimeOriginal" in tmap:
                            dt = datetime.strptime(str(tmap["DateTimeOriginal"]).strip().replace(":", "-", 2)[:19], "%Y-%m-%d %H:%M:%S")
                            meta.capture_date, meta.capture_year = dt.strftime("%Y-%m-%d %H:%M:%S"), dt.year
            except Exception:
                pass

        if not meta.capture_date:
            ts = os.path.getmtime(file_path) if os.path.exists(file_path) else datetime.now().timestamp()
            dt = datetime.fromtimestamp(ts)
            meta.capture_date, meta.capture_year = dt.strftime("%Y-%m-%d %H:%M:%S"), dt.year
        return meta

    @classmethod
    def extract_video_metadata(cls, file_path: str) -> MediaMetadata:
        meta = MediaMetadata(camera_model="GoPro Hero 13")
        try:
            res = subprocess.run(
                ["ffprobe", "-v", "error", "-show_entries",
                 "format_tags=creation_time,com.gopro.model,com.apple.quicktime.model,location",
                 "-of", "default=noprint_wrappers=1", file_path],
                capture_output=True, text=True
            )
            kv = dict(line.split("=", 1) for line in res.stdout.splitlines() if "=" in line)
            raw_m = kv.get("com.gopro.model") or kv.get("com.apple.quicktime.model")
            if raw_m:
                meta.camera_model = raw_m.strip()
            if "creation_time" in kv:
                dt = datetime.fromisoformat(kv["creation_time"].strip().replace("Z", "+00:00"))
                meta.capture_date, meta.capture_year = dt.strftime("%Y-%m-%d %H:%M:%S"), dt.year
            if "location" in kv:
                m = re.match(r"([+-]\d+\.\d+)([+-]\d+\.\d+)", kv["location"].strip())
                if m:
                    meta.gps_coords = f"{round(float(m.group(1)), 6)}, {round(float(m.group(2)), 6)}"
        except Exception:
            pass

        if not meta.capture_date:
            ts = os.path.getmtime(file_path) if os.path.exists(file_path) else datetime.now().timestamp()
            dt = datetime.fromtimestamp(ts)
            meta.capture_date, meta.capture_year = dt.strftime("%Y-%m-%d %H:%M:%S"), dt.year
        return meta

    @staticmethod
    def resolve_place_from_gps(gps_coords: str) -> str:
        if not gps_coords or rg is None:
            return ""
        try:
            lat, lon = [float(x.strip()) for x in gps_coords.split(",")]
            hits = rg.search([(lat, lon)], mode=1)
            if hits:
                return ", ".join(p for p in [hits[0].get("name"), hits[0].get("admin1"), hits[0].get("cc")] if p)
        except Exception:
            pass
        return ""

    @staticmethod
    def preserve_exif_to_jpeg(src: str, dst: str) -> bool:
        if piexif is None or os.path.splitext(src)[1].lower() not in (".jpg", ".jpeg"):
            return False
        try:
            d = piexif.load(src)
            if "0th" in d and piexif.ImageIFD.Orientation in d["0th"]:
                d["0th"][piexif.ImageIFD.Orientation] = 1
            piexif.insert(piexif.dump(d), dst)
            return True
        except Exception:
            return False
