import os
import subprocess
from typing import List, Dict
import cv2

class DeliveryExporter:
    PROFILES = {
        "instagram_reel": {"w": 1080, "h": 1920, "crf": "21", "bitrate": "12M"},
        "youtube_4k": {"w": 3840, "h": 2160, "crf": "17", "bitrate": "45M"},
        "web_portfolio": {"w": 1920, "h": 1080, "crf": "22", "bitrate": "8M"},
    }

    @staticmethod
    def apply_corner_watermark(bgr, text: str = "L3N5_z0s0"):
        if not text:
            return bgr
        out = bgr.copy()
        h, w = out.shape[:2]
        cv2.putText(out, text, (w - max(220, len(text) * 14), h - 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (235, 245, 255), 1, cv2.LINE_AA)
        return out

    @classmethod
    def transcode_delivery_profile(cls, src_mp4: str, out_mp4: str, profile: str = "web_portfolio") -> bool:
        cfg = cls.PROFILES.get(profile, cls.PROFILES["web_portfolio"])
        cmd = [
            "ffmpeg", "-y", "-v", "error", "-i", src_mp4,
            "-vf", f"scale={cfg['w']}:{cfg['h']}:force_original_aspect_ratio=decrease,pad={cfg['w']}:{cfg['h']}:(ow-iw)/2:(oh-ih)/2",
            "-c:v", "libx264", "-preset", "medium", "-crf", cfg["crf"], "-maxrate", cfg["bitrate"], "-bufsize", cfg["bitrate"],
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", out_mp4
        ]
        subprocess.run(cmd, capture_output=True)
        return os.path.exists(out_mp4)

    @staticmethod
    def export_fcpxml_timeline(clips: List[Dict], out_xml_path: str, project_name: str = "L3N5_z0s0_Selects") -> str:
        """Exports pre-culled selects as an FCPXML 1.9 timeline for DaVinci Resolve / Premiere Pro."""
        asset_lines = []
        spine_lines = []
        offset_sec = 0.0
        for idx, c in enumerate(clips, 1):
            fp = os.path.abspath(c.get("file_path", "")).replace("\\", "/")
            dur = max(1.0, float(c.get("duration_sec") or 3.5))
            aid = f"r{idx + 1}"
            name = c.get("clip_id", f"clip_{idx}")
            asset_lines.append(f'    <asset id="{aid}" name="{name}" src="file:///{fp}" start="0s" duration="{dur:.2f}s" hasVideo="1"/>')
            spine_lines.append(f'          <asset-clip name="{name}" ref="{aid}" offset="{offset_sec:.2f}s" duration="{dur:.2f}s"/>')
            offset_sec += dur

        xml_doc = ('<?xml version="1.0" encoding="UTF-8"?><!DOCTYPE fcpxml><fcpxml version="1.9"><resources>'+'<format id="r1" frameDuration="1001/30000s" width="1920" height="1080"/>'+"".join(asset_lines) + f'</resources><library><event name="{project_name}">  <project name="{project_name}">' + f'        <sequence format="r1" duration="{offset_sec:.2f}s"> <spine>'+ "".join(spine_lines)+ '    </spine>    </sequence>  </project></event></library></fcpxml>')
        os.makedirs(os.path.dirname(os.path.abspath(out_xml_path)), exist_ok=True)
        with open(out_xml_path, "w", encoding="utf-8", newline="") as f:
            f.write(xml_doc)
        return os.path.abspath(out_xml_path)
