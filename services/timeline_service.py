import os
import subprocess
from typing import List, Dict
import cv2
import numpy as np
from services.logging_service import LoggingService

class TimelineService:
    def __init__(self, output_dir: str = "./processed", fps: float = 30.0, width: int = 1920, height: int = 1080):
        self.output_dir = output_dir
        self.fps = fps
        self.width = width
        self.height = height
        self.logger = LoggingService.get_logger("TimelineService")
        os.makedirs(self.output_dir, exist_ok=True)

    @staticmethod
    def _burn_lower_third(bgr: np.ndarray, title: str, subtitle: str = "") -> np.ndarray:
        if not title:
            return bgr
        out = bgr.copy()
        h, w = out.shape[:2]
        overlay = out.copy()
        cv2.rectangle(overlay, (36, h - 115), (min(w - 36, 680), h - 36), (10, 25, 35), -1)
        cv2.addWeighted(overlay, 0.72, out, 0.28, 0, out)
        cv2.line(out, (36, h - 115), (36, h - 36), (56, 189, 248), 4)
        cv2.putText(out, title.replace("_", " ").title(), (54, h - 76), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
        if subtitle:
            cv2.putText(out, subtitle, (54, h - 48), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (125, 211, 252), 1, cv2.LINE_AA)
        return out

    def render_photo_ken_burns_clip(
        self,
        photo_path: str,
        out_mp4: str,
        duration_sec: float = 3.5,
        zoom_end: float = 1.14,
        title: str = "",
        subtitle: str = ""
    ) -> bool:
        bgr = cv2.imread(photo_path)
        if bgr is None:
            return False
        total_frames = max(2, int(round(duration_sec * self.fps)))
        cmd = [
            "ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-vcodec", "rawvideo",
            "-s", f"{self.width}x{self.height}", "-pix_fmt", "bgr24", "-r", str(self.fps),
            "-i", "-", "-c:v", "libx264", "-preset", "fast", "-crf", "18",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", out_mp4
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        sh, sw = bgr.shape[:2]
        for i in range(total_frames):
            t = i / float(max(total_frames - 1, 1))
            z = 1.0 + (zoom_end - 1.0) * t
            cw, ch = int(sw / z), int(sh / z)
            x1 = max(0, (sw - cw) // 2)
            y1 = max(0, (sh - ch) // 2)
            frm = cv2.resize(bgr[y1:y1 + ch, x1:x1 + cw], (self.width, self.height), interpolation=cv2.INTER_LANCZOS4)
            if 0.12 <= t <= 0.88:
                frm = self._burn_lower_third(frm, title, subtitle)
            proc.stdin.write(frm.tobytes())
        proc.stdin.close()
        proc.wait()
        return os.path.exists(out_mp4)

    def assemble_story_sequence(self, items: List[Dict], output_name: str = "story_sequence.mp4") -> str:
        """Mixes video clips and Ken Burns photo clips into a single continuous H.264 master."""
        part_files = []
        for idx, it in enumerate(items):
            fp = it.get("path", "")
            if not fp or not os.path.exists(fp):
                continue
            seg_mp4 = os.path.join(self.output_dir, f"_seq_part_{idx:03d}.mp4")
            if it.get("type") == "photo":
                ok = self.render_photo_ken_burns_clip(fp, seg_mp4, float(it.get("duration", 3.5)), 1.14, it.get("label", ""), it.get("site", ""))
                if ok:
                    part_files.append(seg_mp4)
            else:
                subprocess.run([
                    "ffmpeg", "-y", "-v", "error", "-i", fp,
                    "-vf", f"scale={self.width}:{self.height}:force_original_aspect_ratio=decrease,pad={self.width}:{self.height}:(ow-iw)/2:(oh-ih)/2,fps={self.fps}",
                    "-an", "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p", seg_mp4
                ], capture_output=True)
                if os.path.exists(seg_mp4):
                    part_files.append(seg_mp4)

        if not part_files:
            return ""
        concat_txt = os.path.join(self.output_dir, "_seq_concat.txt")
        with open(concat_txt, "w", encoding="utf-8") as f:
            for pf in part_files:
                f.write(f"file '{os.path.abspath(pf).replace(chr(92), '/')}'")
        final_mp4 = os.path.join(self.output_dir, output_name)
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", concat_txt, "-c", "copy", "-movflags", "+faststart", final_mp4], capture_output=True)
        for pf in part_files:
            if os.path.exists(pf):
                os.remove(pf)
        if os.path.exists(concat_txt):
            os.remove(concat_txt)
        return os.path.abspath(final_mp4) if os.path.exists(final_mp4) else ""
