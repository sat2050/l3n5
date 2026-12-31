import os
import subprocess
from typing import List, Tuple, Optional

class MediaService:
    def __init__(
        self,
        output_dir: str,
        resolution: Tuple[int, int],
        fps: int,
        encoder: str,
        denoise_audio: bool = True
    ):
        self.output_dir = output_dir
        self.out_w, self.out_h = resolution
        self.fps = fps
        self.encoder = encoder
        self.denoise_audio = denoise_audio
        os.makedirs(self.output_dir, exist_ok=True)

    def _get_encoder_flags(self) -> List[str]:
        if self.encoder == "hevc_nvenc":
            return [
                "-c:v", "hevc_nvenc", "-preset", "p5", "-tune", "hq",
                "-rc", "vbr", "-cq", "19", "-profile:v", "main10",
                "-pix_fmt", "p010le", "-tag:v", "hvc1"
            ]
        elif self.encoder == "hevc_amf":
            return ["-c:v", "hevc_amf", "-quality", "quality", "-pix_fmt", "p010le", "-tag:v", "hvc1"]
        elif self.encoder == "hevc_qsv":
            return ["-c:v", "hevc_qsv", "-preset", "medium", "-global_quality", "19", "-pix_fmt", "p010le", "-tag:v", "hvc1"]
        return ["-c:v", "libx265", "-preset", "fast", "-crf", "19", "-pix_fmt", "p010le", "-tag:v", "hvc1"]

    def _get_audio_flags(self) -> List[str]:
        if self.denoise_audio:
            return ["-af", "afftdn=nf=-25,loudnorm=I=-16:TP=-1.5:LRA=11", "-c:a", "aac", "-b:a", "192k"]
        return ["-c:a", "copy"]

    def trim_lossless(self, source_file: str, start_time: str, end_time: str, clip_id: str) -> str:
        temp = os.path.join(self.output_dir, f"{clip_id}_raw_cut.mp4")
        subprocess.run(
            ["ffmpeg", "-y", "-ss", start_time, "-to", end_time, "-i", source_file, "-c", "copy", temp],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT
        )
        return temp

    def open_render_pipe(self, audio_src: str, out_path: str, fps: float) -> subprocess.Popen:
        cmd = [
            "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
            "-s", f"{self.out_w}x{self.out_h}", "-pix_fmt", "bgr24", "-r", str(fps),
            "-i", "-", "-i", audio_src, "-map", "0:v:0", "-map", "1:a?",
            *self._get_encoder_flags(), *self._get_audio_flags(), "-shortest", out_path
        ]
        err_log = open(out_path + '.ffmpeg.log', 'w', encoding='utf-8')
        return subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=err_log)

    def build_smart_highlight_reel(
        self,
        clip_paths: List[str],
        reel_filename: str,
        max_clip_sec: float = 4.0,
        transition_type: str = "dissolve",
        transition_sec: float = 0.5,
        music_track: Optional[str] = None,
        music_volume: float = 0.22
    ) -> str:
        valid = [p for p in clip_paths if p and os.path.exists(p)]
        if len(valid) < 2:
            return ""
        out_path = os.path.join(self.output_dir, reel_filename)
        cmd = ["ffmpeg", "-y"]
        durs = []
        for p in valid:
            pr = subprocess.run(
                ["ffprobe", "-v", "error", "-show_entries", "format=duration",
                 "-of", "default=noprint_wrappers=1:nokey=1", p],
                capture_output=True, text=True
            )
            d = float(pr.stdout.strip()) if pr.stdout.strip() else max_clip_sec
            td = min(d, max_clip_sec)
            cmd.extend(["-ss", f"{max(0.0, (d - td) / 2.0):.3f}", "-t", f"{td:.3f}", "-i", p])
            durs.append(td)

        has_m = bool(music_track and os.path.exists(music_track))
        if has_m:
            cmd.extend(["-stream_loop", "-1", "-i", music_track])

        fp = []
        vp = "[0:v]"
        ap = "[0:a]"
        off = durs[0] - transition_sec
        for i in range(1, len(valid)):
            vo = f"[v{i}]" if i < len(valid) - 1 else "[vout]"
            ao = f"[a{i}]" if i < len(valid) - 1 else "[aclips]"
            fp.append(f"{vp}[{i}:v]xfade=transition={transition_type}:duration={transition_sec}:offset={max(0.1, off):.3f}{vo}")
            fp.append(f"{ap}[{i}:a]acrossfade=d={transition_sec}{ao}")
            vp, ap = vo, ao
            off += (durs[i] - transition_sec)

        if has_m:
            fp.append(f"[{len(valid)}:a]volume={music_volume:.2f}[bg]")
            fp.append("[aclips][bg]amix=inputs=2:duration=first:dropout_transition=2[afinal]")
            amap = "[afinal]"
        else:
            amap = "[aclips]"

        cmd.extend([
            "-filter_complex", ";".join(fp),
            "-map", "[vout]", "-map", amap,
            *self._get_encoder_flags(), "-c:a", "aac", "-b:a", "192k",
            "-shortest", out_path
        ])
        res = subprocess.run(cmd, capture_output=True, text=True)
        return out_path if res.returncode == 0 else ""

    @staticmethod
    def detect_audio_beat_intervals(audio_path: str, clip_count: int, fallback_sec: float = 3.0) -> list:
        if not audio_path or not os.path.exists(audio_path):
            return [fallback_sec] * clip_count
        try:
            import wave
            import numpy as np
            wav_tmp = audio_path
            if not audio_path.lower().endswith(".wav"):
                wav_tmp = audio_path + "_tmp_beats.wav"
                subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", audio_path, "-ac", "1", "-ar", "16000", wav_tmp], capture_output=True)
            with wave.open(wav_tmp, "rb") as wf:
                sr = wf.getframerate()
                samples = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32)
            if wav_tmp != audio_path and os.path.exists(wav_tmp):
                os.remove(wav_tmp)
            hop = sr // 10
            energies = np.array([np.mean(samples[i:i + hop] ** 2) for i in range(0, len(samples) - hop, hop)])
            flux = np.maximum(0.0, np.diff(energies, prepend=energies[0]))
            thresh = float(np.percentile(flux, 82))
            beats = [0.0]
            for idx, val in enumerate(flux):
                t = idx * 0.1
                if val >= thresh and (t - beats[-1]) >= 1.8:
                    beats.append(round(t, 2))
            intervals = [round(beats[i + 1] - beats[i], 2) for i in range(len(beats) - 1)]
            if not intervals:
                return [fallback_sec] * clip_count
            return [intervals[i % len(intervals)] for i in range(clip_count)]
        except Exception:
            return [fallback_sec] * clip_count

    def build_beat_synced_reel(
        self,
        clip_paths: list,
        output_filename: str = "beat_synced_reel.mp4",
        music_track: str = "",
        music_volume: float = 0.85
    ) -> str:
        valid = [p for p in clip_paths if p and os.path.exists(p)]
        if not valid:
            return ""
        durations = self.detect_audio_beat_intervals(music_track, len(valid), fallback_sec=2.8)
        trimmed = []
        for idx, (vp, dur) in enumerate(zip(valid, durations)):
            seg = os.path.join(self.output_dir, f"_beat_seg_{idx:03d}.mp4")
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", vp, "-t", str(dur), "-c", "copy", seg], capture_output=True)
            if os.path.exists(seg):
                trimmed.append(seg)
        out = self.build_smart_highlight_reel(trimmed, output_filename, 4.0, "fade", 0.35, music_track, music_volume)
        for s in trimmed:
            if os.path.exists(s):
                os.remove(s)
        return out
