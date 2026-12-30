import os
import shutil
from typing import List
from services.logging_service import LoggingService

class PreflightService:
    @staticmethod
    def validate_environment(
        input_files: List[str],
        output_dir: str,
        free_space_multiplier: float = 2.5,
        require_ffmpeg: bool = True
    ) -> bool:
        logger = LoggingService.get_logger("PreflightService")
        os.makedirs(output_dir, exist_ok=True)

        if require_ffmpeg and shutil.which("ffmpeg") is None:
            logger.critical("FFmpeg executable not found in PATH. Install FFmpeg and retry.")
            return False

        total_in = sum(os.path.getsize(f) for f in input_files if os.path.exists(f))
        req = int(total_in * free_space_multiplier)
        _, _, free = shutil.disk_usage(os.path.abspath(output_dir))

        if free < req:
            logger.critical(
                f"Low disk space in '{output_dir}': "
                f"{free / (1024**3):.2f}GB free < {req / (1024**3):.2f}GB required."
            )
            return False

        logger.info(
            f"Preflight OK -> Free space: {free / (1024**3):.2f}GB "
            f"(Required: {req / (1024**3):.2f}GB)"
        )
        return True
