import os
from typing import List, Set, Tuple, Optional

class MediaScanner:
    IGNORED_DIRS: Set[str] = {
        "processed", "logs", "models_cache", "marine_runs", "__pycache__", ".git", ".pytest_cache"
    }
    VIDEO_EXTS: Set[str] = {".mp4", ".mov"}
    PHOTO_EXTS: Set[str] = {".cr3", ".cr2", ".hif", ".heif", ".heic", ".jpg", ".jpeg", ".png"}

    @classmethod
    def find_media_recursive(
        cls,
        root_dir: str,
        extra_ignore_dirs: Optional[Set[str]] = None
    ) -> Tuple[List[str], List[str]]:
        ignored = cls.IGNORED_DIRS.union(extra_ignore_dirs or set())
        videos: List[str] = []
        photos: List[str] = []

        for cur_root, dirs, files in os.walk(root_dir):
            dirs[:] = [
                d for d in sorted(dirs)
                if d.lower() not in ignored and not d.startswith(".")
            ]
            for fn in sorted(files):
                if fn.startswith("."):
                    continue
                ext = os.path.splitext(fn)[1].lower()
                fp = os.path.join(cur_root, fn)
                if ext in cls.VIDEO_EXTS:
                    videos.append(fp)
                elif ext in cls.PHOTO_EXTS:
                    photos.append(fp)

        return videos, photos
