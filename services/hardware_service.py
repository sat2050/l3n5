import os
import platform
import shutil
import subprocess
from typing import Tuple
from services.logging_service import LoggingService

class HardwareService:
    @staticmethod
    def _detect_ram_gb() -> int:
        sys_name = platform.system()
        try:
            if sys_name == "Linux" and os.path.exists("/proc/meminfo"):
                with open("/proc/meminfo", "r", encoding="utf-8") as f:
                    for line in f:
                        if line.startswith("MemTotal:"):
                            return max(4, round(int(line.split()[1]) / (1024 ** 2)))
            elif sys_name == "Windows":
                out = subprocess.check_output(
                    ["powershell", "-NoProfile", "-Command",
                     "(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory"],
                    text=True
                ).strip()
                if out.isdigit():
                    return max(4, round(int(out) / (1024 ** 3)))
        except Exception:
            pass
        return 16

    @staticmethod
    def _detect_gpu() -> Tuple[str, str]:
        if shutil.which("nvidia-smi"):
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                    text=True
                ).strip()
                if out:
                    return "nvidia", out.splitlines()[0].strip()
            except Exception:
                pass

        if platform.system() == "Linux" and shutil.which("lspci"):
            try:
                out = subprocess.check_output(["lspci"], text=True)
                for line in out.splitlines():
                    if any(k in line for k in ("VGA compatible controller", "3D controller")):
                        u = line.upper()
                        desc = line.split(":", 2)[-1].strip()
                        if "NVIDIA" in u:
                            return "nvidia", desc
                        if "AMD" in u or "RADEON" in u:
                            return "amd", desc
                        if "INTEL" in u:
                            return "intel", desc
            except Exception:
                pass

        if platform.system() == "Windows":
            try:
                out = subprocess.check_output(
                    ["powershell", "-NoProfile", "-Command",
                     "(Get-CimInstance Win32_VideoController).Name"],
                    text=True
                ).strip()
                for line in out.splitlines():
                    u = line.upper()
                    if any(k in u for k in ["NVIDIA", "RTX", "GTX"]):
                        return "nvidia", line.strip()
                    if "AMD" in u or "RADEON" in u:
                        return "amd", line.strip()
                    if "INTEL" in u:
                        return "intel", line.strip()
            except Exception:
                pass

        return "cpu", "Generic CPU"

    @classmethod
    def detect_system_specs(cls) -> Tuple[str, str, int]:
        ram = cls._detect_ram_gb()
        gtype, gmodel = cls._detect_gpu()
        LoggingService.get_logger("HardwareService").info(
            f"[{platform.system()}] Detected GPU: [{gtype.upper()}] {gmodel} | RAM: {ram}GB"
        )
        return gtype, gmodel, ram
