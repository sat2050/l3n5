# L3N5_z0s0 — Autonomous Multi-Camera & Archive Media Studio

Cross-platform (Windows & Linux) AI media studio for **GoPro Hero 13**, **Canon EOS R5 Mark II**, and **multi-decade scanned family archives**.

## Quick Start
```powershell
python -m venv Z:\lens
Set-ExecutionPolicy -ExecutionPolicy Bypass -Scope Process
Z:\lens\Scripts\Activate.ps1

pip install torch torchvision --index-url https://pytorch.org
pip install -r requirements.txt
pytest -v
```

## Common Commands
* **Dry-Run (Preview Rejections):** `python main.py --autonomous --dir "D:\Media\Dump" --site "Andaman" --dry-run`
* **Live Run + Recycle Bin Purge:** `python main.py --autonomous --dir "D:\Media\Dump" --site "Andaman" --lens-align gopro_wide --vertical --music "D:\Audio\ambient.mp3" --purge-raw`
* **Multi-Decade Family Prints:** `python main.py --autonomous --dir "D:\Scans\1984_Album" --year 1984 --site "Old Delhi" --scanned-prints`
* **Enroll Face Across Decades:** `python main.py --enroll-face "Dad" "D:\Archive\dad_1982.jpg" 1980s`
* **Search Catalog:** `python main.py --search "Dad 1984"`
* **Open Visual Browser Gallery:** `python main.py --gallery`
