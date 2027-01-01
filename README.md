# L3N5_z0s0 — AI Wildlife & Underwater Post-Production Studio

**L3N5_z0s0** is a GPU-accelerated, modular post-production, cataloging, and automated travel cloud-sync studio designed for wildlife and underwater creators (GoPro Hero 10-bit HEVC, Canon R5 Mark II `.CR3` RAWs, and scanned print archives).

---

## Core Capabilities & Architecture

* **Autonomous Wildlife & Marine Detection (`services/detection_service.py`):** Open-vocabulary `YOLO-World v2` + `BioCLIP` (`hf-hub:imageomics/bioclip`) species identification backed by a local WoRMS / ITIS / GBIF scientific taxonomy database (`taxonomy.db`).
* **Zero-Reencode Lossless Video Cuts & GPU Proxies (`services/media_service.py`):** Stream-copy (`-c copy`) keyframe cutting with automatic 720p H.264 NVENC browser proxy streaming for 10-bit HEVC footage.
* **DaVinci Resolve / Adobe Color Science (`services/transform_service.py` & `transforms/`):**
  * **3×3 Bradford LMS Chromatic Adaptation** (Temp & Green/Magenta Tint) & **ASC CDL** (Slope/Offset/Power).
  * **ACES Filmic Tone Curve**, **Adobe Midtone Clarity**, **Frequency Separation Micro-Texture**, and **Dark-Channel Guided Underwater Dehaze**.
  * **8-Channel Targeted HSL Qualifiers**, **Lift/Gamma/Gain**, **Simulated `f/1.4` Saliency Bokeh**, **GoPro Fisheye Dewarp**, **Backscatter Spot Healing**, and **7 Cinema 3D LUT Presets** (`Coral Pop`, `Teal & Orange`, `Kodak 2383`, `Fuji Velvia 50`, `Bleach Bypass`, `B&W Silver`).
* **Astrophotography Suite (`transforms/astrophotography.py`):** Tailored for 150-600mm telephoto lunar/planetary shots — 4-layer **RegiStax À Trous Wavelet Sharpening**, **Richardson-Lucy Diffraction Deconvolution**, **Sub-Pixel RGB Atmospheric Dispersion Alignment**, **Lunar Limb Chromatic Fringe Removal**, **Mineral Moon Color Pop**, and **AutoStakkert-style Lucky-Imaging Burst/Video Stacking**.
* **Computational Photography (`transforms/computational_photo.py`):** Mertens Exposure-Bracketed HDR Merge, Laplacian Macro Focus Stacking, and OpenCV Panorama Stitching.
* **Non-Destructive Pro NLE Dump Studio (`web/` & `services/sidecar_service.py`):** Browser-based studio (`http://127.0.0.1:8766`) with `.z0s0.json` sidecars, Undo/Redo (`Ctrl+Z`/`Ctrl+Y`), Copy/Paste Grade, 5-star/color culling, `100%` Focus Loupe, Live RGB Parade Scope, and Raw-vs-Graded Split Wipe.
* **PhotoCat Clutter Cleaner & EXIF Organizer (`services/photocat_service.py`):** Perceptual dHash burst-duplicate clustering, screenshot/blur/blank detection, and `YYYY/YYYY-MM_Site` EXIF batch renaming/resizing.
* **Cloud-Sync Travel Memory Daemon (`services/watch_service.py`):** Watches cloud-synced folders while you travel, deduplicates bursts, renders `9:16` vertical mobile stories, sends rich Discord/Telegram/ntfy alerts, updates the GPS Trip Map, and reclaims cloud storage space.

---

## Modular Directory Layout

```text
L3N5_z0s0/
├── main.py                     # Unified CLI entrypoint for all studio, AI & travel workflows
├── config/
│   ├── settings.json           # Hardware, encoding & default site configuration
│   ├── pipeline_modules.json   # Toggleable transform pipeline modules
│   └── user_grade_presets.json # Saved custom color grading presets
├── services/                   # Core backend engines (Detection, Media, Catalog, DumpEditor, Watch, PhotoCat, Timeline, SemanticSearch, Analytics)
├── transforms/                 # Modular color math, HSL curves, Auto-Reframe, Lens Optics & Computational Photography
├── exporters/                  # Social/4K Delivery Profiles, DaVinci/Premiere FCPXML & Offline Expedition Logbook
├── web/                        # Standalone HTML/CSS/JS frontend for the Pro Dump NLE Studio
└── tests/                      # Automated pytest verification suite (26 tests)
```

---

## CLI Command Cheat-Sheet

> Replace `Z:\lens\Scripts\python.exe` with `python` if your virtual environment is already activated.

### 1. Interactive Studios & Visual Search

| Workflow | Command |
| :--- | :--- |
| **Pro Dump NLE Studio** (Color Grade, Split Wipe, AI Cuts, Culling) | `Z:\lens\Scripts\python.exe main.py --dump-editor --dir "C:\temp\media" --site "th"` |
| **Catalog & Semantic Search Web UI** | `Z:\lens\Scripts\python.exe main.py --ui` |
| **Natural-Language CLIP Visual Search** | `Z:\lens\Scripts\python.exe main.py --semantic-search "cuttlefish hovering over coral"` |
| **Keyword Catalog Search** | `Z:\lens\Scripts\python.exe main.py --search "Andaman"` |

### 2. Autonomous Processing, Triage & PhotoCat Cleanup

| Workflow | Command |
| :--- | :--- |
| **Autonomous Batch Detect & Cut** | `Z:\lens\Scripts\python.exe main.py --autonomous --dir "C:\temp\media" --site "th"` |
| **Headless Dump Analysis Report (JSON + HTML)** | `Z:\lens\Scripts\python.exe main.py --analyze-dump --dir "C:\temp\media" --site "th"` |
| **Auto-Keep & Grade Heroes + Trash Rejects** | `Z:\lens\Scripts\python.exe main.py --analyze-dump --dir "C:\temp\media" --auto-keep-heroes --dehaze 0.4 --auto-trash-rejects` |
| **PhotoCat Duplicate & Clutter Scan** | `Z:\lens\Scripts\python.exe main.py --photocat --dir "C:\temp\media"` |
| **PhotoCat EXIF Date/Camera Organizer + Resize** | `Z:\lens\Scripts\python.exe main.py --organize-photos "D:\Archive" --dir "C:\temp\media" --site "th" --max-dim 2048` |

### 3. Travel Cloud-Sync Daemon, Maps & Storytelling

| Workflow | Command |
| :--- | :--- |
| **Cloud-Sync Travel Watcher (Auto-Free Cloud + Discord)** | `Z:\lens\Scripts\python.exe main.py --watch --dir "C:\CloudSync\Uploads" --free-cloud-space --webhook "https://discord.com..."` |
| **Interactive GPS Trip Map & Wildlife Checklist** | `Z:\lens\Scripts\python.exe main.py --trip-map` |
| **Offline HTML5 Expedition Logbook** | `Z:\lens\Scripts\python.exe main.py --trip-book` |
| **Multi-Clip Ken Burns Story Sequencer** | `Z:\lens\Scripts\python.exe main.py --build-story` |
| **Beat-Synced Music Highlight Reel** | `Z:\lens\Scripts\python.exe main.py --beat-reel --music "C:\music\track.mp3"` |
| **Export FCPXML Timeline (DaVinci Resolve / Premiere)** | `Z:\lens\Scripts\python.exe main.py --export-fcpxml "processed\selects.fcpxml"` |
| **Gear, Species & "On This Day" Insights** | `Z:\lens\Scripts\python.exe main.py --insights` |

### 4. Astrophotography & Computational Photography

| Workflow | Command |
| :--- | :--- |
| **Lunar / Planetary Wavelet + Deconvolution Master** | `Z:\\lens\\Scripts\\python.exe main.py --astro-enhance "C:\\temp\\media\\moon.jpg"` |
| **Lucky-Imaging Burst or 4K Video Stacker (Top 25% Seeing)** | `Z:\\lens\\Scripts\\python.exe main.py --lucky-stack "C:\\temp\\media\\moon_video.mp4"` |
| **Bracketed Exposure HDR Merge** | `Z:\lens\Scripts\python.exe main.py --hdr-merge shot_m2.jpg shot_0.jpg shot_p2.jpg` |
| **Macro Focus Stacking** | `Z:\lens\Scripts\python.exe main.py --focus-stack macro_1.jpg macro_2.jpg macro_3.jpg` |
| **Wide Panorama Stitcher** | `Z:\lens\Scripts\python.exe main.py --stitch-pano pano_1.jpg pano_2.jpg pano_3.jpg` |

---

## Pro Dump NLE Keyboard Shortcuts (`--dump-editor`)

* **`Space`:** Play / Pause video
* **`I` / `O`:** Mark Segment In / Out timestamps
* **`J` / `L`:** Jump backward / forward 2 seconds
* **`S`:** Export queued video cuts or Keep & Grade active photo
* **`X`:** Move current file to Recycle Bin
* **`Up` / `Down` Arrows:** Previous / Next file in dump
* **`1`–`5`:** Assign 1★ to 5★ rating (saved to `.z0s0.json` sidecar)
* **`6`–`9`:** Assign Color Label (`6` Red, `7` Yellow, `8` Green, `9` Blue)
* **`Z`:** Toggle `100%` Focus Loupe zoom
* **`Ctrl+Z` / `Ctrl+Y`:** Undo / Redo color grade change
* **`Ctrl+Shift+C` / `Ctrl+Shift+V`:** Copy / Paste color grade (batch-applies if multiple files are checked)

---

## Running Tests

```powershell
cd C:\L3N5_z0s0
Z:\lens\Scripts\pytest.exe -v
```
