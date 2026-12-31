import os
import sys
import sqlite3
import cv2
import numpy as np
from unittest.mock import patch, MagicMock

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from models import PipelineSettings, ColorConfig, TrackingConfig, CatalogRecord
from services.config_service import ConfigService
from services.logging_service import LoggingService
from services.media_scanner import MediaScanner
from services.preflight_service import PreflightService
from services.color_service import ColorService
from services.lens_service import LensService
from services.eye_enhance_service import EyeEnhanceService
from services.tracking_service import TrackingService
from services.detection_service import DetectionService
from services.face_service import FaceService
from services.photo_service import PhotoService
from services.catalog_service import CatalogService
from services.cleanup_service import CleanupService

def test_config_and_rtx5070_16gb_limits():
    settings, ai_cfg, lens_cfg = ConfigService("./config").load_all()
    assert settings.ffmpeg_encoder == "hevc_nvenc"
    assert lens_cfg["active_profile"] == "none"
    assert ai_cfg["photo_quality"]["deduplicate_bursts"] is True
    w, _ = settings.get_safe_worker_count()
    assert w == 2

def test_manager_queue_logging_service(tmp_path):
    log_dir = str(tmp_path / "logs")
    q = LoggingService.setup_main_logger(log_dir=log_dir, log_filename="test_z0s0.log")
    try:
        assert q is not None
        LoggingService.get_logger("TestRunner").info("Cross-process queue logging active")
    finally:
        LoggingService.shutdown()
    assert os.path.exists(os.path.join(log_dir, "test_z0s0.log"))

def test_recursive_media_scanner(tmp_path):
    (tmp_path / "ROOT.MP4").write_bytes(b"v")
    sub = tmp_path / "DCIM" / "100EOSR5"
    sub.mkdir(parents=True)
    (sub / "IMG.CR3").write_bytes(b"p")
    out_dir = tmp_path / "processed"
    out_dir.mkdir()
    (out_dir / "SKIP.MP4").write_bytes(b"out")

    vids, pics = MediaScanner.find_media_recursive(str(tmp_path))
    assert len(vids) == 1
    assert len(pics) == 1

def test_preflight_disk_and_ffmpeg(tmp_path):
    sample = tmp_path / "in.mp4"
    sample.write_bytes(b"x" * 1024)
    with patch("shutil.which", return_value="/usr/bin/ffmpeg"):
        assert PreflightService.validate_environment([str(sample)], str(tmp_path / "out")) is True
    with patch("shutil.which", return_value=None):
        assert PreflightService.validate_environment([str(sample)], str(tmp_path / "out")) is False

@patch("services.detection_service.YOLO")
def test_cuttlefish_zebra_stripe_and_motion_detection(mock_yolo_cls):
    mock_model = MagicMock()
    res = MagicMock()
    res.boxes = []
    mock_model.predict.return_value = [res]
    mock_yolo_cls.return_value = mock_model

    det = DetectionService()
    f1 = np.full((360, 640, 3), (150, 105, 30), dtype=np.uint8)
    f2 = f1.copy()
    for idx, x in enumerate(range(120, 520, 16)):
        col = (245, 245, 245) if idx % 2 == 0 else (20, 20, 20)
        cv2.rectangle(f1, (x, 70), (x + 12, 290), col, -1)
        cv2.rectangle(f2, (x + 6, 75), (x + 18, 295), col, -1)

    prev_gray = cv2.cvtColor(cv2.resize(f1, (320, 180)), cv2.COLOR_BGR2GRAY)
    ok, bbox, label = det._detect_cryptic_reef_organism(f2, prev_gray)
    assert ok is True
    assert label == "cephalopod_or_cuttlefish"
    assert bbox[2] > 200

def test_color_lens_eye_and_vertical_tracking():
    img = np.full((360, 640, 3), (170, 110, 20), dtype=np.uint8)
    cv2.ellipse(img, (320, 180), (110, 75), 0, 0, 360, (30, 140, 220), -1)
    cv2.circle(img, (265, 155), 18, (40, 210, 240), -1)
    cv2.circle(img, (265, 155), 8, (15, 15, 15), -1)

    rect = LensService("gopro_wide").undistort_frame(img)
    assert rect.shape == img.shape

    graded = ColorService().grade_frame(rect, ColorConfig(auto_depth=False, red_boost=0.4))
    enh, ok = EyeEnhanceService().enhance_subject_eye(graded, "cephalopod_or_cuttlefish", (200, 90, 240, 180))
    assert ok is True

    tracker = TrackingService(
        TrackingConfig(True, (200, 90, 240, 180)),
        (640, 360), (1080, 1920), vertical_reel=True
    )
    tracker.initialize(enh)
    out = tracker.process_frame(enh)
    assert out.shape == (1920, 1080, 3)

@patch("services.photo_service.YOLO")
def test_scanned_prints_and_decade_override(mock_yolo_cls, tmp_path):
    scan = np.full((400, 600, 3), (140, 145, 150), dtype=np.uint8)
    for x in range(80, 520, 20):
        cv2.line(scan, (x, 60), (x, 340), (70, 75, 80), 3)
    scan = cv2.GaussianBlur(scan, (5, 5), 1.4)
    scan_path = str(tmp_path / "family_1984.jpg")
    cv2.imwrite(scan_path, scan)

    mock_model = MagicMock()
    res = MagicMock()
    box = MagicMock()
    box.cls = [0]
    box.conf = [0.89]
    box.xyxy = [[100, 60, 500, 340]]
    res.boxes = [box]
    mock_model.predict.return_value = [res]
    mock_yolo_cls.return_value = mock_model

    svc = PhotoService(
        output_dir=str(tmp_path / "out"),
        dive_site="Old Delhi",
        db_path=str(tmp_path / "archive.db")
    )
    records, kept, purge = svc.scan_and_process_directory(
        str(tmp_path),
        scanned_prints=True,
        override_year=1984
    )
    assert len(records) == 1
    assert len(purge) == 0
    assert scan_path in kept
    assert records[0].capture_year == 1984
    assert "decade:1980s" in records[0].tags
    assert "scanned_print" in records[0].tags

def test_cross_decade_face_cosine_and_rename(tmp_path):
    db = str(tmp_path / "faces.db")
    with patch("services.face_service.FaceAnalysis", None):
        fsvc = FaceService(db_path=db, model_dir=str(tmp_path / "mcache"), auto_enroll=False)
        emb_1985 = np.ones((1, 512), dtype=np.float32)
        emb_2025 = np.ones((1, 512), dtype=np.float32) * 0.98
        assert fsvc._cosine_sim(emb_1985, emb_2025) > 0.99

        with sqlite3.connect(db) as conn:
            conn.execute(
                "INSERT INTO known_faces (person_name, angle_tag, is_auto, embedding) VALUES ('Person_01', '1980s', 1, ?)",
                (emb_1985.tobytes(),)
            )
        assert fsvc.rename_person("Person_01", "Dad") == 1
        assert fsvc.list_enrolled_people()[0]["person_name"] == "Dad"

def test_catalog_search_and_rejected_preview(tmp_path):
    db = str(tmp_path / "z0s0.db")
    t = tmp_path / "t.jpg"
    v = tmp_path / "v.mp4"
    bad = tmp_path / "blurry.jpg"
    for f in [t, v, bad]:
        f.write_bytes(b"data")

    cat = CatalogService(db)
    cat.upsert_clip(CatalogRecord(
        "C1", str(v), str(t), "GX.MP4", "Gurugram", "cephalopod_or_cuttlefish",
        5.0, "1080x1920", True, 0.0, 1.5, 10.0,
        people="Rohan", capture_year=2026
    ))
    assert len(cat.search(query="Rohan 2026 Gurugram")) == 1

    gallery = cat.export_html_gallery(str(tmp_path / "gallery.html"))
    assert os.path.exists(gallery)

    rej_html = CleanupService(str(tmp_path)).build_rejected_preview_html(
        [str(bad)], str(tmp_path / "rejected.html")
    )
    assert os.path.exists(rej_html)

def test_seathru_linear_float32_and_16bit_raw():
    # Verify 16-bit linear Sea-thru restoration preserves dynamic range and boosts depleted red
    img16 = np.full((180, 320, 3), (42000, 34000, 8000), dtype=np.uint16)
    cs = ColorService(use_depth_anything=False)
    out16 = cs.grade_frame(img16, ColorConfig(auto_depth=False, red_boost=0.85))
    assert out16.dtype == np.uint16
    assert float(out16[:, :, 2].mean()) > float(img16[:, :, 2].mean())

def test_flatbed_album_multi_print_splitter():
    page = np.full((800, 1000, 3), 252, dtype=np.uint8)
    cv2.rectangle(page, (60, 60), (440, 360), (90, 110, 130), -1)
    cv2.rectangle(page, (520, 60), (920, 360), (110, 95, 85), -1)
    crops = PhotoService.split_album_page(page)
    assert len(crops) == 2

def test_marine_active_learning_and_trainer(tmp_path):
    from services.marine_trainer_service import MarineTrainerService
    ds = str(tmp_path / "marine_dataset")
    trainer = MarineTrainerService(dataset_dir=ds, specialist_weights=str(tmp_path / "marine.pt"))
    yaml_file = trainer.write_dataset_yaml()
    assert os.path.exists(yaml_file)
    assert "stonefish" in open(yaml_file, encoding="utf-8").read()
    assert "nudibranch" in open(yaml_file, encoding="utf-8").read()

def test_studio_ui_metadata_update(tmp_path):
    from services.studio_ui_service import StudioUIService
    db = str(tmp_path / "ui.db")
    t = tmp_path / "t.jpg"
    v = tmp_path / "v.mp4"
    t.write_bytes(b"img")
    v.write_bytes(b"vid")
    cat = CatalogService(db)
    cat.upsert_clip(CatalogRecord("CLIP_1", str(v), str(t), "src.mp4", "Reef", "fish", 4.0, "3840x2160", False, 0.0, 0.0, 5.0))
    ui = StudioUIService(db_path=db, output_dir=str(tmp_path))
    assert ui.update_metadata("CLIP_1", "mating_cuttlefish", "Andaman", "Rohan", "macro, hero_shot") is True
    hits = cat.search(query="mating_cuttlefish")
    assert len(hits) == 1
    assert "hero_shot" in hits[0]["tags"]

def test_dump_editor_list_files(tmp_path):
    from services.dump_editor_service import DumpEditorService
    (tmp_path / "GX01001.MP4").write_bytes(b"vid")
    (tmp_path / "IMG_001.JPG").write_bytes(b"pic")
    editor = DumpEditorService(dump_dir=str(tmp_path), output_dir=str(tmp_path / "out"), db_path=str(tmp_path / "d.db"))
    items = editor.list_dump_files()
    assert len(items) == 2
    assert items[0]["type"] == "video"
    assert items[1]["type"] == "photo"
