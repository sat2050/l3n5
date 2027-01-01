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

def test_external_taxonomy_database():
    from services.taxonomy_service import TaxonomyService
    ts = TaxonomyService("./data/organisms_taxonomy.json")
    assert "jellyfish" in ts.taxonomy
    assert any("Box jellyfish" in s for s in ts.taxonomy["jellyfish"])
    assert "bird" in ts.taxonomy

def test_perceptual_transform_service():
    from services.transform_service import TransformService
    img = np.full((360, 640, 3), (140, 120, 40), dtype=np.uint8)
    cv2.circle(img, (213, 120), 40, (240, 230, 220), -1)
    scores = TransformService.score_perceptual_hero_quality(img, focal_xy=(0.33, 0.33))
    assert "hero_score" in scores
    cropped = TransformService.smart_aspect_crop(img, aspect="9:16", focal_xy=(0.33, 0.33))
    assert cropped.shape[0] == 360 and cropped.shape[1] == 202
    graded = TransformService.guided_dehaze_and_grade(img, dehaze_strength=0.5, magenta_tint=6, denoise_strength=0.4, micro_contrast=0.5)
    assert graded.shape == img.shape

def test_dump_analysis_report_generation(tmp_path):
    from services.dump_editor_service import DumpEditorService
    pic = tmp_path / "hero_bird.jpg"
    img = np.full((360, 640, 3), (120, 140, 110), dtype=np.uint8)
    cv2.circle(img, (213, 120), 45, (240, 240, 240), -1)
    cv2.imwrite(str(pic), img)

    ed = DumpEditorService(dump_dir=str(tmp_path), output_dir=str(tmp_path / "out"), db_path=str(tmp_path / "rep.db"))
    rep = ed.generate_dump_report(folder=str(tmp_path), site="BetaSite")
    assert rep["total_files"] == 1
    assert os.path.exists(rep["json_report"])
    assert os.path.exists(rep["html_report"])

def test_travel_watcher_burst_and_trip_map(tmp_path):
    from services.watch_service import WatchService
    sync_dir = tmp_path / "CloudSync" / "Andaman_Day1"
    sync_dir.mkdir(parents=True)

    # Create 2 identical burst photos -> watcher should keep 1 and deduplicate the 2nd
    img = np.full((360, 640, 3), (120, 140, 110), dtype=np.uint8)
    cv2.circle(img, (213, 120), 45, (240, 240, 240), -1)
    p1, p2 = sync_dir / "BURST_01.JPG", sync_dir / "BURST_02.JPG"
    cv2.imwrite(str(p1), img)
    cv2.imwrite(str(p2), img)

    settings = PipelineSettings(output_dir=str(tmp_path / "out"), db_path=str(tmp_path / "t.db"))
    watcher = WatchService(
        watch_dir=str(tmp_path / "CloudSync"), settings=settings, ai_cfg={},
        settle_sec=0, free_cloud_space=True, build_daily_reel=False
    )
    stats = watcher.scan_once()
    assert stats["photos"] == 2
    assert stats["heroes"] == 1
    assert not p1.exists() and not p2.exists()
    assert os.path.exists(str(tmp_path / "out" / "trip_map.html"))

def test_cinema_math_models():
    from services.transform_service import TransformService
    img = np.full((180, 320, 3), (110, 140, 80), dtype=np.uint8)
    cv2.rectangle(img, (80, 50), (200, 140), (220, 180, 90), -1)

    wb = TransformService.bradford_white_balance(img, temp_shift=0.3, tint_shift=0.4)
    cdl = TransformService.asc_cdl_grade(wb, slope=(1.05, 1.0, 0.95), power=(0.95, 1.0, 1.02), saturation=1.15)
    aces = TransformService.aces_filmic_tonemap(cdl, exposure_ev=0.1)
    freq = TransformService.frequency_separation_detail(aces, texture_gain=1.3)
    clar = TransformService.adobe_clarity_midtone_contrast(freq, clarity=0.4)
    fft_clean = TransformService.fft_periodic_band_filter(clar)
    dx, dy = TransformService.phase_correlation_shift(img, img)

    assert fft_clean.shape == img.shape
    assert abs(dx) < 0.01 and abs(dy) < 0.01

def test_semantic_search_and_bokeh(tmp_path):
    from services.semantic_search_service import SemanticSearchService
    from services.transform_service import TransformService
    from services.media_service import MediaService

    db = str(tmp_path / "sem.db")
    pic = tmp_path / "reef_cuttle.jpg"
    img = np.full((180, 320, 3), (40, 120, 160), dtype=np.uint8)
    cv2.circle(img, (160, 90), 35, (230, 210, 180), -1)
    cv2.imwrite(str(pic), img)

    bokeh_img = TransformService.simulated_subject_bokeh(img, bokeh_strength=0.6, focal_xy=(0.5, 0.5))
    split_img = TransformService.build_before_after_split_card(img, bokeh_img, "BOKEH")
    assert split_img.shape == img.shape

    cat = CatalogService(db)
    cat.upsert_clip(CatalogRecord("C_SEM_1", str(pic), str(pic), str(pic), "Andaman", "cuttlefish", 0.0, "320x180", False, 0.0, 0.0, 1.0, media_type="photo"))
    sem = SemanticSearchService(db)
    hits = sem.search_by_text("cuttlefish")
    assert len(hits) == 1 and hits[0]["clip_id"] == "C_SEM_1"

    beats = MediaService.detect_audio_beat_intervals("", 3, fallback_sec=2.5)
    assert beats == [2.5, 2.5, 2.5]

def test_full_pro_color_grading_suite():
    from services.transform_service import TransformService
    img = np.full((180, 320, 3), (90, 130, 70), dtype=np.uint8)
    cv2.circle(img, (160, 90), 40, (220, 190, 140), -1)

    for preset in ("none", "uw_coral_pop", "teal_orange", "kodak_2383", "velvia_50", "bleach_bypass", "bw_silver"):
        out = TransformService.full_color_grade(
            img, exposure=0.2, contrast=0.2, highlights=-0.2, shadows=0.3,
            temp=0.2, tint=0.3, vibrance=0.3, saturation=0.1,
            clarity=0.3, dehaze=0.3, denoise=0.2, bokeh=0.3,
            vignette=0.3, lut_preset=preset, focal_xy=(0.5, 0.5)
        )
        assert out.shape == img.shape

def test_modular_transform_pipeline_and_web_assets():
    from transforms.registry import TransformPipeline
    pipe = TransformPipeline(enabled_modules=["white_balance", "lut", "vignette"])
    img = np.full((120, 160, 3), (100, 130, 80), dtype=np.uint8)
    out = pipe.run(img, {"temp": 0.2, "tint": 0.3, "lut": "uw_coral_pop", "vignette": 0.2})
    assert out.shape == img.shape
    assert os.path.exists("web/dump_studio.html") and os.path.exists("web/dump_studio.css") and os.path.exists("web/dump_studio.js")

def test_photocat_duplicate_cleaner_and_organizer(tmp_path):
    from services.photocat_service import PhotoCatService
    src = tmp_path / "raw_cam"
    src.mkdir()
    img = np.full((240, 320, 3), (90, 140, 110), dtype=np.uint8)
    cv2.circle(img, (160, 120), 40, (240, 230, 210), -1)
    p1, p2 = src / "DSC001.JPG", src / "DSC002.JPG"
    cv2.imwrite(str(p1), img)
    cv2.imwrite(str(p2), img)

    pc = PhotoCatService(str(src))
    rep = pc.analyze_clutter_and_duplicates()
    assert rep["total_photos"] == 2
    assert len(rep["similar_groups"]) == 1

    org = pc.organize_and_batch_rename(str(src), str(tmp_path / "sorted"), site_tag="Andaman", max_dim=160)
    assert org["organized"] == 2

def test_sidecars_and_hsl_curves(tmp_path):
    from services.sidecar_service import SidecarService
    from transforms.hsl_curves import HSLCurvesEngine

    media_f = tmp_path / "GX01001.MP4"
    media_f.write_bytes(b"dummy")
    saved = SidecarService.save(str(media_f), {"rating": 5, "color_label": "red", "grade": {"exposure": 0.3}})
    assert saved["rating"] == 5 and saved["color_label"] == "red"
    reloaded = SidecarService.load(str(media_f))
    assert reloaded["grade"]["exposure"] == 0.3

    img = np.full((120, 160, 3), (180, 90, 40), dtype=np.uint8)
    hsl_out = HSLCurvesEngine.apply_8channel_hsl(img, {"blue": (0.1, 0.4, 0.1), "orange": (0.0, 0.3, 0.0)})
    lgg_out = HSLCurvesEngine.apply_lift_gamma_gain(hsl_out, lift=0.05, gamma=0.1, gain=0.1)
    assert lgg_out.shape == img.shape

def test_phase2_optics_reframe_timeline_and_fcpxml(tmp_path):
    from transforms.auto_reframe import AutoReframeAndMaskEngine
    from transforms.lens_optics import LensOpticsEngine
    from services.timeline_service import TimelineService
    from exporters.delivery_profiles import DeliveryExporter

    img = np.full((180, 320, 3), (80, 120, 150), dtype=np.uint8)
    cv2.circle(img, (160, 90), 30, (240, 220, 190), -1)

    boxes = AutoReframeAndMaskEngine.compute_smoothed_reframe_boxes([img, img], target_aspect=9.0 / 16.0)
    assert len(boxes) == 2 and boxes[0][2] < 320

    grad = AutoReframeAndMaskEngine.graduated_sky_surface_filter(img, top_ev_drop=0.4)
    healed = AutoReframeAndMaskEngine.heal_backscatter_spots(grad)
    dew = LensOpticsEngine.fisheye_dewarp(healed, strength=0.4)
    ca = LensOpticsEngine.remove_chromatic_aberration(dew, shift_px=1.0)
    assert ca.shape == img.shape

    pic = tmp_path / "kb_test.jpg"
    cv2.imwrite(str(pic), ca)
    tl = TimelineService(output_dir=str(tmp_path / "out"), fps=10.0, width=320, height=180)
    kb_mp4 = str(tmp_path / "out" / "kb.mp4")
    assert tl.render_photo_ken_burns_clip(str(pic), kb_mp4, duration_sec=0.5, title="cuttlefish", subtitle="Andaman")

    xml_file = DeliveryExporter.export_fcpxml_timeline([{"clip_id": "C1", "file_path": kb_mp4, "duration_sec": 1.5}], str(tmp_path / "out" / "edit.fcpxml"))
    assert os.path.exists(xml_file)

def test_phase3_computational_logbook_and_analytics(tmp_path):
    from transforms.computational_photo import ComputationalPhotoEngine
    from exporters.trip_book import ExpeditionLogbookExporter
    from services.analytics_service import AnalyticsService

    im1 = np.full((120, 160, 3), (60, 100, 140), dtype=np.uint8)
    im2 = np.full((120, 160, 3), (120, 180, 220), dtype=np.uint8)
    cv2.circle(im1, (80, 60), 25, (255, 255, 255), -1)

    hdr = ComputationalPhotoEngine.merge_bracketed_hdr([im1, im2])
    fstack = ComputationalPhotoEngine.macro_focus_stack([im1, im2])
    assert hdr is not None and hdr.shape == im1.shape
    assert fstack is not None and fstack.shape == im1.shape

    db = str(tmp_path / "p3.db")
    p = tmp_path / "manta.jpg"
    cv2.imwrite(str(p), hdr)
    cat = CatalogService(db)
    cat.upsert_clip(CatalogRecord("MANTA_1", str(p), str(p), str(p), "Raja Ampat", "manta_ray", 0.0, "160x120", False, 0.0, 0.0, 2.5, media_type="photo", camera_model="Canon R5 Mark II", capture_date="2026-01-01"))

    book_html = ExpeditionLogbookExporter(db, str(tmp_path / "out")).build_logbook()
    assert os.path.exists(book_html)

    ins = AnalyticsService(db).generate_insights(today_mm_dd="01-01")
    assert ins["total_assets"] == 1
    assert len(ins["on_this_day"]) == 1

def test_astrophotography_wavelets_and_lucky_stack():
    from transforms.astrophotography import AstrophotographyEngine
    sky = np.zeros((180, 240, 3), dtype=np.uint8)
    cv2.circle(sky, (120, 90), 42, (210, 205, 195), -1)
    cv2.circle(sky, (110, 82), 8, (140, 138, 130), -1)

    enhanced = AstrophotographyEngine.enhance_lunar_or_planet(sky, wavelet_strength=0.6, deconv_iters=3, mineral_color=0.4)
    stacked = AstrophotographyEngine.lucky_imaging_stack([sky, sky, sky], keep_top_pct=0.5)
    assert enhanced.shape == sky.shape
    assert stacked is not None and stacked.shape == sky.shape
