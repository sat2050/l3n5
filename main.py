import argparse
import multiprocessing
import os
import shutil
import webbrowser
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Tuple
import cv2
import numpy as np
from models import PipelineSettings, ClipJob, CatalogRecord
from services.config_service import ConfigService
from services.logging_service import LoggingService
from services.hardware_service import HardwareService
from services.preflight_service import PreflightService
from services.detection_service import DetectionService
from services.marine_trainer_service import MarineTrainerService
from services.taxonomy_service import TaxonomyService
from services.photo_service import PhotoService
from services.media_service import MediaService
from services.color_service import ColorService
from services.tracking_service import TrackingService
from services.lens_service import LensService
from services.eye_enhance_service import EyeEnhanceService
from services.face_service import FaceService
from services.metadata_service import MetadataService
from services.catalog_service import CatalogService
from services.cleanup_service import CleanupService
from services.studio_ui_service import StudioUIService
from services.dump_editor_service import DumpEditorService

def _apply_magenta_tint(frame: np.ndarray, tint: int) -> np.ndarray:
    if tint <= 0:
        return frame
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    a = np.clip(a.astype(np.int16) + int(tint), 0, 255).astype(np.uint8)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)

def _worker(
    job: ClipJob,
    settings: PipelineSettings,
    log_queue: multiprocessing.Queue
) -> Tuple[str, str, CatalogRecord]:
    LoggingService.configure_worker_logger(log_queue)
    logger = LoggingService.get_logger("VideoWorker")
    res = settings.target_resolution

    media = MediaService(
        settings.output_dir, res, settings.fps,
        settings.ffmpeg_encoder, settings.denoise_audio
    )
    raw_cut = media.trim_lossless(job.source_file, job.start_time, job.end_time, job.id)
    final_out = os.path.join(settings.output_dir, f"{job.id}_final.mp4")
    thumb_out = os.path.join(settings.output_dir, f"{job.id}_thumb.jpg")

    is_pure_passthrough = (
        settings.bypass_tracking
        and settings.color_mode == "raw"
        and not settings.enable_lens_correction
        and not settings.enable_eye_enhancement
        and not settings.vertical_reel
    )
    if is_pure_passthrough and os.path.exists(raw_cut):
        shutil.move(raw_cut, final_out)
        cap = cv2.VideoCapture(final_out)
        fps = cap.get(cv2.CAP_PROP_FPS) or settings.fps
        total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, total_f // 2))
        ret, mid_frm = cap.read()
        people_found = []
        if ret:
            cv2.imwrite(thumb_out, mid_frm, [cv2.IMWRITE_JPEG_QUALITY, 92])
            if settings.enable_face_recognition and job.detected_label in ("diver", "human", "scuba_diver"):
                people_found = FaceService(settings.db_path).identify_or_auto_enroll(mid_frm, job.source_file)
        cap.release()
        meta = MetadataService.extract_video_metadata(job.source_file)
        site = settings.dive_site if settings.dive_site != "Unknown Location" else (MetadataService.resolve_place_from_gps(meta.gps_coords) or settings.dive_site)
        rec = CatalogRecord(
            clip_id=job.id, file_path=final_out, thumbnail_path=thumb_out, source_file=job.source_file,
            dive_site=site, detected_label=job.detected_label, duration_sec=round(total_f / max(fps, 1.0), 2),
            resolution=f"{w}x{h}", is_vertical=False, red_boost=0.0, clahe_clip=0.0,
            file_size_mb=os.path.getsize(final_out) / (1024 * 1024), media_type="video",
            camera_model=meta.camera_model, gps_coords=meta.gps_coords, people=", ".join(people_found),
            capture_year=meta.capture_year, capture_date=meta.capture_date, fps=fps,
            tags=", ".join([job.detected_label, f"{w}x{h}", "lossless_cut"] + people_found)
        )
        logger.info(f"[{job.id}] Lossless fast-cut ({job.detected_label}) -> {final_out}")
        return job.id, final_out, rec

    color = ColorService() if settings.color_mode == "seathru" else None
    lens = LensService(settings.lens_correction if settings.enable_lens_correction else "none", settings.lens_k1)
    eye = EyeEnhanceService(settings.enable_eye_enhancement and settings.enhance_eyes, settings.eye_sharpen_strength)
    face = FaceService(settings.db_path) if (settings.enable_face_recognition and job.detected_label in ("diver", "human", "scuba_diver")) else None
    temp = raw_cut if settings.bypass_tracking else TrackingService.stabilize_clip_file(raw_cut, job.source_file)

    cap = cv2.VideoCapture(temp)
    fps = cap.get(cv2.CAP_PROP_FPS) or settings.fps
    in_sz = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cparams = color.resolve_parameters(cap, job.color) if color is not None else job.color
    tracker = None
    if not settings.bypass_tracking:
        ret_f1, f1 = cap.read()
        tracker = TrackingService(job.tracking, in_sz, res, settings.vertical_reel)
        if ret_f1:
            tracker.initialize(lens.undistort_frame(f1))
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    pipe = media.open_render_pipe(temp, final_out, fps)
    fc = 0
    people_found = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        rect = lens.undistort_frame(frame)
        if settings.color_mode == "seathru" and color is not None:
            graded = color.grade_frame(rect, cparams)
        elif settings.color_mode == "magenta":
            graded = _apply_magenta_tint(rect, settings.magenta_tint)
        else:
            graded = rect
        graded, _ = eye.enhance_subject_eye(graded, job.detected_label, tracker.current_bbox if tracker else job.tracking.initial_bbox)
        if tracker is not None:
            out_frame = tracker.process_frame(graded)
        else:
            out_frame = cv2.resize(graded, res, interpolation=cv2.INTER_LANCZOS4) if (graded.shape[1], graded.shape[0]) != res else graded

        if fc == max(0, total_f // 2):
            cv2.imwrite(thumb_out, out_frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
            people_found = face.identify_or_auto_enroll(out_frame, job.source_file) if face is not None else []

        pipe.stdin.write(out_frame.tobytes())
        fc += 1

    pipe.stdin.close()
    pipe.wait()
    cap.release()
    for f_tmp in {raw_cut, temp}:
        if os.path.exists(f_tmp):
            os.remove(f_tmp)

    meta = MetadataService.extract_video_metadata(job.source_file)
    site = settings.dive_site if settings.dive_site != "Unknown Location" else (MetadataService.resolve_place_from_gps(meta.gps_coords) or settings.dive_site)
    size_mb = os.path.getsize(final_out) / (1024 * 1024) if os.path.exists(final_out) else 0.0
    tags = [job.detected_label, f"{res[0]}x{res[1]}"] + ([f"magenta:{settings.magenta_tint}"] if settings.color_mode == "magenta" else [settings.color_mode]) + people_found
    rec = CatalogRecord(
        clip_id=job.id, file_path=final_out, thumbnail_path=thumb_out, source_file=job.source_file,
        dive_site=site, detected_label=job.detected_label, duration_sec=round(fc / fps, 2),
        resolution=f"{res[0]}x{res[1]}", is_vertical=settings.vertical_reel, red_boost=0.0, clahe_clip=0.0,
        file_size_mb=size_mb, media_type="video", camera_model=meta.camera_model, gps_coords=meta.gps_coords,
        people=", ".join(people_found), capture_year=meta.capture_year, capture_date=meta.capture_date,
        fps=fps, tags=", ".join(tags)
    )
    logger.info(f"[{job.id}] Rendered {fc} frames ({job.detected_label}) -> {final_out}")
    return job.id, final_out, rec

def main() -> None:
    p = argparse.ArgumentParser(description="L3N5_z0s0 Autonomous Media Studio")
    p.add_argument("--autonomous", action="store_true", help="Scan videos & photos -> extract quality clips -> catalog")
    p.add_argument("--train-marine", action="store_true", help="Fine-tune marine_yolov8s.pt on harvested dive footage")
    p.add_argument("--sync-taxonomy", action="store_true", help="Sync species taxonomy from WoRMS marine database into data/organisms_taxonomy.json")
    p.add_argument("--ui", action="store_true", help="Launch Catalog Studio Viewer, Tagger & Trimmer")
    p.add_argument("--dump-editor", action="store_true", help="Launch Raw Camera Dump NLE Triage & Multi-Cut Studio")
    p.add_argument("--analyze-dump", action="store_true", help="Analyze raw dump Hero Scores, BioCLIP species & generate JSON/HTML report")
    p.add_argument("--auto-trash-rejects", action="store_true", help="Move reject-tier blurry files to Recycle Bin during --analyze-dump")
    p.add_argument("--auto-keep-heroes", action="store_true", help="Auto-transform and catalog hero-tier photos during --analyze-dump")
    p.add_argument("--aspect", choices=["original", "16:9", "9:16", "4:5"], default="original", help="Smart saliency aspect crop")
    p.add_argument("--dehaze", type=float, default=0.0, help="Guided underwater dehaze strength (0.0 to 1.0)")
    p.add_argument("--denoise", type=float, default=0.0, help="Edge-aware bilateral denoise strength (0.0 to 1.0)")
    p.add_argument("--pop", type=float, default=0.0, help="Frequency-separation micro-texture strength (0.0 to 1.0)")
    p.add_argument("--clarity", type=float, default=0.0, help="Adobe midtone Clarity boost (-1.0 to 1.0)")
    p.add_argument("--lut", choices=["none", "uw_coral_pop", "teal_orange", "kodak_2383", "velvia_50", "bleach_bypass", "bw_silver"], default="none", help="3D Cinema LUT preset")
    p.add_argument("--modules", type=str, default="", help="Comma-separated transform modules to enable")
    p.add_argument("--gallery", action="store_true", help="Build and open static HTML gallery")
    p.add_argument("--trip-map", action="store_true", help="Generate and open interactive GPS Trip Map & Wildlife Checklist")
    p.add_argument("--build-story", action="store_true", help="Assemble catalog videos & Ken Burns photos into story_sequence.mp4")
    p.add_argument("--export-fcpxml", type=str, default="", help="Export catalog selects as FCPXML timeline for DaVinci Resolve / Premiere")
    p.add_argument("--trip-book", action="store_true", help="Build and open offline HTML5 Expedition Logbook")
    p.add_argument("--insights", action="store_true", help="Display Gear, Species, Location Analytics & On This Day memories")
    p.add_argument("--hdr-merge", nargs="+", default=[], help="Merge bracketed exposure photos into HDR master")
    p.add_argument("--focus-stack", nargs="+", default=[], help="Focus-stack macro burst photos into tack-sharp master")
    p.add_argument("--stitch-pano", nargs="+", default=[], help="Stitch overlapping sequence photos into wide panorama")
    p.add_argument("--lucky-stack", nargs="+", default=[], help="AutoStakkert Lucky-Imaging stack + RegiStax wavelet sharpen on burst photos or 4K video")
    p.add_argument("--astro-enhance", type=str, default="", help="Apply 150-600mm Wavelet + Deconvolution + Dispersion fix to a single Lunar/Planetary photo")
    p.add_argument("--search", type=str, help="Keyword search across catalog")
    p.add_argument("--semantic-search", type=str, help="Natural-language CLIP visual search (e.g. 'cuttlefish over coral')")
    p.add_argument("--beat-reel", action="store_true", help="Build a beat-synced highlight reel from catalog videos")
    p.add_argument("--photocat", action="store_true", help="Run PhotoCat duplicate burst & clutter cleaner on --dir")
    p.add_argument("--organize-photos", type=str, default="", help="Sort & EXIF-rename photos from --dir into YYYY/YYYY-MM_Site folders at destination")
    p.add_argument("--max-dim", type=int, default=0, help="Max pixel dimension when batch-resizing photos with --organize-photos")
    p.add_argument("--enroll-face", nargs="+", help="Enroll face: --enroll-face Name ImagePath [era/angle]")
    p.add_argument("--rename-person", nargs=2, help="Rename auto-enrolled person: --rename-person Person_01 Rohan")
    p.add_argument("--list-faces", action="store_true", help="List all enrolled & auto-detected people")
    p.add_argument("--dir", default=".", help="Root media directory (supports nested folders)")
    p.add_argument("--config-dir", default="./config", help="JSON config folder")
    p.add_argument("--site", type=str, help="Location / dive site name")
    p.add_argument("--year", type=int, help="Override capture year (e.g., 1984)")
    p.add_argument("--scanned-prints", action="store_true", help="Restore & preserve vintage scanned paper prints")
    p.add_argument("--magenta-tint", type=int, help="Override LAB magenta tint (e.g., 8)")
    p.add_argument("--lens-align", choices=["none", "gopro_wide", "gopro_superview", "canon_ultrawide"])
    p.add_argument("--vertical", action="store_true", help="9:16 vertical reel output")
    p.add_argument("--music", type=str, help="Background MP3/WAV track for highlight reel")
    p.add_argument("--purge-raw", action="store_true", help="Move empty/blurry/processed originals to Recycle Bin")
    p.add_argument("--dry-run", action="store_true", help="Preview actions & generate rejected_preview.html")
    args = p.parse_args()

    settings, ai_cfg, _ = ConfigService(args.config_dir).load_all()
    if args.site:
        settings.dive_site = args.site
    if args.year:
        settings.override_year = args.year
    if args.scanned_prints:
        settings.scanned_prints = True
    if args.magenta_tint is not None:
        settings.color_mode = "magenta" if args.magenta_tint > 0 else "raw"
        settings.magenta_tint = max(0, args.magenta_tint)
    if args.vertical:
        settings.vertical_reel = True
    if args.lens_align:
        settings.enable_lens_correction = (args.lens_align != "none")
        settings.lens_correction = args.lens_align
    if args.music:
        settings.music_track = args.music

    log_q = LoggingService.setup_main_logger(settings.log_dir)
    try:
        if args.enroll_face:
            angle = args.enroll_face[2] if len(args.enroll_face) >= 3 else "front"
            FaceService(settings.db_path).enroll_person(args.enroll_face[0], args.enroll_face[1], angle)
            return

        if args.rename_person:
            FaceService(settings.db_path).rename_person(args.rename_person[0], args.rename_person[1])
            return

        if args.list_faces:
            for person in FaceService(settings.db_path).list_enrolled_people():
                print(f"{person['person_name']} | angles={person['angle_count']} ({person['angles']})")
            return

        if args.semantic_search:
            hits = SemanticSearchService(settings.db_path).search_by_text(args.semantic_search)
            print(f"Semantic matches for '{args.semantic_search}':")
            for h in hits[:15]:
                print(f"  [score={h['semantic_score']:.3f}] {h['clip_id']} | {h['detected_label']} | {h['dive_site']}")
            return

        if args.photocat:
            pc = PhotoCatService(args.dir)
            rep = pc.analyze_clutter_and_duplicates()
            print(f"PhotoCat Scan ({rep['folder']}): {rep['total_photos']} photos | {len(rep['similar_groups'])} burst/dup groups | {len(rep['junk_files'])} junk/blurry | Reclaimable: {rep['reclaimable_mb']} MB")

        if args.auto_trash_rejects:
            bad = [d["path"] for g in rep["similar_groups"] for d in g["duplicates"]] + [j["path"] for j in rep["junk_files"]]
            res = pc.clean_duplicates_and_junk(bad)
            print(f"Cleaned {res['trashed']} files -> Freed {res['freed_mb']} MB!")
            return

        if args.organize_photos:
            res = PhotoCatService(args.dir).organize_and_batch_rename(args.dir, args.organize_photos, settings.dive_site, args.max_dim)
            print(f"Organized & EXIF-renamed {res['organized']} photos into {res['dest_root']}")
            return

        if args.beat_reel:
            vids = [r["file_path"] for r in CatalogService(settings.db_path).search() if r["media_type"] == "video"]
            out = MediaService(settings.output_dir, settings.target_resolution, settings.fps, settings.ffmpeg_encoder).build_beat_synced_reel(vids, "beat_synced_reel.mp4", settings.music_track, settings.music_volume)
            print(f"Created beat-synced highlight reel -> {out}")
            return

        if args.search is not None:
            hits = CatalogService(settings.db_path).search(query=args.search if args.search.strip() else None)
            print(f"Found {len(hits)} catalog item(s):")
            for h in hits:
                print(f"  [{h['clip_id']}] {h['media_type'].upper()} | Species: {h['detected_label']} | Site: {h['dive_site']} ({h['capture_year']}) | Tags: {h['tags']}")
            return

        if args.dump_editor:
            DumpEditorService(args.dir, settings.output_dir, settings.db_path, settings.dive_site).serve()
            return

        if args.ui:
            StudioUIService(settings.db_path, settings.output_dir).serve()
            return

        if args.build_story:
            from services.timeline_service import TimelineService
            rows = CatalogService(settings.db_path).search()
            seq_items = [{"path": r["file_path"], "type": r["media_type"], "label": r["detected_label"], "site": r["dive_site"]} for r in rows[:20]]
            out_s = TimelineService(settings.output_dir).assemble_story_sequence(seq_items)
            print(f"Built multi-clip story sequence -> {out_s}")
            return

        if args.trip_book:
            from exporters.trip_book import ExpeditionLogbookExporter
            book = ExpeditionLogbookExporter(settings.db_path, settings.output_dir).build_logbook()
            print(f"Built Offline Expedition Logbook -> {book}")
            webbrowser.open(Path(book).as_uri())
            return

        if args.insights:
            from services.analytics_service import AnalyticsService
            ins = AnalyticsService(settings.db_path).generate_insights()
            print(f"\n=== L3N5_z0s0 Studio Insights ({ins['total_assets']} Assets | {ins['total_catalog_mb']} MB) ===")
            print(f"Top Species: {ins['top_species']}")
            print(f"Top Locations: {ins['top_sites']}")
            print(f"Top Cameras: {ins['top_cameras']}")
            print(f"On This Day Memories: {len(ins['on_this_day'])}")
            return

        if args.astro_enhance or args.lucky_stack:
            from transforms.astrophotography import AstrophotographyEngine
            os.makedirs(settings.output_dir, exist_ok=True)
            def _load_any_astro_img(p_file: str):
                if not os.path.exists(p_file):
                    print(f"File not found: {p_file}")
                    return None
                im_bgr = cv2.imread(p_file)
                if im_bgr is not None:
                    return im_bgr
                jpg = DumpEditorService._decode_photo_preview_jpeg(p_file)
                return cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR) if jpg else None
            if args.astro_enhance:
                im = _load_any_astro_img(args.astro_enhance)
                res = AstrophotographyEngine.enhance_lunar_or_planet(im, wavelet_strength=0.7, deconv_iters=6, mineral_color=0.45)
                out = os.path.join(settings.output_dir, "astro_enhanced_master.jpg")
            else:
                frames = []
                for p_in in args.lucky_stack:
                    if p_in.lower().endswith((".mp4", ".mov")):
                        cap = cv2.VideoCapture(p_in)
                        while len(frames) < 120:
                            ok, f_im = cap.read()
                            if not ok:
                                break
                            frames.append(f_im)
                        cap.release()
                    else:
                        frames.append(cv2.imread(p_in))
                res = AstrophotographyEngine.lucky_imaging_stack(frames, keep_top_pct=0.25)
                out = os.path.join(settings.output_dir, "astro_lucky_stack_master.jpg")
            if res is not None:
                cv2.imwrite(out, res, [cv2.IMWRITE_JPEG_QUALITY, 96])                    
                print(f"Saved Astrophotography Master -> {out}")
                return

        if args.hdr_merge or args.focus_stack or args.stitch_pano:
            from transforms.computational_photo import ComputationalPhotoEngine
            os.makedirs(settings.output_dir, exist_ok=True)
            if args.hdr_merge:
                res = ComputationalPhotoEngine.merge_bracketed_hdr([cv2.imread(p) for p in args.hdr_merge])
                out = os.path.join(settings.output_dir, "hdr_merged_master.jpg")
            elif args.focus_stack:
                res = ComputationalPhotoEngine.macro_focus_stack([cv2.imread(p) for p in args.focus_stack])
                out = os.path.join(settings.output_dir, "focus_stacked_macro.jpg")
            else:
                res = ComputationalPhotoEngine.stitch_panorama([cv2.imread(p) for p in args.stitch_pano])
                out = os.path.join(settings.output_dir, "stitched_panorama.jpg")
            if res is not None:
                cv2.imwrite(out, res, [cv2.IMWRITE_JPEG_QUALITY, 95])
                print(f"Saved computational master -> {out}")
            return

        if args.export_fcpxml:
            from exporters.delivery_profiles import DeliveryExporter
            rows = CatalogService(settings.db_path).search()
            xml_out = DeliveryExporter.export_fcpxml_timeline(rows, args.export_fcpxml)
            print(f"Exported NLE FCPXML timeline -> {xml_out}")
            return

        if args.trip_map:
            map_html = WatchService(".", settings, ai_cfg).export_trip_map_and_checklist()
            webbrowser.open(Path(map_html).as_uri())
            return

        if args.gallery:
            out_html = CatalogService(settings.db_path).export_html_gallery()
            webbrowser.open(Path(out_html).as_uri())
            return

        if args.sync_taxonomy:
            added = TaxonomyService().sync_from_worms_api()
            print(f"Synced {added} species into data/organisms_taxonomy.json")
            return

        if args.train_marine:
            det_cfg = ai_cfg.get("detection", {})
            al_cfg = ai_cfg.get("active_learning", {})
            trainer = MarineTrainerService(
                dataset_dir=al_cfg.get("dataset_dir", "./marine_dataset"),
                specialist_weights=det_cfg.get("marine_yolo_model", "marine_yolov8s.pt"),
                base_weights=det_cfg.get("general_yolo_model", "yolov8s.pt"),
                class_names=det_cfg.get("marine_prompts")
            )
            trainer.train_and_promote(epochs=al_cfg.get("train_epochs", 25), imgsz=al_cfg.get("imgsz", 640))
            return

        if args.autonomous:
            gt, gm, ram = HardwareService.detect_system_specs()
            settings.gpu_type, settings.gpu_model, settings.ram_gb = gt, gm, ram

            det_cfg = ai_cfg.get("detection", {})
            al_cfg = ai_cfg.get("active_learning", {})
            det = DetectionService(
                model_path=det_cfg.get("yolo_world_model", "yolov8s-worldv2.pt"),
                conf_threshold=det_cfg.get("confidence_threshold", 0.22),
                sample_fps=det_cfg.get("video_sample_fps", 3.0),
                custom_prompts=det_cfg.get("marine_prompts"),
                specialist_model_path=det_cfg.get("marine_yolo_model", "marine_yolov8s.pt"),
                dataset_dir=al_cfg.get("dataset_dir", "./marine_dataset"),
                harvest_samples=al_cfg.get("enabled", True),
                pseudo_label_conf=al_cfg.get("pseudo_label_conf", 0.72)
            )
            jobs, empty_vids = det.scan_directory(
                args.dir,
                det_cfg.get("min_clip_sec", 2.5),
                det_cfg.get("merge_gap_sec", 2.5),
                det_cfg.get("pad_sec", 1.5)
            )

            pq_cfg = ai_cfg.get("photo_quality", {})
            photo_svc = PhotoService(
                settings.output_dir,
                settings.dive_site,
                settings.db_path,
                det_cfg.get("general_yolo_model", "yolov8s.pt"),
                det_cfg.get("marine_yolo_model"),
                pq_cfg.get("global_blur_threshold", 110.0),
                pq_cfg.get("subject_blur_threshold", 85.0),
                settings.lens_correction if settings.enable_lens_correction else "none",
                color_mode=settings.color_mode,
                magenta_tint=settings.magenta_tint,
                enable_face=settings.enable_face_recognition,
                enable_eye=settings.enable_eye_enhancement
            )
            p_recs, _, purge_photos = photo_svc.scan_and_process_directory(
                args.dir,
                pq_cfg.get("deduplicate_bursts", True),
                pq_cfg.get("burst_hamming_threshold", 8),
                scanned_prints=settings.scanned_prints,
                override_year=settings.override_year
            )

            cat = CatalogService(settings.db_path)
            for pr in p_recs:
                cat.upsert_clip(pr)

            if jobs and (settings.bypass_preflight or PreflightService.validate_environment([j.source_file for j in jobs], settings.output_dir)):
                workers, _ = settings.get_safe_worker_count()
                ctx = multiprocessing.get_context("spawn")
                out_map = {}
                pending = []

                for j in jobs:
                    fout = os.path.join(settings.output_dir, f"{j.id}_final.mp4")
                    if settings.resume and CleanupService._is_valid_video(fout):
                        out_map[j.id] = fout
                    else:
                        pending.append(j)

                if pending:
                    with ProcessPoolExecutor(max_workers=min(workers, len(pending)), mp_context=ctx) as ex:
                        futs = {ex.submit(_worker, j, settings, log_q): j for j in pending}
                        for f in as_completed(futs):
                            jid, opath, rec = f.result()
                            out_map[jid] = opath
                            if opath:
                                cat.upsert_clip(rec)

                if settings.merge_highlight_reel:
                    MediaService(
                        settings.output_dir, settings.target_resolution,
                        settings.fps, settings.ffmpeg_encoder
                    ).build_smart_highlight_reel(
                        [out_map.get(j.id, "") for j in jobs],
                        settings.highlight_filename,
                        settings.reel_clip_sec,
                        settings.transition_type,
                        settings.transition_sec,
                        settings.music_track,
                        settings.music_volume
                    )

            if args.purge_raw or args.dry_run:
                cleaner = CleanupService(settings.output_dir, settings.use_recycle_bin)
                if args.dry_run:
                    cleaner.build_rejected_preview_html(empty_vids + purge_photos)
                cleaner.purge_unwanted_and_processed_raw(jobs, empty_vids, args.dry_run)
                cleaner.purge_raw_photos(p_recs, purge_photos, args.dry_run)
    finally:
        LoggingService.shutdown()

if __name__ == "__main__":
    main()
