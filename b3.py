import os
import textwrap

with open("main.py", "r", encoding="utf-8") as f:
    mtxt = f.read()

if "StudioUIService" not in mtxt:
    mtxt = mtxt.replace(
        "from services.catalog_service import CatalogService",
        "from services.catalog_service import CatalogService\nfrom services.studio_ui_service import StudioUIService"
    )
    mtxt = mtxt.replace(
        '    p.add_argument("--gallery", action="store_true", help="Build and open visual HTML gallery")',
        '    p.add_argument("--gallery", action="store_true", help="Build and open static HTML gallery")\n    p.add_argument("--ui", action="store_true", help="Launch interactive local Studio Viewer, Tagger & Trimmer")'
    )
    mtxt = mtxt.replace(
        "        if args.gallery:",
        "        if args.ui:\n            StudioUIService(settings.db_path, settings.output_dir).serve()\n            return\n\n        if args.gallery:"
    )
    with open("main.py", "w", encoding="utf-8", newline="\n") as f:
        f.write(mtxt)

test_path = os.path.join("tests", "test_z0s0_full.py")
with open(test_path, "r", encoding="utf-8") as f:
    ttxt = f.read()

if "test_studio_ui_metadata_update" not in ttxt:
    extra = textwrap.dedent("""\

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
    """)
    with open(test_path, "a", encoding="utf-8", newline="\n") as f:
        f.write(extra)

print("[4/4] Wired --ui into main.py and added unit test!")
