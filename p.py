import os, textwrap

# 1. Add None guard in transforms/astrophotography.py
astro_path = os.path.join("transforms", "astrophotography.py")
with open(astro_path, "r", encoding="utf-8") as f:
    atxt = f.read()

atxt = atxt.replace(
    "        b, g, r = cv2.split(bgr)",
    "        if bgr is None or bgr.size == 0:\n"
    "            raise ValueError('Could not decode image (check file path or RAW support).')\n"
    "        b, g, r = cv2.split(bgr)"
)
with open(astro_path, "w", encoding="utf-8", newline="\n") as f:
    f.write(atxt)

# 2. Update main.py to decode both RAW (.CR3/.DNG/etc.) and standard images for --astro-enhance & --lucky-stack
with open("main.py", "r", encoding="utf-8") as f:
    mtxt = f.read()

old_block = """            if args.astro_enhance or args.lucky_stack:
                import cv2
                from transforms.astrophotography import AstrophotographyEngine
                os.makedirs(settings.output_dir, exist_ok=True)
                if args.astro_enhance:
                    im = cv2.imread(args.astro_enhance)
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
                return"""

new_block = """            if args.astro_enhance or args.lucky_stack:
                import cv2
                import numpy as np
                from transforms.astrophotography import AstrophotographyEngine

                def _load_any_astro_img(p_file: str):
                    if not os.path.exists(p_file):
                        print(f"File not found: {p_file}")
                        return None
                    im_bgr = cv2.imread(p_file)
                    if im_bgr is not None:
                        return im_bgr
                    jpg = DumpEditorService._decode_photo_preview_jpeg(p_file)
                    return cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR) if jpg else None

                os.makedirs(settings.output_dir, exist_ok=True)
                if args.astro_enhance:
                    im = _load_any_astro_img(args.astro_enhance)
                    if im is None:
                        return
                    res = AstrophotographyEngine.enhance_lunar_or_planet(im, wavelet_strength=0.7, deconv_iters=6, mineral_color=0.45)
                    out = os.path.join(settings.output_dir, "astro_enhanced_master.jpg")
                else:
                    frames = []
                    for p_in in args.lucky_stack:
                        if p_in.lower().endswith((".mp4", ".mov", ".mkv")):
                            cap = cv2.VideoCapture(p_in)
                            while len(frames) < 120:
                                ok, f_im = cap.read()
                                if not ok:
                                    break
                                frames.append(f_im)
                            cap.release()
                        else:
                            im_f = _load_any_astro_img(p_in)
                            if im_f is not None:
                                frames.append(im_f)
                    res = AstrophotographyEngine.lucky_imaging_stack(frames, keep_top_pct=0.25)
                    out = os.path.join(settings.output_dir, "astro_lucky_stack_master.jpg")
                if res is not None:
                    cv2.imwrite(out, res, [cv2.IMWRITE_JPEG_QUALITY, 96])
                    print(f"Saved Astrophotography Master -> {out}")
                return"""

assert old_block in mtxt, "Could not locate astro block in main.py"
mtxt = mtxt.replace(old_block, new_block, 1)

with open("main.py", "w", encoding="utf-8", newline="\n") as f:
    f.write(mtxt)

print("Added RAW (.CR3/.DNG) + missing-file support to --astro-enhance and --lucky-stack!")

