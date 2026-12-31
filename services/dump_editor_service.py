import json
import mimetypes
import os
import re
import shutil
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs
import cv2
from send2trash import send2trash
from models import CatalogRecord
from services.media_scanner import MediaScanner
from services.media_service import MediaService
from services.metadata_service import MetadataService
from services.catalog_service import CatalogService
from services.logging_service import LoggingService

class DumpEditorService:
    def __init__(
        self,
        dump_dir: str = ".",
        output_dir: str = "./processed",
        db_path: str = "./z0s0_catalog.db",
        default_site: str = "Unknown Location",
        port: int = 8766
    ):
        self.dump_dir = os.path.abspath(dump_dir)
        self.output_dir = output_dir
        self.db_path = db_path
        self.default_site = default_site
        self.port = port
        self.catalog = CatalogService(db_path)
        self.logger = LoggingService.get_logger("DumpEditorService")
        os.makedirs(self.output_dir, exist_ok=True)

    @staticmethod
    def _decode_photo_preview_jpeg(fp: str) -> bytes:
        ext = os.path.splitext(fp)[1].lower()
        try:
            if ext in (".cr3", ".cr2"):
                import rawpy
                with rawpy.imread(fp) as raw:
                    rgb = raw.postprocess(use_camera_wb=True, half_size=True, output_bps=8)
                bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            elif ext in (".hif", ".heif", ".heic"):
                import pillow_heif
                from PIL import Image
                import numpy as np
                pillow_heif.register_heif_opener()
                bgr = cv2.cvtColor(np.array(Image.open(fp).convert("RGB")), cv2.COLOR_RGB2BGR)
            else:
                bgr = cv2.imread(fp, cv2.IMREAD_COLOR)
            if bgr is not None:
                h, w = bgr.shape[:2]
                if w > 1920:
                    bgr = cv2.resize(bgr, (1920, int(h * 1920 / w)))
                ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
                if ok:
                    return buf.tobytes()
        except Exception:
            pass
        return b""

    @staticmethod
    def _fmt_ts(sec: float) -> str:
        hrs, rem = divmod(max(0.0, float(sec)), 3600)
        mins, secs = divmod(rem, 60)
        return f"{int(hrs):02d}:{int(mins):02d}:{secs:06.3f}"

    def list_dump_files(self, folder: str = "") -> list:
        target = os.path.abspath(folder) if folder.strip() else self.dump_dir
        if not os.path.exists(target):
            return []
        self.dump_dir = target
        vids, pics = MediaScanner.find_media_recursive(target)
        items = []
        for idx, vp in enumerate(vids):
            items.append({
                "index": idx,
                "path": os.path.abspath(vp),
                "name": os.path.basename(vp),
                "folder": os.path.basename(os.path.dirname(os.path.abspath(vp))),
                "type": "video",
                "size_mb": round(os.path.getsize(vp) / (1024 * 1024), 1)
            })
        offset = len(items)
        for idx, pp in enumerate(pics):
            items.append({
                "index": offset + idx,
                "path": os.path.abspath(pp),
                "name": os.path.basename(pp),
                "folder": os.path.basename(os.path.dirname(os.path.abspath(pp))),
                "type": "photo",
                "size_mb": round(os.path.getsize(pp) / (1024 * 1024), 1)
            })
        return items

    def export_segments(
        self,
        src_path: str,
        segments: list,
        site: str,
        people: str,
        tags: str
    ) -> dict:
        if not os.path.exists(src_path):
            return {"ok": False, "error": "Source file not found."}
        parent = os.path.basename(os.path.dirname(os.path.abspath(src_path)))
        stem = os.path.splitext(os.path.basename(src_path))[0]
        media = MediaService(self.output_dir)
        meta = MetadataService.extract_video_metadata(src_path)
        resolved_site = site.strip() or self.default_site
        created = []

        for idx, seg in enumerate(segments, 1):
            st = float(seg.get("start", 0.0))
            en = float(seg.get("end", 0.0))
            lbl = (seg.get("label") or "marine_life").strip().replace(" ", "_")
            if en - st < 0.4:
                continue
            cid = f"{parent}_{stem}_cut{idx:02d}_{int(st)}_{int(en)}"
            out_mp4 = os.path.join(self.output_dir, f"{cid}_final.mp4")
            out_thm = os.path.join(self.output_dir, f"{cid}_thumb.jpg")

            tmp = media.trim_lossless(src_path, self._fmt_ts(st), self._fmt_ts(en), cid)
            if not os.path.exists(tmp):
                continue
            shutil.move(tmp, out_mp4)

            cap = cv2.VideoCapture(out_mp4)
            fps = cap.get(cv2.CAP_PROP_FPS) or 60.0
            total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, total_f // 2))
            ret, frm = cap.read()
            if ret:
                cv2.imwrite(out_thm, frm, [cv2.IMWRITE_JPEG_QUALITY, 92])
            cap.release()

            all_tags = [lbl, f"{w}x{h}", "manual_cut"] + [t.strip() for t in tags.split(",") if t.strip()]
            rec = CatalogRecord(
                clip_id=cid, file_path=out_mp4, thumbnail_path=out_thm,
                source_file=src_path, dive_site=resolved_site, detected_label=lbl,
                duration_sec=round(en - st, 2), resolution=f"{w}x{h}", is_vertical=(h > w),
                red_boost=0.0, clahe_clip=0.0, file_size_mb=os.path.getsize(out_mp4) / (1024 * 1024),
                media_type="video", camera_model=meta.camera_model, gps_coords=meta.gps_coords,
                people=people.strip(), capture_year=meta.capture_year, capture_date=meta.capture_date,
                fps=fps, tags=", ".join(all_tags)
            )
            self.catalog.upsert_clip(rec)
            created.append(cid)

        return {"ok": True, "created": created}

    def keep_photo(self, src_path: str, label: str, site: str, people: str, tags: str) -> dict:
        if not os.path.exists(src_path):
            return {"ok": False, "error": "Photo not found."}
        parent = os.path.basename(os.path.dirname(os.path.abspath(src_path)))
        stem = os.path.splitext(os.path.basename(src_path))[0]
        lbl = (label or "wildlife").strip().replace(" ", "_")
        cid = f"{parent}_{stem}_keep"
        out_jpg = os.path.join(self.output_dir, f"{cid}_final.jpg")
        out_thm = os.path.join(self.output_dir, f"{cid}_thumb.jpg")
        shutil.copy2(src_path, out_jpg)
        img = cv2.imread(out_jpg)
        h, w = (img.shape[0], img.shape[1]) if img is not None else (0, 0)
        if img is not None:
            cv2.imwrite(out_thm, cv2.resize(img, (800, max(1, int(h * 800 / max(w, 1))))), [cv2.IMWRITE_JPEG_QUALITY, 90])
        meta = MetadataService.extract_photo_metadata(src_path)
        all_tags = [lbl, "manual_keep"] + [t.strip() for t in tags.split(",") if t.strip()]
        rec = CatalogRecord(
            clip_id=cid, file_path=out_jpg, thumbnail_path=out_thm, source_file=src_path,
            dive_site=site.strip() or self.default_site, detected_label=lbl, duration_sec=0.0,
            resolution=f"{w}x{h}", is_vertical=(h > w), red_boost=0.0, clahe_clip=0.0,
            file_size_mb=os.path.getsize(out_jpg) / (1024 * 1024), media_type="photo",
            camera_model=meta.camera_model, lens_model=meta.lens_model, people=people.strip(),
            capture_year=meta.capture_year, capture_date=meta.capture_date, tags=", ".join(all_tags)
        )
        self.catalog.upsert_clip(rec)
        return {"ok": True, "created": [cid]}

    def trash_raw_file(self, src_path: str) -> bool:
        if src_path and os.path.exists(src_path):
            send2trash(os.path.abspath(src_path))
            return True
        return False

    def _build_html(self) -> str:
        return """<!DOCTYPE html><html><head><meta charset="utf-8"><title>L3N5_z0s0 Raw Dump NLE Studio</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#050e13;color:#e2f1f8;font-family:system-ui,sans-serif;display:flex;height:100vh;overflow:hidden}
#side{width:330px;background:#091922;border-right:1px solid #1b4357;display:flex;flex-direction:column}
.bar{padding:10px;display:flex;gap:6px;border-bottom:1px solid #1b4357}
#list{flex:1;overflow-y:auto;padding:8px}
.rowItem{padding:8px 10px;border-radius:7px;cursor:pointer;margin-bottom:5px;background:#0e2633;border:1px solid transparent;display:flex;justify-content:space-between;align-items:center;font-size:0.82rem}
.rowItem.active{border-color:#38bdf8;background:#143b4f}
#work{flex:1;display:flex;flex-direction:column;padding:16px;gap:12px;overflow-y:auto}
#playerBox{background:#010508;border:1px solid #1b4357;border-radius:10px;display:flex;justify-content:center;align-items:center;height:52vh;position:relative}
video,img.view{max-width:100%;max-height:51vh}
.grid{background:#091922;border:1px solid #1b4357;border-radius:10px;padding:12px;display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:10px}
input{width:100%;padding:7px 9px;border-radius:6px;border:1px solid #1b4357;background:#050e13;color:#fff;font-size:0.85rem}
label{font-size:0.74rem;color:#7dd3fc;display:block;margin-bottom:3px}
button{padding:8px 12px;border-radius:7px;border:none;font-weight:600;cursor:pointer;background:#0284c7;color:#fff;font-size:0.82rem}
button.sec{background:#1e3a5f}button.ok{background:#047857}button.bad{background:#991b1b}
.segPill{background:#13384a;border:1px solid #38bdf8;padding:5px 10px;border-radius:16px;font-size:0.78rem;display:inline-flex;gap:8px;align-items:center;margin:3px}
</style></head><body>
<div id="side">
  <div class="bar"><input id="dirIn" type="text" placeholder="Folder path..."><button class="sec" onclick="scanDir()">Load</button></div>
  <div class="bar"><input id="flt" type="text" placeholder="Filter filename..." oninput="drawList()"></div>
  <div id="list"></div>
</div>
<div id="work">
  <div style="display:flex;justify-content:space-between;align-items:center">
    <strong id="hdr" style="color:#38bdf8">Loading dump...</strong>
    <span style="font-size:0.75rem;color:#94a3b8">Keys: [Space] Play • [I] In • [O] Out • [J/L] ±2s • [S] Save • [X] Trash • [↑/↓] Next</span>
  </div>
  <div id="playerBox"></div>
  <div id="vidTools" class="grid">
    <div><label>In (sec) [I]</label><input id="inPt" type="number" step="0.1" value="0"></div>
    <div><label>Out (sec) [O]</label><input id="outPt" type="number" step="0.1" value="4"></div>
    <div><label>Segment Species / Label</label><input id="segLbl" type="text" value="octopus" placeholder="octopus, cuttlefish..."></div>
    <div style="display:flex;align-items:flex-end;gap:6px"><button class="sec" onclick="addSeg()">+ Queue Cut</button><button class="ok" onclick="exportAll()">💾 Export Cuts [S]</button></div>
  </div>
  <div id="segQueue"></div>
  <div class="grid">
    <div><label>Dive Site / Location</label><input id="gSite" type="text"></div>
    <div><label>People</label><input id="gPeople" type="text"></div>
    <div><label>Extra Tags</label><input id="gTags" type="text" placeholder="hero, macro, 4k60"></div>
    <div style="display:flex;align-items:flex-end;gap:6px"><button id="keepPhotoBtn" class="ok" style="display:none" onclick="savePhoto()">💾 Keep Photo [S]</button><button class="bad" onclick="trashCur()">🗑️ Trash Raw [X]</button></div>
  </div>
  <div id="toast" style="color:#34d399;font-size:0.85rem;height:18px"></div>
</div>
<script>
let files=[], curIdx=-1, segs=[];
function toast(m){const t=document.getElementById('toast');t.innerText=m;setTimeout(()=>t.innerText='',3000);}
async function scanDir(){
  const d=document.getElementById('dirIn').value;
  const r=await(await fetch('/api/files?dir='+encodeURIComponent(d))).json();
  files=r.files; document.getElementById('dirIn').value=r.dir;
  if(!document.getElementById('gSite').value)document.getElementById('gSite').value=r.site;
  drawList(); if(files.length)openIdx(0);
}
function drawList(){
  const q=document.getElementById('flt').value.toLowerCase(), box=document.getElementById('list'); box.innerHTML='';
  files.forEach((f,i)=>{
    if(q && !f.name.toLowerCase().includes(q))return;
    const d=document.createElement('div'); d.className='rowItem'+(i===curIdx?' active':''); d.onclick=()=>openIdx(i);
    d.innerHTML=`<span>${f.type==='video'?'🎬':'📷'} ${f.name}</span><span style="color:#7dd3fc">${f.size_mb}MB</span>`;
    box.appendChild(d);
  });
}
function openIdx(i){
  if(i<0||i>=files.length)return; curIdx=i; segs=[]; drawSegs(); drawList();
  const f=files[i]; document.getElementById('hdr').innerText=`[${i+1}/${files.length}] ${f.folder}/${f.name} (${f.size_mb} MB)`;
  const pb=document.getElementById('playerBox'), vt=document.getElementById('vidTools'), kp=document.getElementById('keepPhotoBtn');
  if(f.type==='video'){
    pb.innerHTML=`<video id="v" controls autoplay src="/stream?path=${encodeURIComponent(f.path)}"></video>`;
    vt.style.display='grid'; kp.style.display='none';
    document.getElementById('inPt').value=0; document.getElementById('outPt').value=4;
  }else{
    pb.innerHTML=`<img class="view" src="/stream?path=${encodeURIComponent(f.path)}">`;
    vt.style.display='none'; kp.style.display='inline-block';
  }
}
function addSeg(){
  const s=parseFloat(inPt.value), e=parseFloat(outPt.value), l=segLbl.value||'marine_life';
  if(e-s<0.4){toast('Out must be > In by 0.4s');return;}
  segs.push({start:s,end:e,label:l}); drawSegs(); toast(`Queued ${l} (${s}s-${e}s)`);
}
function drawSegs(){
  const q=document.getElementById('segQueue'); q.innerHTML='';
  segs.forEach((s,idx)=>{q.innerHTML+=`<span class="segPill">${s.label}: ${s.start}s → ${s.end}s <b style="cursor:pointer" onclick="segs.splice(${idx},1);drawSegs()">×</b></span>`;});
}
async function exportAll(){
  const f=files[curIdx]; if(!f)return;
  if(!segs.length)addSeg();
  if(!segs.length)return;
  toast('Exporting lossless trims...');
  const r=await(await fetch('/api/export',{method:'POST',body:JSON.stringify({path:f.path,segments:segs,site:gSite.value,people:gPeople.value,tags:gTags.value})})).json();
  if(r.ok){toast('Exported: '+r.created.join(', ')); segs=[]; drawSegs();}else{toast('Error: '+r.error);}
}
async function savePhoto(){
  const f=files[curIdx]; if(!f)return;
  const r=await(await fetch('/api/keep_photo',{method:'POST',body:JSON.stringify({path:f.path,label:segLbl.value,site:gSite.value,people:gPeople.value,tags:gTags.value})})).json();
  if(r.ok)toast('Cataloged photo: '+r.created[0]);
}
async function trashCur(){
  const f=files[curIdx]; if(!f)return;
  await fetch('/api/trash',{method:'POST',body:JSON.stringify({path:f.path})});
  toast('Trashed '+f.name); files.splice(curIdx,1); openIdx(Math.min(curIdx,files.length-1));
}
document.addEventListener('keydown',e=>{
  if(['INPUT','TEXTAREA'].includes(e.target.tagName))return;
  const v=document.getElementById('v');
  if(e.code==='Space'&&v){e.preventDefault();v.paused?v.play():v.pause();}
  else if(e.key.toLowerCase()==='i'&&v){inPt.value=v.currentTime.toFixed(2);toast('In: '+inPt.value+'s');}
  else if(e.key.toLowerCase()==='o'&&v){outPt.value=v.currentTime.toFixed(2);toast('Out: '+outPt.value+'s');}
  else if(e.key.toLowerCase()==='j'&&v){v.currentTime=Math.max(0,v.currentTime-(e.shiftKey?5:2));}
  else if(e.key.toLowerCase()==='l'&&v){v.currentTime+=e.shiftKey?5:2;}
  else if(e.key.toLowerCase()==='s'){files[curIdx]?.type==='video'?exportAll():savePhoto();}
  else if(e.key.toLowerCase()==='x'){trashCur();}
  else if(e.key==='ArrowDown'){e.preventDefault();openIdx(curIdx+1);}
  else if(e.key==='ArrowUp'){e.preventDefault();openIdx(curIdx-1);}
});
scanDir();
</script></body></html>"""

    def serve(self) -> None:
        svc = self
        page = self._build_html().encode("utf-8")

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                pass

            def do_GET(self):
                u = urlparse(self.path)
                if u.path == "/":
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.end_headers()
                    self.wfile.write(page)
                elif u.path == "/api/files":
                    qs = parse_qs(u.query)
                    folder = qs.get("dir", [""])[0]
                    flist = svc.list_dump_files(folder)
                    payload = json.dumps({"dir": svc.dump_dir, "site": svc.default_site, "files": flist}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(payload)
                elif u.path == "/stream":
                    qs = parse_qs(u.query)
                    fp = qs.get("path", [""])[0]
                    if not fp or not os.path.exists(fp):
                        self.send_error(404)
                        return
                    if os.path.splitext(fp)[1].lower() in (".cr3", ".cr2", ".hif", ".heif", ".heic"):
                        jpg_bytes = svc._decode_photo_preview_jpeg(fp)
                        if jpg_bytes:
                            self.send_response(200)
                            self.send_header("Content-Type", "image/jpeg")
                            self.send_header("Content-Length", str(len(jpg_bytes)))
                            self.end_headers()
                            self.wfile.write(jpg_bytes)
                            return
                    fsize = os.path.getsize(fp)
                    ctype = mimetypes.guess_type(fp)[0] or "application/octet-stream"
                    rng = self.headers.get("Range")
                    if rng:
                        m = re.match(r"bytes=(\d+)-(\d*)", rng)
                        s = int(m.group(1))
                        e = int(m.group(2)) if m.group(2) else fsize - 1
                        self.send_response(206)
                        self.send_header("Content-Type", ctype)
                        self.send_header("Accept-Ranges", "bytes")
                        self.send_header("Content-Range", f"bytes {s}-{e}/{fsize}")
                        self.send_header("Content-Length", str(e - s + 1))
                        self.end_headers()
                        with open(fp, "rb") as f:
                            f.seek(s)
                            self.wfile.write(f.read(e - s + 1))
                    else:
                        self.send_response(200)
                        self.send_header("Content-Type", ctype)
                        self.send_header("Accept-Ranges", "bytes")
                        self.send_header("Content-Length", str(fsize))
                        self.end_headers()
                        with open(fp, "rb") as f:
                            self.wfile.write(f.read())

            def do_POST(self):
                length = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
                if self.path == "/api/export":
                    res = svc.export_segments(body["path"], body["segments"], body.get("site", ""), body.get("people", ""), body.get("tags", ""))
                elif self.path == "/api/keep_photo":
                    res = svc.keep_photo(body["path"], body.get("label", ""), body.get("site", ""), body.get("people", ""), body.get("tags", ""))
                elif self.path == "/api/trash":
                    res = {"ok": svc.trash_raw_file(body.get("path", ""))}
                else:
                    res = {"ok": False}
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps(res).encode("utf-8"))

        url = f"http://127.0.0.1:{self.port}"
        print(f"L3N5_z0s0 Raw Dump NLE Studio running at {url} (Press Ctrl+C to stop)")
        webbrowser.open(url)
        ThreadingHTTPServer(("127.0.0.1", self.port), Handler).serve_forever()
