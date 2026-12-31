import json
import mimetypes
import os
import re
import shutil
import sqlite3
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs
import cv2
from send2trash import send2trash
from models import CatalogRecord
from services.catalog_service import CatalogService
from services.semantic_search_service import SemanticSearchService
from services.media_service import MediaService
from services.logging_service import LoggingService

class StudioUIService:
    def __init__(self, db_path: str = "./z0s0_catalog.db", output_dir: str = "./processed", port: int = 8765):
        self.db_path = db_path
        self.output_dir = output_dir
        self.port = port
        self.catalog = CatalogService(db_path)
        self.logger = LoggingService.get_logger("StudioUIService")

    @staticmethod
    def _fmt_ts(sec: float) -> str:
        hrs, rem = divmod(max(0.0, float(sec)), 3600)
        mins, secs = divmod(rem, 60)
        return f"{int(hrs):02d}:{int(mins):02d}:{secs:06.3f}"

    def update_metadata(self, clip_id: str, label: str, site: str, people: str, tags: str) -> bool:
        clean_lbl = label.strip().replace(" ", "_")
        with sqlite3.connect(self.db_path) as conn:
            cur = conn.execute(
                "UPDATE clips SET detected_label=?, dive_site=?, people=?, tags=? WHERE clip_id=?",
                (clean_lbl, site.strip(), people.strip(), tags.strip(), clip_id)
            )
            row = conn.execute(
                "SELECT clip_id, dive_site, detected_label, people, capture_year, camera_model, lens_model, tags FROM clips WHERE clip_id=?",
                (clip_id,)
            ).fetchone()
            thm_row = conn.execute("SELECT thumbnail_path FROM clips WHERE clip_id=?", (clip_id,)).fetchone()
            if row:
                conn.execute("INSERT INTO clips_fts(clips_fts) VALUES('rebuild')")

        # Save user-verified thumbnail to ./marine_dataset/verified_feedback/<species>/ for specialist fine-tuning
        if cur.rowcount > 0 and thm_row and thm_row[0] and os.path.exists(thm_row[0]) and clean_lbl:
            fb_dir = os.path.join("marine_dataset", "verified_feedback", clean_lbl)
            os.makedirs(fb_dir, exist_ok=True)
            shutil.copy2(thm_row[0], os.path.join(fb_dir, f"{clip_id}.jpg"))
        return cur.rowcount > 0

    def trim_existing_clip(self, clip_id: str, start_sec: float, end_sec: float) -> dict:
        if end_sec - start_sec < 0.5:
            return {"ok": False, "error": "Selection must be at least 0.5 seconds."}
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            row = conn.execute("SELECT * FROM clips WHERE clip_id=?", (clip_id,)).fetchone()
        if not row:
            return {"ok": False, "error": "Clip not found."}

        src = row["file_path"]
        if not os.path.exists(src):
            return {"ok": False, "error": "Source file missing on disk."}

        new_id = f"{clip_id}_t{int(start_sec)}_{int(end_sec)}"
        out_mp4 = os.path.join(self.output_dir, f"{new_id}_final.mp4")
        out_thm = os.path.join(self.output_dir, f"{new_id}_thumb.jpg")

        media = MediaService(self.output_dir)
        tmp = media.trim_lossless(src, self._fmt_ts(start_sec), self._fmt_ts(end_sec), new_id)
        if not os.path.exists(tmp):
            return {"ok": False, "error": "FFmpeg trim failed."}
        shutil.move(tmp, out_mp4)

        cap = cv2.VideoCapture(out_mp4)
        fps = cap.get(cv2.CAP_PROP_FPS) or 60.0
        total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, total_f // 2))
        ret, frm = cap.read()
        if ret:
            cv2.imwrite(out_thm, frm, [cv2.IMWRITE_JPEG_QUALITY, 90])
        cap.release()

        rec = CatalogRecord(
            clip_id=new_id, file_path=out_mp4, thumbnail_path=out_thm,
            source_file=row["source_file"], dive_site=row["dive_site"],
            detected_label=row["detected_label"], duration_sec=round(end_sec - start_sec, 2),
            resolution=row["resolution"], is_vertical=bool(row["is_vertical"]),
            red_boost=row["red_boost"], clahe_clip=row["clahe_clip"],
            file_size_mb=os.path.getsize(out_mp4) / (1024 * 1024),
            media_type="video", camera_model=row["camera_model"] or "",
            people=row["people"] or "", capture_year=row["capture_year"] or 2026,
            fps=fps, tags=row["tags"] or ""
        )
        self.catalog.upsert_clip(rec)
        return {"ok": True, "new_id": new_id}

    def delete_clip(self, clip_id: str) -> bool:
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            row = conn.execute("SELECT file_path, thumbnail_path FROM clips WHERE clip_id=?", (clip_id,)).fetchone()
            if not row:
                return False
            for fp in (row["file_path"], row["thumbnail_path"]):
                if fp and os.path.exists(fp):
                    send2trash(os.path.abspath(fp))
            conn.execute("DELETE FROM clips WHERE clip_id=?", (clip_id,))
            conn.execute("DELETE FROM clips_fts WHERE clip_id=?", (clip_id,))
        return True

    def _build_html(self) -> str:
        return """<!DOCTYPE html><html><head><meta charset="utf-8"><title>L3N5_z0s0 Studio</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#061117;color:#e2f1f8;font-family:system-ui,sans-serif;display:flex;height:100vh;overflow:hidden}
#sidebar{width:340px;background:#0a1c26;border-right:1px solid #1e495e;display:flex;flex-direction:column}
#search{margin:12px;padding:10px;border-radius:8px;border:1px solid #1e495e;background:#061117;color:#fff;width:calc(100% - 24px)}
#list{flex:1;overflow-y:auto;padding:0 12px 12px}
.item{display:flex;gap:10px;padding:8px;border-radius:8px;cursor:pointer;border:1px solid transparent;margin-bottom:6px;background:#0f2936}
.item.active{border-color:#38bdf8;background:#13384a}
.item img{width:84px;height:56px;object-fit:cover;border-radius:6px;background:#000}
#main{flex:1;display:flex;flex-direction:column;padding:18px;overflow-y:auto;gap:14px}
#stage{background:#02080c;border-radius:12px;display:flex;justify-content:center;align-items:center;max-height:56vh;overflow:hidden;border:1px solid #1e495e}
video,img.full{max-width:100%;max-height:55vh}
.panel{background:#0a1c26;border:1px solid #1e495e;border-radius:12px;padding:14px;display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px}
label{font-size:0.78rem;color:#7dd3fc;display:block;margin-bottom:4px}
input[type=text],input[type=number]{width:100%;padding:8px;border-radius:6px;border:1px solid #1e495e;background:#061117;color:#fff}
button{padding:9px 14px;border-radius:8px;border:none;font-weight:600;cursor:pointer;background:#0284c7;color:#fff}
button.sec{background:#1e3a5f}button.danger{background:#991b1b}button.ok{background:#047857}
.row{display:flex;gap:8px;align-items:center;flex-wrap:wrap}
</style></head><body>
<div id="sidebar"><div style="padding:8px 12px;background:#040b0f;border-bottom:1px solid #1e495e;display:flex;justify-content:space-between;font-size:0.76rem"><strong style="color:#38bdf8">Catalog Studio</strong><a href="http://127.0.0.1:8766" target="_blank" style="color:#7dd3fc;text-decoration:none">Raw Dump NLE -></a></div><input id="search" type="text" placeholder="Search species, site, person, tag..." oninput="renderList()"><div id="list"></div></div>
<div id="main">
  <div class="row" style="justify-content:space-between"><h3 id="title" style="margin:0;color:#38bdf8">Select a clip</h3><span id="status" style="font-size:0.85rem;color:#34d399"></span></div>
  <div id="stage"></div>
  <div id="trimBox" class="panel" style="display:none">
    <div><label>In Point (sec)</label><div class="row"><input id="tIn" type="number" step="0.1" value="0"><button class="sec" onclick="markIn()">Set Current</button></div></div>
    <div><label>Out Point (sec)</label><div class="row"><input id="tOut" type="number" step="0.1" value="5"><button class="sec" onclick="markOut()">Set Current</button></div></div>
    <div style="display:flex;align-items:flex-end"><button class="ok" style="width:100%" onclick="doTrim()">Save Lossless Trim</button></div>
  </div>
  <div class="panel">
    <div><label>Species / Object Label</label><input id="fLabel" type="text"></div>
    <div><label>Location / Dive Site</label><input id="fSite" type="text"></div>
    <div><label>People (comma-separated)</label><input id="fPeople" type="text"></div>
    <div><label>Custom Tags</label><input id="fTags" type="text"></div>
  </div>
  <div class="row"><button onclick="saveMeta()">Save Tags & Metadata</button><button class="danger" onclick="delClip()">Move to Recycle Bin</button></div>
</div>
<script>
let all=[], cur=null;
async function load(){const r=await fetch('/api/clips');all=await r.json();renderList();if(all.length&&!cur)selectClip(all[0].clip_id);}
function renderList(){
  const q=document.getElementById('search').value.toLowerCase(), box=document.getElementById('list'); box.innerHTML='';
  all.filter(c=>!q||JSON.stringify(c).toLowerCase().includes(q)).forEach(c=>{
    const d=document.createElement('div'); d.className='item'+(cur&&cur.clip_id===c.clip_id?' active':''); d.onclick=()=>selectClip(c.clip_id);
    d.innerHTML=`<img src="/media?id=${encodeURIComponent(c.clip_id)}&kind=thumb"><div><div style="font-weight:700;font-size:0.85rem">${c.detected_label}</div><div style="font-size:0.75rem;color:#94a3b8">${c.clip_id}</div><div style="font-size:0.72rem;color:#38bdf8">${c.media_type.toUpperCase()} • ${c.duration_sec}s</div></div>`;
    box.appendChild(d);
  });
}
function selectClip(id){
  cur=all.find(x=>x.clip_id===id); if(!cur)return; renderList();
  document.getElementById('title').innerText=`${cur.clip_id} — ${cur.dive_site} (${cur.capture_year})`;
  document.getElementById('fLabel').value=cur.detected_label||''; document.getElementById('fSite').value=cur.dive_site||'';
  document.getElementById('fPeople').value=cur.people||''; document.getElementById('fTags').value=cur.tags||'';
  const st=document.getElementById('stage'), tb=document.getElementById('trimBox');
  if(cur.media_type==='video'){
    st.innerHTML=`<video id="vid" controls autoplay loop src="/media?id=${encodeURIComponent(cur.clip_id)}&kind=file"></video>`;
    tb.style.display='grid'; document.getElementById('tIn').value=0; document.getElementById('tOut').value=cur.duration_sec||5;
  }else{st.innerHTML=`<img class="full" src="/media?id=${encodeURIComponent(cur.clip_id)}&kind=file">`; tb.style.display='none';}
}
function markIn(){const v=document.getElementById('vid');if(v)document.getElementById('tIn').value=v.currentTime.toFixed(2);}
function markOut(){const v=document.getElementById('vid');if(v)document.getElementById('tOut').value=v.currentTime.toFixed(2);}
function msg(t){const s=document.getElementById('status');s.innerText=t;setTimeout(()=>s.innerText='',3500);}
async function saveMeta(){if(!cur)return;await fetch('/api/update',{method:'POST',body:JSON.stringify({clip_id:cur.clip_id,label:fLabel.value,site:fSite.value,people:fPeople.value,tags:fTags.value})});msg('Saved tags!');load();}
async function doTrim(){if(!cur)return;msg('Trimming...');const r=await(await fetch('/api/trim',{method:'POST',body:JSON.stringify({clip_id:cur.clip_id,start:parseFloat(tIn.value),end:parseFloat(tOut.value)})})).json();if(r.ok){msg('Created '+r.new_id);await load();selectClip(r.new_id);}else{msg('Error: '+r.error);}}
async function delClip(){if(!cur||!confirm('Move '+cur.clip_id+' to Recycle Bin?'))return;await fetch('/api/delete',{method:'POST',body:JSON.stringify({clip_id:cur.clip_id})});cur=null;msg('Moved to Recycle Bin');load();}
load();
</script></body></html>"""

    def serve(self) -> None:
        service = self
        html_page = self._build_html().encode("utf-8")

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                pass

            def do_GET(self):
                u = urlparse(self.path)
                if u.path == "/":
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.end_headers()
                    self.wfile.write(html_page)
                elif u.path == "/api/semantic":
                    q = parse_qs(u.query).get("q", [""])[0]
                    res = SemanticSearchService(service.db_path).search_by_text(q) if q.strip() else service.catalog.search()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(json.dumps(res).encode("utf-8"))
                elif u.path == "/api/clips":
                    data = json.dumps(service.catalog.search()).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(data)
                elif u.path == "/media":
                    qs = parse_qs(u.query)
                    cid = qs.get("id", [""])[0]
                    kind = qs.get("kind", ["file"])[0]
                    col = "thumbnail_path" if kind == "thumb" else "file_path"
                    with sqlite3.connect(service.db_path) as conn:
                        row = conn.execute(f"SELECT {col} FROM clips WHERE clip_id=?", (cid,)).fetchone()
                    fp = row[0] if row else ""
                    if not fp or not os.path.exists(fp):
                        self.send_error(404)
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
                if self.path == "/api/update":
                    ok = service.update_metadata(body["clip_id"], body["label"], body["site"], body["people"], body["tags"])
                    res = {"ok": ok}
                elif self.path == "/api/trim":
                    res = service.trim_existing_clip(body["clip_id"], body["start"], body["end"])
                elif self.path == "/api/delete":
                    res = {"ok": service.delete_clip(body["clip_id"])}
                else:
                    res = {"ok": False}
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps(res).encode("utf-8"))

        url = f"http://127.0.0.1:{self.port}"
        print(f"L3N5_z0s0 Interactive Studio running at {url} (Press Ctrl+C to stop)")
        webbrowser.open(url)
        ThreadingHTTPServer(("127.0.0.1", self.port), Handler).serve_forever()
