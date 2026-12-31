import os
import textwrap

TARGET = os.path.join("services", "studio_ui_service.py")

PART2A = textwrap.dedent("""\
    def _build_html(self) -> str:
        return '''<!DOCTYPE html><html><head><meta charset="utf-8"><title>L3N5_z0s0 Interactive Studio</title>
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
<div id="sidebar"><input id="search" type="text" placeholder="Search species, site, person, tag..." oninput="renderList()"><div id="list"></div></div>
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
</script></body></html>'''
""")

with open(TARGET, "a", encoding="utf-8", newline="\n") as f:
    f.write("\n" + textwrap.indent(PART2A, "    "))
print("[2/4] Appended _build_html() to services/studio_ui_service.py.")
