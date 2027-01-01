let files = [], curIdx = -1, segs = [], selected = new Set(), focalStr = "", savedPresets = {};
function toast(m) { const t = document.getElementById('toast'); t.innerText = m; setTimeout(() => t.innerText = '', 3000); }
async function scanDir() {
  const r = await (await fetch('/api/files?dir=' + encodeURIComponent(dirIn.value))).json();
  files = r.files; dirIn.value = r.dir; if (!gSite.value) gSite.value = r.site;
  selected.clear(); updateSelCnt(); drawList(); loadPresetsList(); if (files.length) openIdx(0);
}
async function analyzeAll() {
  toast('Analyzing Hero Score & BioCLIP species...');
  for (let i = 0; i < files.length; i++) {
    const f = files[i];
    const r = await (await fetch('/api/analyze?path=' + encodeURIComponent(f.path) + '&type=' + f.type)).json();
    f.sharpness = r.sharpness; f.quality = r.quality; f.hero_score = r.hero_score; f.auto_focal = r.auto_focal;
    if (r.species) f.species = r.species;
    if (i % 3 === 0) drawList();
  }
  drawList(); toast('Analysis complete!');
}
function drawList() {
  const q = flt.value.toLowerCase(), qf = qFlt.value, box = document.getElementById('list'); box.innerHTML = '';
  files.forEach((f, i) => {
    if (qf !== 'ALL' && f.quality !== qf) return;
    if (q && !(f.name + f.species).toLowerCase().includes(q)) return;
    const d = document.createElement('div'); d.className = 'rowItem' + (i === curIdx ? ' active' : '');
    const chk = selected.has(f.path) ? 'checked' : '';
    const bCls = f.quality === 'hero' ? 'b-hero' : (f.quality === 'good' ? 'b-good' : (f.quality === 'reject' ? 'b-reject' : 'b-unscanned'));
    const bTxt = f.hero_score ? f.quality + ' ' + Math.round(f.hero_score) : f.quality;
    d.innerHTML = `<input type="checkbox" style="width:auto" ${chk} onclick="event.stopPropagation();toggleSel('${f.path.replace(/\\/g, '\\')}')"><span style="flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap" onclick="openIdx(${i})">${f.type === 'video' ? '[VID]' : '[PIC]'} ${f.name} ${f.species ? '(' + f.species + ')' : ''}</span><span class="badge ${bCls}">${bTxt}</span>`;
    box.appendChild(d);
  });
}
function toggleSel(p) { selected.has(p) ? selected.delete(p) : selected.add(p); updateSelCnt(); }
function selByQual(q) { files.forEach(f => { if (q === 'ALL' || f.quality === q) selected.add(f.path); }); updateSelCnt(); drawList(); }
function selNone() { selected.clear(); updateSelCnt(); drawList(); }
function updateSelCnt() { document.getElementById('selCnt').innerText = selected.size; }
async function bulkTrash() {
  if (!selected.size || !confirm('Move ' + selected.size + ' files to Recycle Bin?')) return;
  await fetch('/api/bulk', { method: 'POST', body: JSON.stringify({ action: 'trash', paths: Array.from(selected) }) });
  files = files.filter(f => !selected.has(f.path)); selected.clear(); updateSelCnt(); openIdx(Math.min(curIdx, files.length - 1)); toast('Trashed selected files');
}
async function bulkKeep() {
  const pics = files.filter(f => selected.has(f.path) && f.type === 'photo').map(f => f.path);
  if (!pics.length) { toast('Select photos first'); return; }
  const r = await (await fetch('/api/bulk', { method: 'POST', body: JSON.stringify({ action: 'keep_photo', paths: pics, label: segLbl.value, site: gSite.value, people: gPeople.value, tags: gTags.value }) })).json();
  toast('Cataloged ' + r.count + ' photos!');
}
function openIdx(i) {
  if (i < 0 || i >= files.length) return; curIdx = i; segs = []; exitWipe(); drawSegs(); drawList();
  const f = files[i]; hdr.innerText = `[${i + 1}/${files.length}] ${f.folder}/${f.name} (${f.size_mb} MB)`;
  focalStr = f.auto_focal || '';
  if (focalStr && focalStr.includes(',')) { const [ax, ay] = focalStr.split(','); focalDot.style.left = (parseFloat(ax) * 100) + '%'; focalDot.style.top = (parseFloat(ay) * 100) + '%'; focalDot.style.display = 'block'; } else { focalDot.style.display = 'none'; }
  const slot = document.getElementById('mediaSlot');
  if (f.type === 'video') { slot.innerHTML = `<video id="v" controls autoplay src="/stream?path=${encodeURIComponent(f.path)}"></video>`; vidTools.style.display = 'grid'; keepPhotoBtn.style.display = 'none'; inPt.value = 0; outPt.value = 4; }
  else { slot.innerHTML = `<img id="im" class="view" src="/stream?path=${encodeURIComponent(f.path)}">`; vidTools.style.display = 'none'; keepPhotoBtn.style.display = 'inline-block'; if (f.species) { segLbl.value = f.species; } else { segLbl.value = 'detecting...'; fetch('/api/detect_photo?path=' + encodeURIComponent(f.path)).then(r => r.json()).then(d => { f.species = d.label; segLbl.value = d.label; drawList(); }); } }
  applyLook();
}

function toggleGrid() { gridOverlay.style.display = gridOverlay.style.display === 'block' ? 'none' : 'block'; }
function setFocal(e) { const r = playerBox.getBoundingClientRect(), fx = ((e.clientX - r.left) / r.width).toFixed(2), fy = ((e.clientY - r.top) / r.height).toFixed(2); focalStr = `${fx},${fy}`; focalDot.style.left = (e.clientX - r.left) + 'px'; focalDot.style.top = (e.clientY - r.top) + 'px'; focalDot.style.display = 'block'; toast('Focal point: ' + focalStr); }
function getGrade() { return { exposure: parseFloat(gExp.value), contrast: parseFloat(gCon.value), highlights: parseFloat(gHi.value), shadows: parseFloat(gSh.value), temp: parseFloat(gTemp.value), tint: parseFloat(tint.value), vibrance: parseFloat(gVib.value), saturation: parseFloat(gSat.value), clarity: parseFloat(pop.value), dehaze: parseFloat(dehaze.value), denoise: parseFloat(denoise.value), bokeh: parseFloat(bokeh.value), vignette: parseFloat(gVig.value), lut: lut.value, horizon: parseFloat(gHor.value) }; }
function resetGrade() { ['gExp', 'gCon', 'gHi', 'gSh', 'gTemp', 'tint', 'gVib', 'gSat', 'pop', 'dehaze', 'denoise', 'bokeh', 'gVig', 'gHor'].forEach(id => document.getElementById(id).value = 0); lut.value = 'none'; exitWipe(); applyLook(); toast('Grade reset'); }
function applyLook() { const el = document.getElementById('v') || document.getElementById('im'); if (!el) return; const br = 100 + Math.round(parseFloat(gExp.value) * 25 + parseFloat(gSh.value) * 12); const ct = 100 + Math.round(parseFloat(gCon.value) * 25 + parseFloat(dehaze.value) * 20 + parseFloat(pop.value) * 15); const st = lut.value === 'bw_silver' ? 0 : (100 + Math.round(parseFloat(gSat.value) * 35 + parseFloat(gVib.value) * 25 + parseFloat(dehaze.value) * 15)); const hr = Math.round(-parseFloat(tint.value) * 18 + parseFloat(gTemp.value) * 10); const totalRot = parseFloat(rot.value) + parseFloat(gHor.value); el.style.filter = `brightness(${br}%) contrast(${ct}%) saturate(${st}%) hue-rotate(${hr}deg)`; el.style.transform = `rotate(${totalRot}deg)`; }
async function renderExactPreview() { const f = files[curIdx]; if (!f) return; toast('Rendering exact Python grade + RGB scope...'); const v = document.getElementById('v'); const ts = v ? v.currentTime : 0; const r = await (await fetch('/api/preview_grade', { method: 'POST', body: JSON.stringify({ path: f.path, type: f.type, ts: ts, grade: getGrade(), focal: focalStr, horizon: parseFloat(gHor.value) }) })).json(); if (!r.ok) return; mediaSlot.style.display = 'none'; wipeRaw.src = 'data:image/jpeg;base64,' + r.raw_b64; wipeGraded.src = 'data:image/jpeg;base64,' + r.graded_b64; wipeWrap.style.display = 'block'; wipeSlider.style.display = 'inline-block'; exitWipeBtn.style.display = 'inline-block'; drawScope(r.hist); toast('Exact Python render ready!'); }
function exitWipe() { wipeWrap.style.display = 'none'; wipeSlider.style.display = 'none'; exitWipeBtn.style.display = 'none'; mediaSlot.style.display = 'block'; }
function drawScope(h) { const c = document.getElementById('scopeCanvas'), ctx = c.getContext('2d'); ctx.clearRect(0, 0, c.width, c.height); ctx.globalCompositeOperation = 'lighter'; [['r', '#ef4444'], ['g', '#22c55e'], ['b', '#38bdf8']].forEach(([k, col]) => { ctx.strokeStyle = col; ctx.beginPath(); h[k].forEach((v, i) => { const x = (i / 63) * c.width, y = c.height - (v * c.height); i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y); }); ctx.stroke(); }); }
async function autoFindCuts() { const f = files[curIdx]; if (!f || f.type !== 'video') return; toast('AI scanning video...'); const r = await (await fetch('/api/auto_cuts', { method: 'POST', body: JSON.stringify({ path: f.path }) })).json(); segs = r.cuts || []; drawSegs(); toast('Found ' + segs.length + ' AI cuts!'); }
async function loadPresetsList() { const r = await (await fetch('/api/presets', { method: 'POST', body: JSON.stringify({ action: 'list' }) })).json(); savedPresets = r.presets || {}; userPresets.innerHTML = '<option value="">My Looks</option>' + Object.keys(savedPresets).map(k => `<option value="${k}">${k}</option>`).join(''); }
async function saveUserPreset() { const nm = prompt('Preset name:'); if (!nm) return; const r = await (await fetch('/api/presets', { method: 'POST', body: JSON.stringify({ action: 'save', name: nm, grade: getGrade() }) })).json(); savedPresets = r.presets || {}; loadPresetsList(); toast('Saved preset: ' + nm); }
function loadUserPreset() { const g = savedPresets[userPresets.value]; if (!g) return; gExp.value = g.exposure || 0; gCon.value = g.contrast || 0; gHi.value = g.highlights || 0; gSh.value = g.shadows || 0; gTemp.value = g.temp || 0; tint.value = g.tint || 0; gVib.value = g.vibrance || 0; gSat.value = g.saturation || 0; pop.value = g.clarity || 0; dehaze.value = g.dehaze || 0; denoise.value = g.denoise || 0; bokeh.value = g.bokeh || 0; gVig.value = g.vignette || 0; lut.value = g.lut || 'none'; gHor.value = g.horizon || 0; applyLook(); toast('Applied ' + userPresets.value); }
function addSeg() { const s = parseFloat(inPt.value), e = parseFloat(outPt.value), l = segLbl.value || 'marine_life'; if (e - s < 0.4) return; segs.push({ start: s, end: e, label: l }); drawSegs(); }
function drawSegs() { segQueue.innerHTML = segs.map((s, i) => `<span class="segPill">${s.label}: ${s.start}s - ${s.end}s <b style="cursor:pointer" onclick="segs.splice(${i},1);drawSegs()">x</b></span>`).join(''); }
async function grabStill() { const f = files[curIdx], v = document.getElementById('v'); if (!f || !v) return; const r = await (await fetch('/api/grab_still', { method: 'POST', body: JSON.stringify({ path: f.path, ts: v.currentTime, label: segLbl.value, site: gSite.value, people: gPeople.value, tags: gTags.value, focal: focalStr }) })).json(); if (r.ok) toast('Saved still: ' + r.created); }
async function exportAll() { const f = files[curIdx]; if (!f) return; if (!segs.length) addSeg(); toast('Exporting...'); const r = await (await fetch('/api/export', { method: 'POST', body: JSON.stringify({ path: f.path, segments: segs, site: gSite.value, people: gPeople.value, tags: gTags.value, focal: focalStr, speed: parseFloat(spd.value), grade: getGrade() }) })).json(); if (r.ok) { toast('Exported: ' + r.created.join(', ')); segs = []; drawSegs(); } }
async function savePhoto() { const f = files[curIdx]; if (!f) return; const r = await (await fetch('/api/keep_photo', { method: 'POST', body: JSON.stringify({ path: f.path, label: segLbl.value, site: gSite.value, people: gPeople.value, tags: gTags.value, focal: focalStr, rotate: parseInt(rot.value), aspect: aspect.value, grade: getGrade() }) })).json(); if (r.ok) toast('Cataloged: ' + r.created); }
async function trashCur() { const f = files[curIdx]; if (!f) return; await fetch('/api/trash', { method: 'POST', body: JSON.stringify({ path: f.path }) }); files.splice(curIdx, 1); openIdx(Math.min(curIdx, files.length - 1)); toast('Trashed ' + f.name); }
document.addEventListener('keydown', e => { if (['INPUT', 'SELECT'].includes(e.target.tagName)) return; const v = document.getElementById('v'); if (e.code === 'Space' && v) { e.preventDefault(); v.paused ? v.play() : v.pause(); } else if (e.key.toLowerCase() === 'i' && v) { inPt.value = v.currentTime.toFixed(2); } else if (e.key.toLowerCase() === 'o' && v) { outPt.value = v.currentTime.toFixed(2); } else if (e.key.toLowerCase() === 'j' && v) { v.currentTime = Math.max(0, v.currentTime - 2); } else if (e.key.toLowerCase() === 'l' && v) { v.currentTime += 2; } else if (e.key.toLowerCase() === 's') { files[curIdx]?.type === 'video' ? exportAll() : savePhoto(); } else if (e.key.toLowerCase() === 'x') { trashCur(); } else if (e.key === 'ArrowDown') { e.preventDefault(); openIdx(curIdx + 1); } else if (e.key === 'ArrowUp') { e.preventDefault(); openIdx(curIdx - 1); } });
scanDir();

async function runPhotoCat() {
  toast('PhotoCat scanning for burst duplicates, screenshots & blanks...');
  const r = await (await fetch('/api/photocat_scan')).json();
  const dupPaths = r.similar_groups.flatMap(g => g.duplicates.map(d => d.path));
  const junkPaths = r.junk_files.map(j => j.path);
  const allBad = [...dupPaths, ...junkPaths];
  if (!allBad.length) { toast('PhotoCat: 0 duplicates or junk found!'); return; }
  if (confirm(`PhotoCat found ${dupPaths.length} burst duplicates & ${junkPaths.length} junk/blurry files (${r.reclaimable_mb} MB). Move to Recycle Bin?`)) {
    await fetch('/api/photocat_clean', { method: 'POST', body: JSON.stringify({ paths: allBad }) });
    scanDir(); toast(`PhotoCat freed ${r.reclaimable_mb} MB!`);
  }
}

let undoStack = [], redoStack = [], copiedGrade = null, loupeActive = false;

function pushUndo() {
  undoStack.push(JSON.stringify(getGrade()));
  if (undoStack.length > 30) undoStack.shift();
  redoStack = [];
}
function undoGrade() {
  if (!undoStack.length) return;
  redoStack.push(JSON.stringify(getGrade()));
  applyGradeObj(JSON.parse(undoStack.pop()));
  toast('Undo applied');
}
function redoGrade() {
  if (!redoStack.length) return;
  undoStack.push(JSON.stringify(getGrade()));
  applyGradeObj(JSON.parse(redoStack.pop()));
  toast('Redo applied');
}
function copyGrade() { copiedGrade = getGrade(); toast('Copied grade to clipboard!'); }
async function pasteGrade() {
  if (!copiedGrade) { toast('Copy a grade first'); return; }
  pushUndo(); applyGradeObj(copiedGrade); persistSidecar();
  if (selected.size > 1) {
    await fetch('/api/sidecar_batch_grade', { method: 'POST', body: JSON.stringify({ paths: Array.from(selected), grade: copiedGrade }) });
    toast(`Pasted grade to ${selected.size} selected files!`);
  } else {
    toast('Pasted grade!');
  }
}
function applyGradeObj(g) {
  gExp.value = g.exposure || 0; gCon.value = g.contrast || 0; gHi.value = g.highlights || 0; gSh.value = g.shadows || 0;
  gTemp.value = g.temp || 0; tint.value = g.tint || 0; gVib.value = g.vibrance || 0; gSat.value = g.saturation || 0;
  pop.value = g.clarity || 0; dehaze.value = g.dehaze || 0; denoise.value = g.denoise || 0; bokeh.value = g.bokeh || 0;
  gVig.value = g.vignette || 0; lut.value = g.lut || 'none'; gHor.value = g.horizon || 0;
  if (document.getElementById('hslBlue')) hslBlue.value = (g.hsl && g.hsl.blue) ? g.hsl.blue[1] : 0;
  if (document.getElementById('hslOrange')) hslOrange.value = (g.hsl && g.hsl.orange) ? g.hsl.orange[1] : 0;
  if (document.getElementById('gGamma')) gGamma.value = g.gamma || 0;
  applyLook();
}
async function persistSidecar() {
  const f = files[curIdx]; if (!f) return;
  const sc = { rating: parseInt(curStar?.value || 0), color_label: curColor?.value || '', focal: focalStr, aspect: aspect.value, grade: getGrade(), segments: segs };
  f.sidecar = sc;
  await fetch('/api/sidecar_save', { method: 'POST', body: JSON.stringify({ path: f.path, data: sc }) });
}
function setStar(val) { if (curStar) curStar.value = val; persistSidecar(); drawList(); toast('Rated ' + val + '★'); }
function setColorLabel(col) { if (curColor) curColor.value = col; persistSidecar(); drawList(); toast('Label: ' + (col || 'none')); }
function toggleLoupe() {
  loupeActive = !loupeActive;
  const el = document.getElementById('v') || document.getElementById('im');
  if (el) el.classList.toggle('loupeZoom', loupeActive);
  toast(loupeActive ? '100% Loupe Zoom ON' : 'Loupe OFF');
}

const _origGetGrade = getGrade;
getGrade = function() {
  const g = _origGetGrade();
  g.gamma = parseFloat(document.getElementById('gGamma')?.value || 0);
      g.astro_wavelet = parseFloat(document.getElementById('astroWave')?.value || 0);
      g.mineral_moon = parseFloat(document.getElementById('minMoon')?.value || 0);
  g.hsl = {
    blue: [0, parseFloat(document.getElementById('hslBlue')?.value || 0), 0],
    cyan: [0, parseFloat(document.getElementById('hslBlue')?.value || 0) * 0.7, 0],
    orange: [0, parseFloat(document.getElementById('hslOrange')?.value || 0), 0],
    red: [0, parseFloat(document.getElementById('hslOrange')?.value || 0) * 0.6, 0]
  };
  return g;
};

const _origOpenIdx = openIdx;
openIdx = function(i) {
  _origOpenIdx(i);
  const f = files[i]; if (!f) return;
  undoStack = []; redoStack = [];
  const sc = f.sidecar || {};
  if (document.getElementById('curStar')) curStar.value = sc.rating || 0;
  if (document.getElementById('curColor')) curColor.value = sc.color_label || '';
  if (sc.grade && Object.keys(sc.grade).length) applyGradeObj(sc.grade);
  if (sc.segments && sc.segments.length) { segs = sc.segments; drawSegs(); }
};

document.addEventListener('keydown', e => {
  if (['INPUT', 'SELECT'].includes(e.target.tagName)) return;
  if (e.ctrlKey && e.key.toLowerCase() === 'z') { e.preventDefault(); undoGrade(); }
  else if (e.ctrlKey && e.key.toLowerCase() === 'y') { e.preventDefault(); redoGrade(); }
  else if (e.ctrlKey && e.shiftKey && e.key.toLowerCase() === 'c') { e.preventDefault(); copyGrade(); }
  else if (e.ctrlKey && e.shiftKey && e.key.toLowerCase() === 'v') { e.preventDefault(); pasteGrade(); }
  else if (['1', '2', '3', '4', '5'].includes(e.key)) { setStar(e.key); }
  else if (e.key === '6') { setColorLabel('red'); }
  else if (e.key === '7') { setColorLabel('yellow'); }
  else if (e.key === '8') { setColorLabel('green'); }
  else if (e.key === '9') { setColorLabel('blue'); }
  else if (e.key.toLowerCase() === 'z') { toggleLoupe(); }
});

function resetAllControlsQuiet() {
  ['gExp', 'gCon', 'gHi', 'gSh', 'gTemp', 'tint', 'gVib', 'gSat', 'pop', 'dehaze', 'denoise', 'bokeh', 'gVig', 'gHor', 'hslBlue', 'hslOrange', 'gGamma', 'astroWave', 'minMoon'].forEach(id => {
    const el = document.getElementById(id);
    if (el) el.value = 0;
  });
  if (document.getElementById('lut')) lut.value = 'none';
  if (document.getElementById('rot')) rot.value = '0';
  if (document.getElementById('aspect')) aspect.value = 'original';
  if (document.getElementById('userPresets')) userPresets.value = '';
}

const _baseOpenIdx = openIdx;
openIdx = function(i) {
  resetAllControlsQuiet();
  _baseOpenIdx(i);
  const f = files[i];
  if (!f) return;
  const sc = f.sidecar || {};
  if (sc.aspect && document.getElementById('aspect')) aspect.value = sc.aspect;
  if (sc.rotate !== undefined && document.getElementById('rot')) rot.value = String(sc.rotate);
};
