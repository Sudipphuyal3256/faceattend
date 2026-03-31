/**
 * attendance.js — Live video attendance with bounding box overlay
 *
 * Box colours:
 *   green  = new match, attendance marked
 *   amber  = already marked today
 *   red    = unknown face (rejected)
 *   (no box = no face detected)
 */
'use strict';

let stream        = null;
let scanInterval  = null;
let cameraRunning = false;
let frameCount    = 0;
let lastStatus    = '';

// Bbox state — drawn every rAF so the box feels live even between scans
let lastBbox      = null;     // {x,y,w,h} normalised 0–1 fractions
let lastBboxColor = '#3b82f6';
let lastBboxLabel = '';
let lastBboxTime  = 0;
const BBOX_TTL_MS = 2500;

const video        = document.getElementById('video');
const overlayCanvas= document.getElementById('bboxOverlay');
const snapCanvas   = document.getElementById('snap');
const snapCtx      = snapCanvas    ? snapCanvas.getContext('2d')    : null;
const overlayCtx   = overlayCanvas ? overlayCanvas.getContext('2d') : null;
const cameraBtn    = document.getElementById('cameraBtn');
const scanStatus   = document.getElementById('scanStatus');
const frameInfo    = document.getElementById('frameInfo');
const markedList   = document.getElementById('markedList');
const countPresent = document.getElementById('countPresent');
const countAbsent  = document.getElementById('countAbsent');
const markedBadge  = document.getElementById('markedBadge');
const intervalSel  = document.getElementById('intervalSel');

// Pre-populate already-marked set from the server-rendered list
const markedToday = new Set();
document.querySelectorAll('.marked-item code').forEach(el =>
  markedToday.add(el.textContent.trim())
);

// ── Camera ─────────────────────────────────────────────────────────────────────

async function toggleCamera() {
  cameraRunning ? stopCamera() : await startCamera();
}
window.toggleCamera = toggleCamera;

async function startCamera() {
  try {
    setStatus('Starting…', 'secondary');
    stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: 'user' }
    });
    video.srcObject = stream;
    await video.play();
    cameraRunning = true;
    cameraBtn.innerHTML = '<i class="bi bi-stop-fill me-1"></i>Stop';
    cameraBtn.className = 'btn btn-sm btn-danger';
    setStatus('Scanning…', 'success');
    startScanLoop();
    requestAnimationFrame(drawBboxLoop);
  } catch (err) {
    setStatus('Camera error', 'danger');
    showToast('Camera access denied — allow permission in browser.', 'danger', 6000);
  }
}

function stopCamera() {
  clearInterval(scanInterval);
  scanInterval = null;
  cameraRunning = false;
  if (stream) { stream.getTracks().forEach(t => t.stop()); stream = null; }
  video.srcObject = null;
  cameraBtn.innerHTML = '<i class="bi bi-play-fill me-1"></i>Start';
  cameraBtn.className = 'btn btn-sm btn-success';
  setStatus('Stopped', 'secondary');
  lastBbox = null;
  if (overlayCtx) overlayCtx.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);
  if (frameInfo) frameInfo.textContent = 'Camera stopped.';
}

function startScanLoop() {
  clearInterval(scanInterval);
  scanInterval = setInterval(scanFrame, parseInt(intervalSel?.value ?? 2000));
  if (intervalSel) {
    intervalSel.onchange = () => {
      if (!cameraRunning) return;
      clearInterval(scanInterval);
      scanInterval = setInterval(scanFrame, parseInt(intervalSel.value));
    };
  }
}

// ── Frame scan ─────────────────────────────────────────────────────────────────

async function scanFrame() {
  if (!cameraRunning || video.readyState < 2 || !video.videoWidth) return;
  const w = video.videoWidth, h = video.videoHeight;
  snapCanvas.width = w; snapCanvas.height = h;

  // Mirror back to normal orientation for the backend
  snapCtx.save();
  snapCtx.translate(w, 0); snapCtx.scale(-1, 1);
  snapCtx.drawImage(video, 0, 0, w, h);
  snapCtx.restore();

  const mode = document.querySelector('input[name="mode"]:checked')?.value || 'face';
  frameCount++;
  if (frameInfo) frameInfo.textContent = `Frame #${frameCount} · ${mode} mode`;

  try {
    const result = await fetch('/api/attendance/frame', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ image: snapCanvas.toDataURL('image/jpeg', 0.75), mode }),
    }).then(r => r.json());
    handleResult(result);
  } catch (e) { console.warn('Scan error:', e); }
}

// ── Result ─────────────────────────────────────────────────────────────────────

function handleResult(result) {
  if (!result.detected) { setStatus('Scanning…', 'success'); return; }

  if (!result.matched) {
    setStatus('Unknown', 'warning');
    updateBbox(result.bbox, '#ef4444', 'Unknown');
    return;
  }

  const label = `${result.name}  [${result.roll_no}]`;

  if (result.already) {
    setStatus(`Already: ${result.name}`, 'warning');
    updateBbox(result.bbox, '#f59e0b', label + ' ✓');
    return;
  }

  setStatus(`Marked: ${result.name}`, 'success');
  updateBbox(result.bbox, '#22c55e', label + ' ✓ NEW');

  if (!markedToday.has(result.roll_no) && result.new_mark) {
    addToMarkedList(result);
    showToast(`✓ ${result.name} marked present (${result.confidence}%)`, 'success', 3500);
    markedToday.add(result.roll_no);
    updateCounts(1);
  }
}

// ── Bounding box drawing ───────────────────────────────────────────────────────

function updateBbox(bboxNorm, color, label) {
  if (!bboxNorm) return;
  lastBbox = bboxNorm; lastBboxColor = color;
  lastBboxLabel = label; lastBboxTime = Date.now();
}

function drawBboxLoop() {
  if (!cameraRunning) return;
  requestAnimationFrame(drawBboxLoop);
  if (!overlayCtx) return;

  // Keep canvas size in sync with its CSS display size
  const rect = overlayCanvas.getBoundingClientRect();
  if (overlayCanvas.width !== Math.round(rect.width)) {
    overlayCanvas.width  = Math.round(rect.width);
    overlayCanvas.height = Math.round(rect.height);
  }

  overlayCtx.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);
  if (!lastBbox || Date.now() - lastBboxTime > BBOX_TTL_MS) return;

  const dw    = overlayCanvas.width;
  const dh    = overlayCanvas.height;
  const fade  = Math.max(0, 1 - (Date.now() - lastBboxTime) / BBOX_TTL_MS);
  const alpha = 0.35 + fade * 0.65;
  const color = lastBboxColor;

  // Mirror the x-axis because the video is CSS-mirrored
  const bx = (1 - lastBbox.x - lastBbox.w) * dw;
  const by = lastBbox.y * dh;
  const bw = lastBbox.w * dw;
  const bh = lastBbox.h * dh;

  overlayCtx.globalAlpha = alpha;

  // Main rectangle
  overlayCtx.strokeStyle = color;
  overlayCtx.lineWidth   = 2.5;
  overlayCtx.strokeRect(bx, by, bw, bh);

  // Corner accents (viewfinder style)
  const cs = Math.min(bw, bh) * 0.18;
  overlayCtx.lineWidth = 3.5;
  overlayCtx.strokeStyle = color;
  [[bx, by, 1, 1], [bx+bw, by, -1, 1], [bx, by+bh, 1, -1], [bx+bw, by+bh, -1, -1]]
    .forEach(([ox, oy, sx, sy]) => {
      overlayCtx.beginPath();
      overlayCtx.moveTo(ox + sx*cs, oy);
      overlayCtx.lineTo(ox, oy);
      overlayCtx.lineTo(ox, oy + sy*cs);
      overlayCtx.stroke();
    });

  // Label pill
  if (lastBboxLabel) {
    const fs  = Math.max(11, Math.min(14, bw / 10));
    overlayCtx.font = `600 ${fs}px system-ui,sans-serif`;
    const tw  = overlayCtx.measureText(lastBboxLabel).width;
    const pad = 5, lh = fs + pad * 2;
    const ly  = by > lh + 4 ? by - lh - 2 : by + bh + 2;

    overlayCtx.fillStyle = color;
    overlayCtx.globalAlpha = alpha * 0.88;
    overlayCtx.beginPath();
    overlayCtx.roundRect(bx, ly, tw + pad*2, lh, 4);
    overlayCtx.fill();

    overlayCtx.fillStyle = '#fff';
    overlayCtx.globalAlpha = alpha;
    overlayCtx.fillText(lastBboxLabel, bx + pad, ly + lh - pad - 1);
  }

  overlayCtx.globalAlpha = 1;
}

// ── DOM helpers ────────────────────────────────────────────────────────────────

function addToMarkedList(result) {
  document.getElementById('emptyMsg')?.remove();
  const now  = new Date().toLocaleTimeString('en-US', { hour:'2-digit', minute:'2-digit' });
  const mode = document.querySelector('input[name="mode"]:checked')?.value || 'face';
  const el   = document.createElement('div');
  el.className = 'marked-item new-mark';
  el.innerHTML = `
    <div class="marked-avatar">${result.name[0].toUpperCase()}</div>
    <div class="marked-info">
      <div class="marked-name">${result.name}</div>
      <div class="marked-meta">
        <code>${result.roll_no}</code>
        &nbsp;·&nbsp;${now}
        &nbsp;·&nbsp;<span class="badge bg-${mode==='face'?'primary':'purple'} badge-sm">${mode}</span>
        &nbsp;·&nbsp;<span class="text-success fw-semibold small">${result.confidence}%</span>
      </div>
    </div>`;
  markedList.insertBefore(el, markedList.firstChild);
  setTimeout(() => el.classList.remove('new-mark'), 600);
}

function updateCounts(delta) {
  if (!countPresent) return;
  countPresent.textContent = parseInt(countPresent.textContent) + delta;
  countAbsent.textContent  = Math.max(0, parseInt(countAbsent.textContent) - delta);
  if (markedBadge) markedBadge.textContent = countPresent.textContent;
}

function setStatus(text, type) {
  if (!scanStatus || lastStatus === text) return;
  lastStatus = text;
  scanStatus.className   = `badge bg-${type}`;
  scanStatus.textContent = text;
}
