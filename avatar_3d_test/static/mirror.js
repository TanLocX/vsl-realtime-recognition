/**
 * Dedicated Window 2 controller for real-time dual-window 3D motion mirroring + KLTN 1.1 HUD.
 */

import { SignAvatarEngine } from '/static/avatar_engine.js';

const $ = (id) => document.getElementById(id);

let ws = null;
let reconnectTimer = null;
let currentMirror = true;
let renderFps = 0;

const engine = new SignAvatarEngine($('canvas-host'), {
  onFPS: (fps) => {
    renderFps = fps;
    if (ws && ws.readyState === WebSocket.OPEN) {
      $('conn-text').textContent = `LIVE · ${renderFps} FPS`;
    }
  },
  onVRMLoadProgress: (pct) => {
    $('loader-text').textContent = `Đang nạp mô hình 3D Seed-san.vrm... ${pct}%`;
  },
  onVRMLoaded: () => {
    $('loader').classList.add('hidden');
  },
  onVRMError: () => {
    $('loader').classList.add('hidden');
    setViewMode('skel');
  },
});

function setViewMode(mode) {
  $('mode-vrm').classList.toggle('active', mode === 'vrm');
  $('mode-skel').classList.toggle('active', mode === 'skel');
  $('mode-both').classList.toggle('active', mode === 'both');

  if (mode === 'vrm') {
    engine.setVRMVisible(true);
    engine.setDebugSkeletonVisible(false);
  } else if (mode === 'skel') {
    engine.setVRMVisible(false);
    engine.setDebugSkeletonVisible(true);
  } else {
    engine.setVRMVisible(true);
    engine.setDebugSkeletonVisible(true);
  }
}

function updateMirrorButton(mirror) {
  currentMirror = Boolean(mirror);
  const btn = $('btn-mirror');
  btn.textContent = currentMirror ? 'Soi gương' : 'Giải phẫu 1:1';
  btn.classList.toggle('mirror-on', currentMirror);
}

function updateRecognitionHUD(rec) {
  if (!rec) return;
  const card = $('recog-card');
  const label = rec.pred || '...';
  const conf = Number(rec.conf || 0);
  const isActive = Boolean(rec.is_active);
  const isIdle = label.startsWith('IDLE') || label.startsWith('Dang nap');

  card.classList.toggle('is-active', isActive);
  card.classList.toggle('is-track', !isActive && !isIdle);

  $('recog-label').textContent = label;
  $('recog-conf').textContent = conf.toFixed(2);
  $('conf-fill').style.width = `${Math.round(Math.max(0, Math.min(1, conf)) * 100)}%`;

  const handPred = rec.hand_pred || 'IDLE';
  const handConf = Number(rec.hand_conf || 0);
  $('branch-hand').textContent = `Nhánh tay: ${handPred} (${handConf.toFixed(2)})`;

  const shaking = Boolean(rec.is_shaking);
  const headProb = Number(rec.head_prob || 0);
  const shakeEl = $('branch-shake');
  shakeEl.textContent = shaking ? `Lắc đầu: CÓ (${headProb.toFixed(2)})` : `Lắc đầu: không (${headProb.toFixed(2)})`;
  shakeEl.classList.toggle('on', shaking);

  const histRow = $('history-row');
  const hist = rec.history || [];
  if (!hist.length) {
    histRow.innerHTML = '<span class="hist-empty">Lịch sử câu sẽ hiện ở đây...</span>';
  } else {
    histRow.innerHTML = '';
    for (const item of hist) {
      const chip = document.createElement('span');
      chip.className = 'hist-chip';
      chip.textContent = item;
      histRow.appendChild(chip);
    }
  }
}

function connectWebSocket() {
  clearTimeout(reconnectTimer);
  const proto = location.protocol === 'https:' ? 'wss' : 'ws';
  ws = new WebSocket(`${proto}://${location.host}/ws/live_mirror`);

  ws.onopen = () => {
    const pill = $('conn-pill');
    pill.className = 'status-pill live';
    $('conn-text').textContent = `LIVE · ${renderFps || 60} FPS`;
    engine.enterWebcamMode();
  };

  ws.onmessage = (ev) => {
    const msg = JSON.parse(ev.data);
    if (msg.bones) {
      engine.updateWebcamPose(msg.bones, msg.expressions || {});
    }
    const det = msg.detected || {};
    $('det-pose').classList.toggle('on', Boolean(det.pose));
    $('det-lhand').classList.toggle('on', Boolean(det.leftHand));
    $('det-rhand').classList.toggle('on', Boolean(det.rightHand));
    $('det-face').classList.toggle('on', Boolean(det.face));

    if (typeof msg.mirror === 'boolean') {
      updateMirrorButton(msg.mirror);
    }
    if (msg.recognition) {
      updateRecognitionHUD(msg.recognition);
    }
  };

  ws.onclose = () => {
    const pill = $('conn-pill');
    pill.className = 'status-pill err';
    $('conn-text').textContent = 'Mất kết nối — đang thử lại...';
    reconnectTimer = setTimeout(connectWebSocket, 1200);
  };

  ws.onerror = () => {
    try { ws.close(); } catch {}
  };
}

// Wire controls
$('mode-vrm').addEventListener('click', () => setViewMode('vrm'));
$('mode-skel').addEventListener('click', () => setViewMode('skel'));
$('mode-both').addEventListener('click', () => setViewMode('both'));

$('btn-mirror').addEventListener('click', () => {
  const next = !currentMirror;
  updateMirrorButton(next);
  if (ws && ws.readyState === WebSocket.OPEN) {
    ws.send(JSON.stringify({ mirror: next }));
  }
});

document.querySelectorAll('[data-cam]').forEach((btn) => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('[data-cam]').forEach((b) => b.classList.toggle('active', b === btn));
    engine.setCameraPreset(btn.dataset.cam);
  });
});

$('vrm-file-input').addEventListener('change', async (e) => {
  const file = e.target.files?.[0];
  if (!file) return;
  $('loader').classList.remove('hidden');
  $('loader-text').textContent = `Đang nạp ${file.name}...`;
  try {
    await engine.loadVRM(URL.createObjectURL(file), file.name);
  } catch {
    $('loader').classList.add('hidden');
  }
});

async function init() {
  try {
    const res = await fetch('/api/rest-pose');
    if (res.ok) {
      const restClip = await res.json();
      engine.setRestPose(restClip);
    }
  } catch {
    // fallback to default T/identity pose until first live packet arrives
  }
  await engine.loadVRM('/static/models/Seed-san.vrm', 'Seed-san.vrm');
  engine.enterWebcamMode();
  connectWebSocket();
}

init();
