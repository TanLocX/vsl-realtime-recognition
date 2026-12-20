/**
 * Frontend controller wiring all 4 studio tabs to the FastAPI backend and SignAvatarEngine.
 */

import * as THREE from 'three';
import { SignAvatarEngine } from '/static/avatar_engine.js';

const $ = (id) => document.getElementById(id);

const state = {
  mode: 'vsl', // 'vsl' | 'signed_vi'
  catalog: { total: 0, categories: { custom: [], words: [], numbers: [], alphabet: [] }, gloss_map: {} },
  clipCache: new Map(),
  libFilter: 'all',
  libSearch: '',
  currentTranslation: null,
  activePlayingGloss: null,
  webcamStream: null,
  webcamWs: null,
  webcamTimer: null,
  webcamBusy: false,
  inspectorState: {
    ru_x: 0.05, ru_y: 0.10, ru_z: 1.24,
    rl_y: 0.24,
    rh_x: 0.0, rh_y: 0.0, rh_z: 0.0,
    rf_thumb: 0.15, rf_index: 0.18, rf_middle: 0.24, rf_ring: 0.30, rf_little: 0.34,
    lu_x: 0.05, lu_y: -0.10, lu_z: -1.24,
    ll_y: -0.24,
    lh_x: 0.0, lh_y: 0.0, lh_z: 0.0,
    lf_thumb: 0.15, lf_index: 0.18, lf_middle: 0.24, lf_ring: 0.30, lf_little: 0.34,
    head_x: 0.0, head_y: 0.0, head_z: 0.0,
    ex_happy: 0.0, ex_angry: 0.0, ex_sad: 0.0, ex_surprised: 0.0, ex_aa: 0.0, ex_oh: 0.0,
  },
};

function showToast(msg, isError = false) {
  const el = $('toast');
  el.textContent = msg;
  el.style.borderColor = isError ? 'rgba(251, 113, 133, 0.7)' : 'rgba(56, 189, 248, 0.55)';
  el.classList.remove('hidden');
  clearTimeout(showToast._timer);
  showToast._timer = setTimeout(() => el.classList.add('hidden'), 3200);
}

function setStatePill(label) {
  const pill = $('state-pill');
  pill.textContent = label;
  pill.className = 'state-pill';
  if (label === 'SIGNING') pill.classList.add('state-signing');
  else if (label.includes('SLERP')) pill.classList.add('state-blend');
  else if (label.includes('WEBCAM')) pill.classList.add('state-webcam');
  else pill.classList.add('state-idle');
}

function renderNmmBadges(container, tags) {
  container.innerHTML = '';
  for (const tag of tags || []) {
    const s = document.createElement('span');
    s.className = `nmm-badge ${tag}`;
    s.textContent = tag;
    container.appendChild(s);
  }
}

const engine = new SignAvatarEngine($('canvas-host'), {
  onFPS: (fps) => { $('fps-badge').textContent = `${fps} FPS`; },
  onStateChange: (st) => {
    setStatePill(st);
    if (st === 'IDLE') $('active-banner').classList.add('hidden');
  },
  onVRMLoadProgress: (pct) => { $('loader-text').textContent = `Đang tải Seed-san.vrm... ${pct}%`; },
  onVRMLoaded: ({ label, metaVersion }) => {
    $('viewport-loader').classList.add('hidden');
    showToast(`Đã nạp mô hình ${label} (VRM ${metaVersion}.0)`);
  },
  onVRMError: () => {
    $('viewport-loader').classList.add('hidden');
    showToast('Không tải được file VRM — đã bật chế độ khung xương Debug.', true);
  },
  onSequenceStep: (idx, item) => {
    $('active-banner').classList.remove('hidden');
    $('active-gloss-vi').textContent = item.token?.display_vi || item.clip.display_vi || item.clip.gloss;
    $('active-gloss-id').textContent = item.clip.gloss;
    renderNmmBadges($('active-nmm-row'), item.token?.nmm || item.clip.nmm || []);

    document.querySelectorAll('.gloss-chip').forEach((el, i) => {
      el.classList.toggle('is-active', i === idx);
    });
  },
  onProgress: (p) => {
    $('active-progress-bar').style.width = `${Math.round(p * 100)}%`;
  },
  onSequenceEnd: () => {
    document.querySelectorAll('.gloss-chip').forEach((el) => el.classList.remove('is-active'));
    $('active-progress-bar').style.width = '0%';
    $('active-banner').classList.add('hidden');
  },
});

// ---------------- API Helpers ----------------
async function fetchCatalog() {
  const res = await fetch('/api/catalog');
  if (!res.ok) throw new Error('Không đọc được catalog.');
  state.catalog = await res.json();
  $('lib-total').textContent = String(state.catalog.total);
  renderLibrary();
}

async function fetchClip(gloss, category = null) {
  const cacheKey = `${category || 'auto'}:${gloss}`;
  if (state.clipCache.has(cacheKey)) return state.clipCache.get(cacheKey);
  const url = category ? `/api/clip/${category}/${gloss}` : `/api/clip/by-gloss/${gloss}`;
  const res = await fetch(url);
  if (!res.ok) throw new Error(`Thiếu clip ${gloss}`);
  const data = await res.json();
  state.clipCache.set(cacheKey, data);
  state.clipCache.set(`auto:${gloss}`, data);
  return data;
}

// ---------------- Tab Navigation ----------------
document.querySelectorAll('.tab-btn').forEach((btn) => {
  btn.addEventListener('click', () => {
    const target = btn.dataset.tab;
    document.querySelectorAll('.tab-btn').forEach((b) => b.classList.toggle('active', b === btn));
    document.querySelectorAll('.tab-content').forEach((c) => c.classList.toggle('active', c.id === `tab-${target}`));

    if (target === 'inspector') {
      stopWebcam();
      applyInspectorToEngine();
    } else if (target !== 'capture') {
      stopWebcam();
      if (engine.mode === 'inspector') engine.exitInspectorMode();
    } else {
      if (engine.mode === 'inspector') engine.exitInspectorMode();
    }
  });
});

// ---------------- Camera & View Controls ----------------
document.querySelectorAll('[data-cam]').forEach((btn) => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('[data-cam]').forEach((b) => b.classList.toggle('active', b === btn));
    engine.setCameraPreset(btn.dataset.cam);
  });
});

$('btn-toggle-vrm').addEventListener('click', (e) => {
  const next = !engine.vrmVisible;
  engine.setVRMVisible(next);
  e.currentTarget.classList.toggle('active', next);
});

$('btn-toggle-skel').addEventListener('click', (e) => {
  const next = !engine.debugSkeletonVisible;
  engine.setDebugSkeletonVisible(next);
  e.currentTarget.classList.toggle('active', next);
});

$('vrm-file-input').addEventListener('change', async (e) => {
  const file = e.target.files?.[0];
  if (!file) return;
  const objUrl = URL.createObjectURL(file);
  $('viewport-loader').classList.remove('hidden');
  $('loader-text').textContent = `Đang nạp ${file.name}...`;
  try {
    await engine.loadVRM(objUrl, file.name);
  } catch (err) {
    showToast(`Lỗi nạp VRM: ${err.message}`, true);
  }
});

// ---------------- Tab 1: Translate -> 3D ----------------
document.querySelectorAll('.sample-chip').forEach((chip) => {
  chip.addEventListener('click', () => {
    $('vi-input').value = chip.dataset.text;
    runTranslateAndPlay();
  });
});

document.querySelectorAll('#mode-switch .seg-btn').forEach((btn) => {
  btn.addEventListener('click', () => {
    state.mode = btn.dataset.mode;
    document.querySelectorAll('#mode-switch .seg-btn').forEach((b) => b.classList.toggle('active', b === btn));
    if ($('vi-input').value.trim()) runTranslateAndPlay();
  });
});

$('speed-slider').addEventListener('input', (e) => {
  engine.speed = parseFloat(e.target.value);
  $('speed-val').textContent = `${engine.speed.toFixed(2)}x`;
});

$('blend-slider').addEventListener('input', (e) => {
  engine.blendDuration = parseFloat(e.target.value);
  $('blend-val').textContent = `${engine.blendDuration.toFixed(2)}s`;
});

$('btn-translate-play').addEventListener('click', runTranslateAndPlay);
$('btn-pause').addEventListener('click', () => {
  const paused = engine.togglePause();
  $('btn-pause').textContent = paused ? '▶ Tiếp tục' : '⏸ Tạm dừng';
});
$('btn-replay').addEventListener('click', () => {
  $('btn-pause').textContent = '⏸ Tạm dừng';
  engine.replay();
});

async function runTranslateAndPlay() {
  stopWebcam();
  const text = $('vi-input').value.trim();
  if (!text) return;

  try {
    const res = await fetch('/api/translate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text, mode: state.mode }),
    });
    const data = await res.json();
    state.currentTranslation = data;
    renderTranslation(data);

    const sequence = [];
    for (const tok of data.tokens || []) {
      if (!tok.has_clip) continue;
      const clip = await fetchClip(tok.gloss, tok.category);
      sequence.push({ clip, token: tok });
    }
    if (sequence.length > 0) {
      $('btn-pause').textContent = '⏸ Tạm dừng';
      engine.playSequence(sequence);
    } else {
      showToast('Không có clip 3D khớp với câu vừa nhập.', true);
    }
  } catch (err) {
    showToast(`Lỗi dịch câu: ${err.message}`, true);
  }
}

function renderTranslation(data) {
  const timeline = $('gloss-timeline');
  const rulesEl = $('rules-log');
  const tokens = data.tokens || [];
  $('timeline-count').textContent = `${tokens.length} từ`;

  timeline.innerHTML = '';
  for (const tok of tokens) {
    const chip = document.createElement('button');
    chip.type = 'button';
    chip.className = 'gloss-chip';
    if (tok.source === 'fingerspell') chip.classList.add('is-fs');
    if (!tok.has_clip) chip.classList.add('is-missing');

    chip.innerHTML = `<span class="gc-vi">${tok.display_vi}</span><span class="gc-id">${tok.gloss}</span>`;
    if (tok.nmm && tok.nmm.length) {
      const nRow = document.createElement('div');
      nRow.className = 'gc-nmm';
      renderNmmBadges(nRow, tok.nmm);
      chip.appendChild(nRow);
    }
    chip.addEventListener('click', async () => {
      if (!tok.has_clip) return;
      const clip = await fetchClip(tok.gloss, tok.category);
      engine.playSingleLoop(clip, false);
    });
    timeline.appendChild(chip);
  }

  rulesEl.innerHTML = '';
  const rules = data.rules_applied || [];
  if (!rules.length) {
    rulesEl.innerHTML = '<li class="muted">Không cần áp dụng biến đổi cú pháp thêm (khớp trực tiếp).</li>';
  } else {
    for (const r of rules) {
      const li = document.createElement('li');
      li.textContent = r;
      rulesEl.appendChild(li);
    }
  }
}

// ---------------- Tab 2: Motion Clip Library ----------------
document.querySelectorAll('#lib-filters .filter-pill').forEach((btn) => {
  btn.addEventListener('click', () => {
    state.libFilter = btn.dataset.cat;
    document.querySelectorAll('#lib-filters .filter-pill').forEach((b) => b.classList.toggle('active', b === btn));
    renderLibrary();
  });
});

$('lib-search').addEventListener('input', (e) => {
  state.libSearch = e.target.value.trim().toLowerCase();
  renderLibrary();
});

function renderLibrary() {
  const grid = $('lib-grid');
  grid.innerHTML = '';
  const cats = state.libFilter === 'all' ? ['custom', 'words', 'numbers', 'alphabet'] : [state.libFilter];

  let count = 0;
  for (const cat of cats) {
    const items = state.catalog.categories[cat] || [];
    for (const item of items) {
      const q = state.libSearch;
      if (q && !item.gloss.toLowerCase().includes(q) && !(item.display_vi || '').toLowerCase().includes(q)) {
        continue;
      }
      count += 1;
      const card = document.createElement('button');
      card.type = 'button';
      card.className = 'lib-card';
      if (state.activePlayingGloss === `${cat}:${item.gloss}`) card.classList.add('playing');

      let badgeClass = 'src-proc';
      let badgeTxt = 'Procedural';
      if (item.source === 'mediapipe_holistic_video') {
        badgeClass = 'src-vid';
        badgeTxt = 'MP Video';
      } else if (cat === 'custom') {
        badgeClass = 'src-custom';
        badgeTxt = 'Custom';
      }

      card.innerHTML = `
        <div class="lib-card-top">
          <span class="lib-title">${item.display_vi}</span>
          <span class="src-badge ${badgeClass}">${badgeTxt}</span>
        </div>
        <div class="lib-sub">${item.gloss} · ${item.duration}s (${item.frame_count}f)</div>
      `;
      card.addEventListener('click', async () => {
        stopWebcam();
        state.activePlayingGloss = `${cat}:${item.gloss}`;
        const clip = await fetchClip(item.gloss, cat);
        const loop = $('lib-loop-check').checked;
        engine.playSingleLoop(clip, loop);

        const nmmStr = (item.nmm || []).length ? ` | NMM: ${item.nmm.join(', ')}` : '';
        const srcStr = item.source_video ? ` | Video: ${item.source_video}` : '';
        const hrStr = typeof item.hand_ratio === 'number' ? ` | hand_ratio=${item.hand_ratio}` : '';
        $('lib-info').innerHTML = `<strong>${item.display_vi}</strong> (<code>${item.gloss}</code>) — ${item.duration}s · ${item.frame_count} frame${nmmStr}${srcStr}${hrStr}<br/>${item.description_vi || ''}`;
        renderLibrary();
      });
      grid.appendChild(card);
    }
  }
  if (count === 0) {
    grid.innerHTML = '<div class="empty-msg">Không tìm thấy clip phù hợp.</div>';
  }
}

// ---------------- Tab 3: Live Webcam & Video Extract ----------------
$('btn-webcam-start').addEventListener('click', startWebcam);
$('btn-webcam-stop').addEventListener('click', stopWebcam);

async function startWebcam() {
  if (state.webcamStream) return;
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ video: { width: 320, height: 240 }, audio: false });
    state.webcamStream = stream;
    const video = $('webcam-video');
    video.srcObject = stream;
    $('webcam-pip').classList.remove('hidden');
    $('btn-webcam-start').disabled = true;
    $('btn-webcam-stop').disabled = false;

    const proto = location.protocol === 'https:' ? 'wss' : 'ws';
    const ws = new WebSocket(`${proto}://${location.host}/ws/webcam`);
    state.webcamWs = ws;

    ws.onopen = () => {
      engine.enterWebcamMode();
      showToast('Webcam live đã kết nối MediaPipe Holistic!');
      const canvas = $('webcam-canvas');
      const ctx = canvas.getContext('2d');
      state.webcamTimer = setInterval(() => {
        if (!state.webcamWs || state.webcamWs.readyState !== WebSocket.OPEN || state.webcamBusy) return;
        if (video.readyState < 2) return;
        ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
        const dataUrl = canvas.toDataURL('image/jpeg', 0.65);
        state.webcamBusy = true;
        ws.send(JSON.stringify({ image: dataUrl, mirror: $('webcam-mirror').checked }));
      }, 72); // ~14 FPS
    };

    ws.onmessage = (ev) => {
      state.webcamBusy = false;
      const msg = JSON.parse(ev.data);
      engine.updateWebcamPose(msg.bones, msg.expressions);
      const det = msg.detected || {};
      $('det-pose').classList.toggle('on', Boolean(det.pose));
      $('det-lhand').classList.toggle('on', Boolean(det.leftHand));
      $('det-rhand').classList.toggle('on', Boolean(det.rightHand));
      $('det-face').classList.toggle('on', Boolean(det.face));
    };

    ws.onclose = () => { stopWebcam(); };
    ws.onerror = () => {
      showToast('Lỗi WebSocket webcam.', true);
      stopWebcam();
    };
  } catch (err) {
    showToast(`Không mở được webcam: ${err.message}`, true);
  }
}

function stopWebcam() {
  if (state.webcamTimer) {
    clearInterval(state.webcamTimer);
    state.webcamTimer = null;
  }
  state.webcamBusy = false;
  if (state.webcamWs) {
    const ws = state.webcamWs;
    state.webcamWs = null;
    try { ws.close(); } catch {}
  }
  if (state.webcamStream) {
    state.webcamStream.getTracks().forEach((t) => t.stop());
    state.webcamStream = null;
  }
  $('webcam-pip').classList.add('hidden');
  $('btn-webcam-start').disabled = false;
  $('btn-webcam-stop').disabled = true;
  ['det-pose', 'det-lhand', 'det-rhand', 'det-face'].forEach((id) => $(id).classList.remove('on'));
  engine.exitWebcamMode();
}

$('video-extract-form').addEventListener('submit', async (e) => {
  e.preventDefault();
  const file = $('video-file-input').files?.[0];
  if (!file) {
    showToast('Vui lòng chọn 1 file video MP4/WebM.', true);
    return;
  }
  stopWebcam();
  const btn = $('btn-extract-video');
  btn.disabled = true;
  btn.textContent = 'Đang trích xuất bằng MediaPipe Holistic...';
  $('video-extract-status').textContent = `Đang xử lý ${file.name}...`;

  try {
    const fd = new FormData();
    fd.append('video', file);
    fd.append('gloss', $('video-gloss-input').value.trim() || 'video_thu_nghiem');
    fd.append('display_vi', $('video-vi-input').value.trim() || 'Video thử nghiệm');
    fd.append('save', $('video-save-check').checked ? 'true' : 'false');

    const res = await fetch('/api/extract-video', { method: 'POST', body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || 'Extract failed');

    const s = data.summary;
    $('video-extract-status').innerHTML = `✅ Đã trích xuất <strong>${s.display_vi}</strong> (<code>${s.gloss}</code>) · ${s.frame_count} frame · ${s.duration}s · hand_ratio=${s.hand_ratio}` + (data.saved ? '<br/>Đã lưu vào <code>motion_clips/custom/</code>.' : '');
    if (data.saved) {
      state.clipCache.delete(`custom:${s.gloss}`);
      state.clipCache.delete(`auto:${s.gloss}`);
      await fetchCatalog();
    }
    engine.playSingleLoop(data.clip, true);
    showToast(`Đã trích xuất xong ${s.gloss}!`);
  } catch (err) {
    $('video-extract-status').textContent = `❌ Lỗi: ${err.message}`;
    showToast(`Lỗi trích xuất: ${err.message}`, true);
  } finally {
    btn.disabled = false;
    btn.textContent = '⚡ Trích xuất & Xem 3D';
  }
});

// ---------------- Tab 4: Bone & NMM Inspector ----------------
const INSPECTOR_GROUPS = [
  {
    title: 'Tay phải — Cánh tay & Cổ tay (radian)',
    sliders: [
      { key: 'ru_x', label: 'UpperArm X', min: -2.0, max: 1.5, step: 0.02 },
      { key: 'ru_y', label: 'UpperArm Y', min: -1.5, max: 1.8, step: 0.02 },
      { key: 'ru_z', label: 'UpperArm Z', min: -0.6, max: 1.6, step: 0.02 },
      { key: 'rl_y', label: 'LowerArm Bend', min: 0.0, max: 2.35, step: 0.02 },
      { key: 'rh_x', label: 'Wrist X', min: -1.2, max: 1.2, step: 0.02 },
      { key: 'rh_y', label: 'Wrist Y', min: -1.2, max: 1.2, step: 0.02 },
      { key: 'rh_z', label: 'Wrist Z', min: -1.2, max: 1.2, step: 0.02 },
    ],
  },
  {
    title: 'Tay phải — Độ gập 5 ngón tay',
    sliders: [
      { key: 'rf_thumb', label: 'Ngón cái', min: -0.2, max: 1.2, step: 0.02 },
      { key: 'rf_index', label: 'Ngón trỏ', min: 0.0, max: 1.5, step: 0.02 },
      { key: 'rf_middle', label: 'Ngón giữa', min: 0.0, max: 1.5, step: 0.02 },
      { key: 'rf_ring', label: 'Áp út', min: 0.0, max: 1.5, step: 0.02 },
      { key: 'rf_little', label: 'Ngón út', min: 0.0, max: 1.5, step: 0.02 },
    ],
  },
  {
    title: 'Tay trái — Cánh tay & 5 ngón tay',
    sliders: [
      { key: 'lu_x', label: 'UpperArm X', min: -2.0, max: 1.5, step: 0.02 },
      { key: 'lu_y', label: 'UpperArm Y', min: -1.8, max: 1.5, step: 0.02 },
      { key: 'lu_z', label: 'UpperArm Z', min: -1.6, max: 0.6, step: 0.02 },
      { key: 'll_y', label: 'LowerArm Bend', min: -2.35, max: 0.0, step: 0.02 },
      { key: 'lh_z', label: 'Wrist Z', min: -1.2, max: 1.2, step: 0.02 },
      { key: 'lf_thumb', label: 'Ngón cái', min: -0.2, max: 1.2, step: 0.02 },
      { key: 'lf_index', label: 'Ngón trỏ', min: 0.0, max: 1.5, step: 0.02 },
      { key: 'lf_middle', label: 'Ngón giữa', min: 0.0, max: 1.5, step: 0.02 },
      { key: 'lf_ring', label: 'Áp út', min: 0.0, max: 1.5, step: 0.02 },
      { key: 'lf_little', label: 'Ngón út', min: 0.0, max: 1.5, step: 0.02 },
    ],
  },
  {
    title: 'Đầu & Biểu cảm khuôn mặt (NMM)',
    sliders: [
      { key: 'head_x', label: 'Head Pitch (Gật)', min: -0.5, max: 0.5, step: 0.02 },
      { key: 'head_y', label: 'Head Yaw (Lắc)', min: -0.7, max: 0.7, step: 0.02 },
      { key: 'head_z', label: 'Head Roll (Nghiêng)', min: -0.45, max: 0.45, step: 0.02 },
      { key: 'ex_happy', label: 'Happy (Cười)', min: 0, max: 1, step: 0.02 },
      { key: 'ex_angry', label: 'Angry (Nhíu mày)', min: 0, max: 1, step: 0.02 },
      { key: 'ex_sad', label: 'Sad (Buồn)', min: 0, max: 1, step: 0.02 },
      { key: 'ex_surprised', label: 'Surprised (Nhướng)', min: 0, max: 1, step: 0.02 },
      { key: 'ex_aa', label: 'Viseme AA', min: 0, max: 1, step: 0.02 },
      { key: 'ex_oh', label: 'Viseme OH', min: 0, max: 1, step: 0.02 },
    ],
  },
];

function qXYZ(rx, ry, rz) {
  const q = new THREE.Quaternion().setFromEuler(new THREE.Euler(rx, ry, rz, 'XYZ')).normalize();
  return [Number(q.x.toFixed(6)), Number(q.y.toFixed(6)), Number(q.z.toFixed(6)), Number(q.w.toFixed(6))];
}

function buildInspectorPose() {
  const s = state.inspectorState;
  const bones = {
    spine: [0, 0, 0, 1],
    chest: [0, 0, 0, 1],
    neck: [0, 0, 0, 1],
    head: qXYZ(s.head_x, s.head_y, s.head_z),
    rightUpperArm: qXYZ(s.ru_x, s.ru_y, s.ru_z),
    rightLowerArm: qXYZ(0, s.rl_y, 0),
    rightHand: qXYZ(s.rh_x, s.rh_y, s.rh_z),
    leftUpperArm: qXYZ(s.lu_x, s.lu_y, s.lu_z),
    leftLowerArm: qXYZ(0, s.ll_y, 0),
    leftHand: qXYZ(s.lh_x, s.lh_y, s.lh_z),
  };

  const applyFinger = (prefix, sign, keyBase, name) => {
    const c = s[`${keyBase}_${name.toLowerCase()}`];
    if (name === 'Thumb') {
      bones[`${prefix}ThumbMetacarpal`] = qXYZ(c * 0.45, -sign * c * 0.55, sign * c * 0.15);
      bones[`${prefix}ThumbProximal`] = qXYZ(c * 0.55, -sign * c * 0.28, sign * c * 0.12);
      bones[`${prefix}ThumbDistal`] = qXYZ(c * 0.60, -sign * c * 0.20, 0);
    } else {
      bones[`${prefix}${name}Proximal`] = qXYZ(0, 0, sign * c);
      bones[`${prefix}${name}Intermediate`] = qXYZ(0, 0, sign * Math.min(1.5, c * 1.12));
      bones[`${prefix}${name}Distal`] = qXYZ(0, 0, sign * Math.min(1.2, c * 0.78));
    }
  };

  for (const f of ['Thumb', 'Index', 'Middle', 'Ring', 'Little']) {
    applyFinger('right', 1, 'rf', f);
    applyFinger('left', -1, 'lf', f);
  }

  const expressions = {
    happy: s.ex_happy,
    angry: s.ex_angry,
    sad: s.ex_sad,
    surprised: s.ex_surprised,
    aa: s.ex_aa,
    oh: s.ex_oh,
  };
  return { bones, expressions };
}

function applyInspectorToEngine() {
  const { bones, expressions } = buildInspectorPose();
  engine.enterInspectorMode(bones, expressions);
}

function renderInspectorUI() {
  const host = $('inspector-sliders');
  host.innerHTML = '';
  for (const grp of INSPECTOR_GROUPS) {
    const box = document.createElement('div');
    box.className = 'ins-group';
    const title = document.createElement('div');
    title.className = 'ins-group-title';
    title.textContent = grp.title;
    box.appendChild(title);

    for (const sl of grp.sliders) {
      const row = document.createElement('div');
      row.className = 'ins-row';
      const val = state.inspectorState[sl.key];
      row.innerHTML = `<span>${sl.label}</span><input type="range" data-ins="${sl.key}" min="${sl.min}" max="${sl.max}" step="${sl.step}" value="${val}" /><span class="ins-val" id="val-${sl.key}">${val.toFixed(2)}</span>`;
      const input = row.querySelector('input');
      input.addEventListener('input', (e) => {
        const v = parseFloat(e.target.value);
        state.inspectorState[sl.key] = v;
        $(`val-${sl.key}`).textContent = v.toFixed(2);
        applyInspectorToEngine();
      });
      box.appendChild(row);
    }
    host.appendChild(box);
  }
}

function syncInspectorSliders() {
  for (const [k, v] of Object.entries(state.inspectorState)) {
    const inp = document.querySelector(`[data-ins="${k}"]`);
    const out = $(`val-${k}`);
    if (inp) inp.value = String(v);
    if (out) out.textContent = v.toFixed(2);
  }
  applyInspectorToEngine();
}

$('btn-pose-rest').addEventListener('click', () => {
  Object.assign(state.inspectorState, {
    ru_x: 0.05, ru_y: 0.10, ru_z: 1.24, rl_y: 0.24, rh_x: 0, rh_y: 0, rh_z: 0,
    rf_thumb: 0.15, rf_index: 0.18, rf_middle: 0.24, rf_ring: 0.30, rf_little: 0.34,
    lu_x: 0.05, lu_y: -0.10, lu_z: -1.24, ll_y: -0.24, lh_x: 0, lh_y: 0, lh_z: 0,
    lf_thumb: 0.15, lf_index: 0.18, lf_middle: 0.24, lf_ring: 0.30, lf_little: 0.34,
    head_x: 0, head_y: 0, head_z: 0,
    ex_happy: 0, ex_angry: 0, ex_sad: 0, ex_surprised: 0, ex_aa: 0, ex_oh: 0,
  });
  syncInspectorSliders();
});

$('btn-pose-tpose').addEventListener('click', () => {
  for (const k of Object.keys(state.inspectorState)) state.inspectorState[k] = 0;
  syncInspectorSliders();
});

$('btn-copy-pose').addEventListener('click', async () => {
  const snap = engine.getCurrentPoseSnapshot();
  await navigator.clipboard.writeText(JSON.stringify(snap, null, 2));
  showToast('Đã copy JSON tư thế khớp vào clipboard!');
});

$('btn-save-pose').addEventListener('click', async () => {
  const gloss = $('save-pose-gloss').value.trim() || 'custom_pose';
  const displayVi = $('save-pose-vi').value.trim() || gloss;
  const { bones, expressions } = buildInspectorPose();
  const nmm = [];
  if (expressions.happy >= 0.4) nmm.push('SMILE');
  if (expressions.surprised >= 0.4) nmm.push('BROW_UP');
  if (expressions.angry >= 0.35) nmm.push('BROW_DOWN');
  if (expressions.sad >= 0.4) nmm.push('SAD');

  try {
    const res = await fetch('/api/save-pose', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ gloss, display_vi: displayVi, bones, expressions, nmm }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || 'Save failed');
    state.clipCache.delete(`custom:${data.gloss}`);
    state.clipCache.delete(`auto:${data.gloss}`);
    await fetchCatalog();
    showToast(`Đã lưu Gloss tùy chỉnh '${data.gloss}' vào kho động tác!`);
  } catch (err) {
    showToast(`Lỗi lưu dáng: ${err.message}`, true);
  }
});

// ---------------- Bootstrap ----------------
async function init() {
  renderInspectorUI();
  await fetchCatalog();
  try {
    const restClip = await fetchClip('rest', 'words');
    engine.setRestPose(restClip);
  } catch {
    // non-fatal
  }
  await engine.loadVRM('/static/models/Seed-san.vrm', 'Seed-san.vrm');
}

init();
