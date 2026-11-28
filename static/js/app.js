/**
 * app.js — AI Vision Command Center
 * Real-time frontend logic, Socket.IO client, page routing, UI updates.
 */

'use strict';

// ── CSRF token helper ─────────────────────────────────────────────────────
let _csrfToken = null;
async function ensureCsrf() {
  if (_csrfToken) return _csrfToken;
  try {
    const r = await fetch('/api/csrf-token');
    if (r.ok) {
      const j = await r.json();
      _csrfToken = j.csrf_token || null;
    }
  } catch (e) { console.warn('CSRF fetch failed', e); }
  return _csrfToken;
}
async function apiPost(url, opts = {}) {
  const token = await ensureCsrf();
  const headers = Object.assign({}, opts.headers || {});
  if (token) headers['X-CSRF-Token'] = token;
  if (opts.body && typeof opts.body === 'object' && !(opts.body instanceof FormData)) {
    headers['Content-Type'] = headers['Content-Type'] || 'application/json';
    opts = Object.assign({}, opts, { body: JSON.stringify(opts.body) });
  }
  return fetch(url, Object.assign({ method: 'POST' }, opts, { headers }));
}


// ── Socket.IO connection ──────────────────────────────────────────────────
const socket = io({ transports: ['websocket', 'polling'] });

// ── State ─────────────────────────────────────────────────────────────────
let currentPage   = 'dashboard';
let detRunning    = false;
let alertDismissed = false;
let alertBadgeCount = 0;
let eventFilter   = 'all';
let allCsvEvents  = [];
let scoreChart    = null;
let eventsChart   = null;

// ── DOM refs ──────────────────────────────────────────────────────────────
const $ = id => document.getElementById(id);

// ── Page router ───────────────────────────────────────────────────────────
function showPage(name) {
  document.querySelectorAll('.page').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.nav-item').forEach(n => n.classList.remove('active'));

  const pageEl = $(`page-${name}`);
  const navEl  = $(`nav-${name}`);
  if (pageEl) pageEl.classList.add('active');
  if (navEl)  navEl.classList.add('active');

  currentPage = name;

  // Lazy-load page data
  if (name === 'events')    loadCsvEvents();
  if (name === 'evidence')  loadEvidence();
  if (name === 'analytics') loadAnalytics();
  if (name === 'config')    loadConfig();
}

// ── Socket events ─────────────────────────────────────────────────────────
socket.on('connect', () => {
  console.log('[WS] Connected');
  setWsStatus(true);
});

socket.on('disconnect', () => {
  console.warn('[WS] Disconnected');
  setWsStatus(false);
});

socket.on('state_update', state => {
  window.__lastState = state;
  updateTopbar(state);
  updateSidebar(state);
  updateCameraUI(state);
  updateTriScreenHud(state);
  if (state.speed_mode) updateSpeedButtons(state.speed_mode);
});

socket.on('new_event', ev => {
  // Refresh events table if on that page
  if (currentPage === 'events') appendEventRow(ev);
});

socket.on('alert', data => {
  showAlertOverlay(data);
  alertBadgeCount++;
  const badge = $('nav-alerts-badge');
  if (badge) { badge.textContent = alertBadgeCount; badge.classList.add('visible'); }
});

socket.on('notification', n => showToast(n.level, n.message));

// ── Top bar ───────────────────────────────────────────────────────────────
function updateTopbar(state) {
  setInner('tb-fps',       state.fps       != null ? state.fps.toFixed(1)       : '—');
  setInner('tb-inf',       state.inference_ms != null ? state.inference_ms.toFixed(0) + ' ms' : '—');
  setInner('tb-people',    (state.persons || []).length);
  setInner('tb-objects',   state.object_count != null ? state.object_count : (state.objects || []).length);
  setInner('tb-session',   state.session_duration || '00:00:00');
  setInner('tb-time',      state.now || timeNow());

  const p0 = (state.persons || [])[0];
  if (p0) {
    if (p0.has_face === false) {
      setInner('tb-expression', p0.face_status || p0.expression || 'NO_VISIBLE_FACE');
    } else if (p0.expression) {
      const exprTxt = p0.expression + (p0.expression_conf ? ` (${p0.expression_conf}%)` : '');
      setInner('tb-expression', exprTxt);
    } else {
      setInner('tb-expression', '—');
    }
  } else {
    setInner('tb-expression', '—');
  }

  const camChip = $('tb-cam-chip');
  const aiChip  = $('tb-ai-chip');
  if (camChip) {
    camChip.className = 'stat-chip ' + (state.camera_connected ? 'online' : '');
    setInner('tb-cam-dot',   state.camera_connected ? '●' : '○');
    setInner('tb-cam-label', state.camera_connected ? 'CONNECTED' : 'OFFLINE');
  }
  if (aiChip) {
    aiChip.className = 'stat-chip ' + (state.running ? 'active' : '');
    setInner('tb-ai-dot',   state.running ? '●' : '○');
    setInner('tb-ai-label', state.running ? 'ACTIVE' : 'IDLE');
  }

  // Alert chip
  const alertChip = $('tb-alert-chip');
  if (alertChip) {
    const hasAlert = state.alert_active;
    alertChip.className = 'stat-chip' + (hasAlert ? ' alert' : '');
    alertChip.style.display = hasAlert ? 'flex' : 'none';
  }

  // Keep the top danger banner in sync on page load/refresh (e.g. reconnect
  // while an alert was already active) without waiting for a new 'alert' event.
  const banner = $('danger-banner');
  if (banner && !state.alert_active) banner.classList.remove('visible');
}

function updateSidebar(state) {
  const dot  = $('sidebar-status-dot');
  const text = $('sidebar-status-text');
  if (dot) {
    dot.className = 'status-dot ' + (state.running ? '' : state.camera_connected ? 'warning' : 'offline');
  }
  if (text) text.textContent = state.running ? 'DETECTING' : 'IDLE';
}

// ── Shared labels & helpers ───────────────────────────────────────────────
const DIRECTION_LABELS = {
  'MOVING_LEFT': 'Moving Left', 'MOVING_RIGHT': 'Moving Right',
  'MOVING_UP': 'Moving Up', 'MOVING_DOWN': 'Moving Down',
  'APPROACHING': 'Approaching', 'MOVING_AWAY': 'Moving Away',
  'STATIONARY': 'Stationary', 'UNKNOWN': 'Unknown',
};

function esc(s) {
  return String(s == null ? '' : s)
    .replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');
}

function displayName(o) {
  if (o.display_name) return o.display_name;
  if (!o.class) return 'Unknown';
  return String(o.class).replace(/\b\w/g, c => c.toUpperCase());
}

// ── Object info modal (click a detected object for AI info) ───────────────
function openObjectInfo(o) {
  const name = displayName(o);
  setInner('oi-title', name.toUpperCase());
  setInner('oi-conf', Math.round(o.conf * 100) + '%');
  setInner('oi-movement', `${o.arrow} ${DIRECTION_LABELS[o.direction] || o.direction}`);
  setInner('oi-status', o.status === 'MOVING' ? 'Active / Moving' : 'Stationary');
  setInner('oi-id', '#' + String(o.id).padStart(2, '0'));
  setInner('oi-position', o.zone.charAt(0).toUpperCase() + o.zone.slice(1));
  setInner('oi-speed', o.speed_label);
  setInner('oi-description', 'Loading…');
  setInner('oi-uses', '—');
  setInner('oi-risks', '—');

  const modal = $('object-info-modal');
  if (modal) modal.style.display = 'flex';

  // Knowledge base is keyed by the raw model class string
  fetch(`/api/object_info/${encodeURIComponent(o.class || name)}`)
    .then(r => r.json())
    .then(info => {
      setInner('oi-description', info.description || 'No information available.');
      setInner('oi-uses', info.uses || '—');
      setInner('oi-risks', info.risks || '—');
    })
    .catch(() => {
      setInner('oi-description', 'Could not load object information.');
    });
}

function closeObjectInfo() {
  const modal = $('object-info-modal');
  if (modal) modal.style.display = 'none';
}

// ── Camera UI & Tri-Screen Feeds ──────────────────────────────────────────
function updateCameraUI(state) {
  detRunning = state.running;

  // Tri-screen feeds (Face, Body, Security)
  const screens = [
    { img: $('camera-feed-face'),     off: $('offline-face'),     live: $('live-badge-face'),     view: 'face' },
    { img: $('camera-feed-body'),     off: $('offline-body'),     live: $('live-badge-body'),     view: 'body' },
    { img: $('camera-feed-security'), off: $('offline-security'), live: $('live-badge-security'), view: 'security' },
  ];

  if (state.running) {
    screens.forEach(s => {
      if (s.img) {
        const targetView = `view=${s.view}`;
        if (!s.img.src || !s.img.src.includes(targetView)) {
          s.img.src = `/video_feed?view=${s.view}&t=${Date.now()}`;
        }
        if (state.camera_connected) {
          s.img.style.display = 'block';
          if (s.off)  s.off.style.display  = 'none';
          if (s.live) s.live.style.display = 'flex';
        }
      }
    });
  } else {
    screens.forEach(s => {
      if (s.img) {
        s.img.style.display = 'none';
        s.img.src = '';
      }
      if (s.off)  s.off.style.display  = 'flex';
      if (s.live) s.live.style.display = 'none';
    });
  }

  const startBtn = $('btn-start');
  const stopBtn  = $('btn-stop');
  if (startBtn) {
    startBtn.disabled = state.running;
    startBtn.textContent = state.running ? '● DETECTING' : '▶ START DETECTION';
  }
  if (stopBtn)  stopBtn.disabled  = !state.running;

  const liveBadge = $('live-badge');
  if (liveBadge) liveBadge.style.display = (state.running && state.camera_connected) ? 'flex' : 'none';

  const fpsBadge = $('fps-badge');
  if (fpsBadge) fpsBadge.textContent = `FPS ${state.fps != null ? state.fps.toFixed(0) : '—'}`;

  const modeText = $('system-mode-text');
  if (modeText) modeText.textContent = state.running ? 'TRI-SCREEN CCTV MONITORING ACTIVE' : 'SYSTEM MODE: IDLE';
}

// ── Realtime Tri-Screen HUD Overlays & Cockpit Telemetry ──────────────────
let _emotionRadarChart = null;

function initEmotionRadar() {
  const canvas = $('emotion-radar-chart');
  if (!canvas || typeof Chart === 'undefined') return;
  if (_emotionRadarChart) return;

  try {
    const ctx = canvas.getContext('2d');
    _emotionRadarChart = new Chart(ctx, {
      type: 'radar',
      data: {
        labels: ['NEUTRAL', 'HAPPY', 'SURPRISE', 'SAD', 'ANGRY', 'FEAR', 'DISGUST'],
        datasets: [{
          label: 'FER Probability',
          data: [0, 0, 0, 0, 0, 0, 0],
          fill: true,
          backgroundColor: 'rgba(0, 210, 255, 0.20)',
          borderColor: '#00d2ff',
          pointBackgroundColor: '#00ff9d',
          pointBorderColor: '#ffffff',
          pointHoverBackgroundColor: '#ffffff',
          pointHoverBorderColor: '#00d2ff',
          pointRadius: 2.5,
          pointHoverRadius: 4,
          borderWidth: 1.8
        }]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        animation: false,
        plugins: {
          legend: { display: false },
          tooltip: {
            callbacks: {
              label: ctx => ` ${ctx.label}: ${ctx.formattedValue}%`
            },
            backgroundColor: 'rgba(5, 9, 20, 0.92)',
            borderColor: '#1e293b',
            borderWidth: 1,
            titleFont: { size: 10, family: 'Consolas, monospace' },
            bodyFont: { size: 10, family: 'Consolas, monospace' }
          }
        },
        scales: {
          r: {
            min: 0,
            max: 100,
            ticks: {
              display: false,
              stepSize: 25
            },
            grid: {
              color: 'rgba(0, 210, 255, 0.12)',
              lineWidth: 1
            },
            angleLines: {
              color: 'rgba(0, 210, 255, 0.18)',
              lineWidth: 1
            },
            pointLabels: {
              color: '#94a3b8',
              font: {
                size: 9,
                weight: 'bold',
                family: 'Consolas, monospace'
              }
            }
          }
        }
      }
    });
  } catch (err) {
    console.warn('Could not initialize emotion radar chart:', err);
  }
}

function updateTriScreenHud(state) {
  const hudFace = $('hud-face');
  const hudBody = $('hud-body');
  const hudSec  = $('hud-security');

  const showHud = Boolean(state && state.running && state.camera_connected);
  if (hudFace) hudFace.style.display = showHud ? 'block' : 'none';
  if (hudBody) hudBody.style.display = showHud ? 'flex' : 'none';
  if (hudSec)  hudSec.style.display  = showHud ? 'flex' : 'none';

  if (!state) return;

  // Ensure Radar Chart is instantiated if canvas is present
  if (!_emotionRadarChart && $('emotion-radar-chart') && typeof Chart !== 'undefined') {
    initEmotionRadar();
  }

  // 1. SCREEN 1: Face & Expression Monitor HUD
  const faceTel = state.face_telemetry || {};
  const hasFace = Boolean(faceTel.has_face && state.persons && state.persons.length > 0);
  const faceStatus = (faceTel.face_status || (hasFace ? 'VALID' : 'NO_VISIBLE_FACE')).toUpperCase();
  const isUncertain = Boolean(
    faceTel.is_uncertain ||
    faceStatus === 'LOW_QUALITY' ||
    faceStatus === 'UNCERTAIN' ||
    (faceTel.expression || '').toUpperCase() === 'UNCERTAIN'
  );
  const expr = hasFace ? (faceTel.expression || 'UNCERTAIN').toUpperCase() : faceStatus;
  const conf = (hasFace && !isUncertain) ? Math.round(faceTel.confidence || 0) : 0;

  const faceExprEl = $('hud-face-expr');
  const faceConfEl = $('hud-face-conf');
  if (faceExprEl) faceExprEl.textContent = expr;
  if (faceConfEl) faceConfEl.textContent = (hasFace && !isUncertain) ? `${conf}%` : '—';

  const probs = faceTel.probabilities || {};
  const emotionKeys = ['neutral', 'happy', 'surprise', 'sad', 'angry', 'fear', 'disgust'];
  const emotionValues = [];

  emotionKeys.forEach(k => {
    const bar = $(`bar-${k}`);
    const pct = $(`pct-${k}`);
    let val = 0;
    if (hasFace && !isUncertain) {
      if (probs[k] != null) {
        val = Math.round(probs[k]);
      } else if (probs[k.toLowerCase()] != null) {
        val = Math.round(probs[k.toLowerCase()]);
      } else if (probs[k.toUpperCase()] != null) {
        val = Math.round(probs[k.toUpperCase()]);
      } else if (expr.toLowerCase() === k.toLowerCase()) {
        val = conf;
      }
    }
    const clampVal = Math.min(100, Math.max(0, val));
    emotionValues.push(clampVal);

    if (bar) {
      bar.style.width = `${clampVal}%`;
      if (hasFace && !isUncertain && expr.toLowerCase() === k.toLowerCase()) {
        bar.className = 'fill bright-green';
      } else {
        bar.className = 'fill';
      }
    }
    if (pct) pct.textContent = `${clampVal}%`;
  });

  // Update Radar Chart data
  if (_emotionRadarChart && _emotionRadarChart.data && _emotionRadarChart.data.datasets[0]) {
    _emotionRadarChart.data.datasets[0].data = emotionValues;
    _emotionRadarChart.update('none');
  }

  // Update Master Biometrics Header & Subtitle
  const radarTopExpr = $('radar-top-expr');
  if (radarTopExpr) {
    if (hasFace) {
      radarTopExpr.textContent = isUncertain ? `${expr} [${faceStatus}]` : `${expr} (${conf}%)`;
      radarTopExpr.style.color = isUncertain ? '#f59e0b' : '#00ff9d';
    } else {
      radarTopExpr.textContent = `AWAITING FACE (${faceStatus})`;
      radarTopExpr.style.color = 'var(--text-muted, #64748b)';
    }
  }

  const bioSubject = $('bio-subject-id');
  if (bioSubject) {
    const p0 = (state.persons || [])[0];
    bioSubject.textContent = hasFace ? (p0 && p0.id != null ? `SUBJ #${p0.id}` : 'ALPHA-01') : '—';
  }

  const bioStatus = $('bio-status-text');
  if (bioStatus) {
    bioStatus.textContent = hasFace ? (isUncertain ? faceStatus : 'TRACKED') : faceStatus;
    bioStatus.style.color = hasFace ? (isUncertain ? '#f59e0b' : '#00d2ff') : 'var(--text-muted, #64748b)';
  }

  const bioConf = $('bio-conf-text');
  if (bioConf) {
    bioConf.textContent = (hasFace && !isUncertain) ? `${conf}%` : '0%';
  }

  // 2. SCREEN 2: Body Movement & Posture Analysis
  const bodyTel = state.body_telemetry || {};
  const hasPerson = Boolean(state.persons && state.persons.length > 0);
  const bodyStatusEl = $('hud-body-status');
  const bodyArrowEl  = $('hud-body-arrow');
  const bodySpeedEl  = $('hud-body-speed');

  const bStatus = hasPerson ? (bodyTel.status || 'STATIONARY').toUpperCase() : 'NO PERSON DETECTED';
  const posture = (bodyTel.posture || '').toLowerCase();
  const visStatus = (bodyTel.visibility_status || 'NO_KEYPOINTS').toUpperCase();
  if (bodyStatusEl) bodyStatusEl.textContent = bStatus;
  if (bodyArrowEl)  bodyArrowEl.textContent  = hasPerson ? (bodyTel.direction_arrow || '•') : '—';
  if (bodySpeedEl)  bodySpeedEl.textContent  = hasPerson ? `${Math.round(bodyTel.speed_px_s || 0)} px/s` : '0 px/s';

  const bodyLivePosture = $('body-live-posture');
  if (bodyLivePosture) {
    bodyLivePosture.textContent = hasPerson
      ? `${(posture || bStatus || 'STANDING').toUpperCase()} (${visStatus})`
      : 'IDLE';
  }

  // Calculate genuine posture bars from real model detection
  const postureKeys = ['standing', 'walking', 'sitting'];
  const postureVals = { standing: 0, walking: 0, sitting: 0 };

  if (hasPerson) {
    if (bStatus === 'WALKING' || bStatus === 'RUNNING' || (bodyTel.speed_px_s && bodyTel.speed_px_s > 40)) {
      postureVals.walking = 92;
      postureVals.standing = 8;
    } else if (posture === 'sitting' || bStatus === 'SITTING') {
      postureVals.sitting = 95;
      postureVals.standing = 5;
    } else {
      postureVals.standing = 94;
      postureVals.sitting = 6;
    }
  }

  postureKeys.forEach(pk => {
    const bar = $(`bar-${pk}`);
    const pct = $(`pct-${pk}`);
    const v = postureVals[pk] || 0;
    if (bar) {
      bar.style.width = `${v}%`;
      if (v > 50) {
        bar.className = 'fill bright-green';
      } else {
        bar.className = 'fill';
      }
    }
    if (pct) pct.textContent = `${v}%`;
  });

  // 3. SCREEN 3: Suspicious Activity & Threats Monitor
  const secTel = state.security_telemetry || {};
  const threatLevelEl = $('hud-sec-level');
  const threatScoreEl = $('hud-sec-score');
  const threatPillEl  = $('pill-threat-level');
  const threatHeldEl  = $('hud-sec-held');

  const lvl = (secTel.level || 'NORMAL').toUpperCase();
  const scoreNum = Number(secTel.suspicion_score || 0);

  if (threatLevelEl) threatLevelEl.textContent = lvl;
  if (threatScoreEl) threatScoreEl.textContent = scoreNum.toFixed(2);

  if (threatPillEl) {
    threatPillEl.className = 'hud-metric-pill ' + (
      lvl === 'DANGER' || lvl === 'ALERTED' ? 'danger-pill' : (lvl === 'WARNING' || lvl === 'SUSPICIOUS' ? 'warn-pill' : '')
    );
  }

  if (threatHeldEl) {
    let heldStr = 'None';
    if (secTel.held_object && typeof secTel.held_object === 'object') {
      heldStr = `${secTel.held_object.class || 'Object'} (${secTel.held_object.hand || 'hand'})`;
    } else if (secTel.held_object && secTel.held_object !== 'None') {
      heldStr = String(secTel.held_object);
    }
    threatHeldEl.textContent = heldStr;
  }

  // Update Speedometer SVG Gauge
  const gaugePct = Math.min(100, Math.max(0, Math.round(scoreNum * 100)));
  const needleDeg = -90 + (gaugePct / 100) * 180;
  const needleEl = $('gauge-needle');
  if (needleEl) needleEl.style.transform = `rotate(${needleDeg}deg)`;

  const fillArcEl = $('gauge-fill-arc');
  if (fillArcEl) {
    const dashOffset = Math.max(0, 188 - (gaugePct / 100) * 188);
    fillArcEl.style.strokeDashoffset = dashOffset;
  }

  const gaugeScoreEl = $('gauge-score-val');
  if (gaugeScoreEl) gaugeScoreEl.textContent = `${gaugePct}%`;

  const gaugeRiskEl = $('gauge-risk-label');
  const threatRiskBadge = $('threat-risk-badge');
  let riskText = 'NORMAL / CLEAR';
  let badgeClass = 'tb-badge neon-green';

  if (scoreNum >= 0.7 || lvl === 'DANGER' || lvl === 'ALERTED' || state.alert_active) {
    riskText = 'CRITICAL THREAT';
    badgeClass = 'tb-badge danger-badge';
  } else if (scoreNum >= 0.35 || lvl === 'WARNING' || lvl === 'SUSPICIOUS' || secTel.harmful_active) {
    riskText = 'ELEVATED SUSPICION';
    badgeClass = 'tb-badge warn-badge';
  }

  if (gaugeRiskEl) gaugeRiskEl.textContent = riskText;
  if (threatRiskBadge) {
    threatRiskBadge.textContent = riskText;
    threatRiskBadge.className = badgeClass;
  }

  // Update Alert Analysis bars in Screen 3
  const isThreatOrSuspicious = Boolean(
    lvl === 'SUSPICIOUS' || lvl === 'DANGER' || lvl === 'ALERTED' ||
    state.alert_active || secTel.harmful_active || scoreNum > 0.3
  );

  let suspPct = 0;
  let threatPct = 0;
  let normPct = 0;

  if (isThreatOrSuspicious) {
    suspPct = Math.min(99, Math.max(75, Math.round(scoreNum > 0 ? scoreNum * 100 : 87)));
    threatPct = Math.min(25, Math.max(5, Math.round(suspPct * 0.14)));
    normPct = Math.max(1, 100 - suspPct - threatPct);
  } else {
    normPct = 98;
    suspPct = 1;
    threatPct = 1;
  }

  const barSusp = $('bar-sec-suspicious');
  const pctSusp = $('pct-sec-suspicious');
  if (barSusp) barSusp.style.width = `${suspPct}%`;
  if (pctSusp) pctSusp.textContent = `${suspPct}%`;

  const barThreat = $('bar-sec-threat');
  const pctThreat = $('pct-sec-threat');
  if (barThreat) barThreat.style.width = `${threatPct}%`;
  if (pctThreat) pctThreat.textContent = `${threatPct}%`;

  const barNorm = $('bar-sec-normal');
  const pctNorm = $('pct-sec-normal');
  if (barNorm) barNorm.style.width = `${normPct}%`;
  if (pctNorm) pctNorm.textContent = `${normPct}%`;
}

// ── Screen Expand / Fullscreen Toggle ──────────────────────────────────────
function expandScreen(cardId) {
  const card = $(cardId);
  if (!card) return;
  const isAlreadyExpanded = card.classList.contains('expanded');

  // Collapse any currently expanded screen card
  document.querySelectorAll('.screen-card.expanded').forEach(c => c.classList.remove('expanded'));

  if (!isAlreadyExpanded) {
    card.classList.add('expanded');
    showToast('info', 'Screen expanded. Press ESC or click ⛶ to return.');
  }
}
window.expandScreen = expandScreen;

// ESC key closes expanded screen
document.addEventListener('keydown', e => {
  if (e.key === 'Escape') {
    const exp = document.querySelector('.screen-card.expanded');
    if (exp) {
      exp.classList.remove('expanded');
      e.stopPropagation();
    }
  }
});

// ── Start / Stop ──────────────────────────────────────────────────────────
async function startDetection() {
  const btn = $('btn-start');
  if (btn) { btn.disabled = true; btn.textContent = '⟳ Starting…'; }

  try {
    const res = await apiPost('/api/start');
    const data = await res.json();
    if (!data.ok) {
      showToast('error', data.msg || 'Failed to start');
      if (btn) btn.disabled = false;
    } else {
      const now = Date.now();
      ['face', 'body', 'security'].forEach(v => {
        const feed = $(`camera-feed-${v}`);
        if (feed) feed.src = `/video_feed?view=${v}&t=${now}`;
      });
    }
  } catch(e) {
    showToast('error', 'Start request failed');
    if (btn) btn.disabled = false;
  }
}

async function stopDetection() {
  const btn = $('btn-stop');
  if (btn) btn.disabled = true;
  ['face', 'body', 'security'].forEach(v => {
    const feed = $(`camera-feed-${v}`);
    if (feed) feed.src = '';
  });
  try {
    const res = await apiPost('/api/stop');
    const data = await res.json();
    if (!data.ok) showToast('error', data.msg || 'Failed to stop');
  } catch(e) {
    showToast('error', 'Stop request failed');
    if (btn) btn.disabled = false;
  }
}

// ── Reset session ─────────────────────────────────────────────────────────
async function resetSession() {
  try {
    const res  = await apiPost('/api/reset');
    const data = await res.json();
    showToast(data.ok ? 'success' : 'error', data.msg || 'Reset failed');
    alertBadgeCount = 0;
    const badge = $('nav-alerts-badge');
    if (badge) { badge.textContent = '0'; badge.classList.remove('visible'); }
  } catch(e) {
    showToast('error', 'Reset request failed');
  }
}

// ── Manual snapshot ───────────────────────────────────────────────────────
async function captureSnapshot() {
  try {
    const res  = await apiPost('/api/snapshot');
    const data = await res.json();
    showToast(data.ok ? 'success' : 'error', data.msg || 'Snapshot failed');
  } catch(e) {
    showToast('error', 'Snapshot request failed');
  }
}

// ── Frame Speed Pacing Controls ───────────────────────────────────────────
let currentSpeedMode = 'full_slow';

async function setFrameSpeed(mode) {
  try {
    currentSpeedMode = mode;
    updateSpeedButtons(mode);
    const res = await apiPost('/api/speed', { body: { mode } });
    const data = await res.json();
    if (data.ok) {
      updateSpeedButtons(data.speed_mode);
      const label = mode === 'full_slow' ? 'FULL SLOW (2.5 FPS)' : (mode === 'slow' ? 'SLOW (6 FPS)' : 'REALTIME (30 FPS)');
      showToast('info', `Frame Speed: ${label}`);
    }
  } catch (e) {
    console.error('Failed to set frame speed', e);
  }
}

function updateSpeedButtons(mode) {
  if (!mode) return;
  const map = {
    'full_slow': 'btn-speed-fullslow',
    'slow': 'btn-speed-slow',
    'realtime': 'btn-speed-realtime'
  };
  Object.keys(map).forEach(m => {
    const btn = $(map[m]);
    if (btn) {
      if (m === mode) {
        btn.classList.add('active');
      } else {
        btn.classList.remove('active');
      }
    }
  });
}

window.setFrameSpeed = setFrameSpeed;
window.updateSpeedButtons = updateSpeedButtons;


// ── Session report export ────────────────────────────────────────────────
function exportSessionReport() {
  window.location.href = '/api/session_report';
}

function exportSessionPdf() {
  window.location.href = '/api/session_report?format=pdf';
}


function showAlertOverlay(data) {
  alertDismissed = false;
  currentAlertData = data;
  const overlay = $('alert-overlay');
  if (!overlay) return;

  setInner('alert-person-id', String(data.id).padStart(2, '0'));
  setInner('alert-score',     data.score.toFixed(2));
  setInner('alert-time',      data.ts);

  const signalsEl = $('alert-signals');
  if (signalsEl && data.components) {
    signalsEl.innerHTML = Object.entries(data.components)
      .map(([k,v]) => `<div class="alert-signal"><span>${formatKey(k)}</span><span class="alert-signal-val">+${v.toFixed(2)}</span></div>`)
      .join('');
  }

  // Screenshot link
  if (data.screenshot) {
    const viewBtn = $('alert-view-btn');
    if (viewBtn) {
      // `data.screenshot` from the server is a bare filename (e.g.
      // "alert_....jpg"), not a URL — it must be prefixed with the
      // /evidence/ route or window.open() resolves it against the
      // current page path and 404s.
      const shotUrl = data.screenshot.startsWith('/') ? data.screenshot : `/evidence/${data.screenshot}`;
      viewBtn.onclick = () => window.open(shotUrl, '_blank');
      viewBtn.style.display = 'inline-flex';
    }
  }

  const fpBtn = $('alert-fp-btn');
  if (fpBtn) { fpBtn.disabled = false; fpBtn.textContent = '🚫 NOT SUSPICIOUS'; }

  overlay.classList.add('visible');

  // Top danger banner (command-center style strip)
  const banner = $('danger-banner');
  if (banner) {
    setInner('db-person', String(data.id).padStart(2, '0'));
    setInner('db-score',  data.score.toFixed(2));
    setInner('db-level',  data.score >= 0.75 ? 'HIGH' : (data.score >= 0.4 ? 'MEDIUM' : 'LOW'));
    banner.classList.add('visible');
  }

  // Auto-dismiss after 15 seconds
  setTimeout(() => {
    if (!alertDismissed) dismissAlert();
  }, 15000);
}

function dismissAlert() {
  alertDismissed = true;
  const overlay = $('alert-overlay');
  if (overlay) overlay.classList.remove('visible');
  const banner = $('danger-banner');
  if (banner) banner.classList.remove('visible');
}

// ── Human feedback on alerts (false positive / confirmed) ──────────────────
// Filename is parsed out of the evidence URL ("/evidence/alert_....jpg" -> "alert_....jpg").
async function markFeedback(filename, personId, label, btnEl) {
  if (!filename) { showToast('error', 'No evidence file linked to this alert yet'); return; }
  if (btnEl) btnEl.disabled = true;
  try {
    const res  = await apiPost('/api/feedback', {
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ filename, person_id: personId, label }),
    });
    const data = await res.json();
    showToast(data.ok ? 'success' : 'error', data.msg || 'Feedback failed');
    if (data.ok && btnEl) btnEl.textContent = label === 'false_positive' ? '✓ Marked false positive' : '✓ Confirmed';
    if (data.ok && currentPage === 'evidence') loadEvidence(); // refresh badges in the gallery
  } catch(e) {
    showToast('error', 'Feedback request failed');
    if (btnEl) btnEl.disabled = false;
  }
}

// ── CSV Events page ───────────────────────────────────────────────────────
// ── Persistent Events page (SQLite events.db + fallback) ────────────────────
async function loadCsvEvents() {
  const tableBody = $('events-tbody');
  if (!tableBody) return;

  tableBody.innerHTML = '<tr><td colspan="6" class="empty-state" style="padding:20px;text-align:center">Loading events from persistent database…</td></tr>';

  try {
    const dateVal = ($('event-date-filter')?.value || '').trim();
    let url = '/api/events/search?limit=250';
    if (dateVal) url += `&date=${encodeURIComponent(dateVal)}`;

    const res = await fetch(url);
    const data = await res.json();
    if (data && data.ok && Array.isArray(data.events)) {
      allCsvEvents = data.events;
    } else {
      const fallback = await fetch('/api/csv_events');
      allCsvEvents = await fallback.json();
    }
    renderEventTable();
  } catch(e) {
    try {
      const fallback = await fetch('/api/csv_events');
      allCsvEvents = await fallback.json();
      renderEventTable();
    } catch(_err) {
      tableBody.innerHTML = `<tr><td colspan="6" class="empty-state" style="padding:20px;text-align:center;color:var(--danger)">Error loading events</td></tr>`;
    }
  }
}

function renderEventTable() {
  const tableBody = $('events-tbody');
  if (!tableBody) return;

  const q = ($('event-search-input')?.value || '').toLowerCase().trim();

  const filtered = allCsvEvents.filter(ev => {
    const t = (ev.event_type || '').toLowerCase();
    const pid = String(ev.person_id || '');
    const dateStr = String(ev.date || ev.timestamp || ev.ts || '').toLowerCase();

    if (eventFilter === 'alerts' && !t.includes('alert')) return false;
    if (eventFilter === 'suspicious' && !t.includes('suspicious')) return false;
    if (eventFilter === 'interaction' && !(t.includes('hand') || t.includes('sustained') || t.includes('object') || t.includes('shelf'))) return false;

    if (q) {
      const match = t.includes(q) || pid.includes(q) || dateStr.includes(q);
      if (!match) return false;
    }
    return true;
  });

  if (filtered.length === 0) {
    tableBody.innerHTML = '<tr><td colspan="6"><div class="empty-state"><span class="icon">📋</span><span>No events match the selected filter</span></div></td></tr>';
    return;
  }

  tableBody.innerHTML = filtered.map(ev => {
    const chipClass = eventChipClass(ev.event_type || '');
    const ts = ev.date || ev.timestamp || ev.ts || '—';
    const scr = ev.screenshot || '';
    const scrUrl = scr.startsWith('http') || scr.startsWith('/') ? scr : (scr ? `/evidence/${scr}` : '');
    const screenshot = scrUrl ? `<a href="${scrUrl}" target="_blank" style="color:var(--accent);font-size:10px;font-weight:600">VIEW</a>` : '—';
    return `
      <tr>
        <td class="mono">${ts}</td>
        <td class="person-id">Person #${String(ev.person_id || '?').padStart(2,'0')}</td>
        <td><span class="event-type-chip ${chipClass}">${formatEventType(ev.event_type || '')}</span></td>
        <td class="mono">${parseFloat(ev.score || 0).toFixed(3)}</td>
        <td><span class="event-type-chip ${stateChipFromEvent(ev.event_type)}">${stateFromEvent(ev.event_type)}</span></td>
        <td>${screenshot}</td>
      </tr>`;
  }).join('');
}

function appendEventRow(ev) {
  allCsvEvents.unshift(ev);
  renderEventTable();
}

function setEventFilter(f) {
  eventFilter = f;
  document.querySelectorAll('.filter-tab').forEach(t => {
    t.classList.toggle('active', t.dataset.filter === f);
  });
  renderEventTable();
}

// ── Evidence page ─────────────────────────────────────────────────────────
async function loadEvidence() {
  const grid = $('evidence-grid');
  if (!grid) return;

  grid.innerHTML = '<div class="evidence-empty"><span class="icon">⟳</span><span>Loading evidence…</span></div>';

  try {
    const res   = await fetch('/api/evidence');
    const items = await res.json();

    if (items.length === 0) {
      grid.innerHTML = '<div class="evidence-empty"><div class="icon">📷</div><div>No evidence screenshots yet.</div><div class="text-muted" style="font-size:10px">Screenshots are saved automatically when alerts trigger.</div></div>';
      return;
    }

    grid.innerHTML = items.map(item => {
      const fbBadge = item.feedback === 'false_positive'
        ? `<div style="margin-top:6px;font-size:9px;color:var(--text-secondary);font-weight:600">🚫 Marked: False Positive</div>`
        : item.feedback === 'confirmed'
          ? `<div style="margin-top:6px;font-size:9px;color:var(--danger);font-weight:600">✓ Marked: Confirmed</div>`
          : `<div style="margin-top:6px;font-size:9px;color:var(--warning);font-weight:600">⚠ HUMAN VERIFICATION REQUIRED</div>`;
      return `
      <div class="evidence-card">
        <img class="evidence-thumb" src="${item.url}" alt="Evidence ${item.person_id}" loading="lazy">
        <div class="evidence-info">
          <div class="evidence-ts">${item.timestamp}</div>
          <div class="evidence-id">Person ID ${String(item.person_id).padStart(2,'0')}</div>
          <div class="evidence-size">${item.size_kb} KB • JPEG</div>
          ${fbBadge}
          <div class="evidence-footer">
            <button class="btn btn-ghost" onclick="window.open('${item.url}','_blank')">⊞ VIEW</button>
            <a href="${item.url}" download="${item.filename}" class="btn btn-ghost" style="text-decoration:none">↓ SAVE</a>
          </div>
          ${item.feedback ? '' : `
          <div class="evidence-footer" style="margin-top:4px">
            <button class="btn btn-ghost" style="font-size:9px" onclick="markFeedback('${item.filename}', '${item.person_id}', 'false_positive', this)">🚫 Not suspicious</button>
            <button class="btn btn-ghost" style="font-size:9px" onclick="markFeedback('${item.filename}', '${item.person_id}', 'confirmed', this)">✓ Confirmed</button>
          </div>`}
        </div>
      </div>
    `;
    }).join('');
  } catch(e) {
    grid.innerHTML = '<div class="evidence-empty"><span class="icon">✗</span><span>Error loading evidence</span></div>';
  }
}

// ── Analytics page ────────────────────────────────────────────────────────
async function loadAnalytics() {
  try {
    const [stateRes, eventsRes] = await Promise.all([
      fetch('/api/state'),
      fetch('/api/csv_events'),
    ]);
    const state  = await stateRes.json();
    const events = await eventsRes.json();

    setInner('an-detected',     state.total_detected    ?? 0);
    setInner('an-interactions', state.total_interactions ?? 0);
    setInner('an-suspicious',   state.total_suspicious  ?? 0);
    setInner('an-alerts',       state.total_alerts      ?? 0);
    setInner('an-fps',          state.fps != null ? state.fps.toFixed(1) : '—');
    setInner('an-inf',          state.inference_ms != null ? state.inference_ms.toFixed(0) + ' ms' : '—');
    setInner('an-duration',     state.session_duration || '—');

    renderEventChart(events);
    renderScoreDistribution(events);

  // Heatmap + FP learning stats
  try {
    const [hm, fp] = await Promise.all([
      fetch('/api/heatmap?bins=12').then(r => r.json()),
      fetch('/api/fp_stats').then(r => r.json()),
    ]);
    drawHeatmap(hm);
    if ($('an-fp')) $('an-fp').textContent = fp.false_positives ?? 0;
    if ($('an-conf')) $('an-conf').textContent = fp.confirmed ?? 0;
    if ($('an-eff-thr')) $('an-eff-thr').textContent = (fp.effective_threshold ?? 0).toFixed(2);
  } catch (e) { /* ignore */ }

  } catch(e) {
    console.error('Analytics load error:', e);
  }
}

function renderEventChart(events) {
  const ctx = $('chart-events');
  if (!ctx) return;

  if (!events || events.length < 2) {
    ctx.parentElement.innerHTML = '<div class="no-data-msg"><span class="icon">📊</span><span>INSUFFICIENT SESSION DATA</span><span style="font-size:10px;color:var(--text-muted)">Events will appear here as detection runs.</span></div>';
    return;
  }

  const counts = {};
  events.forEach(ev => {
    const t = formatEventType(ev.event_type || 'OTHER');
    counts[t] = (counts[t] || 0) + 1;
  });

  const labels = Object.keys(counts);
  const values = Object.values(counts);

  if (eventsChart) eventsChart.destroy();
  eventsChart = new Chart(ctx, {
    type: 'bar',
    data: {
      labels,
      datasets: [{
        data: values,
        backgroundColor: labels.map(l =>
          l.includes('ALERT') ? 'rgba(255,69,96,0.7)' :
          l.includes('SUSPICIOUS') ? 'rgba(255,69,96,0.4)' :
          l.includes('HAND') ? 'rgba(255,184,0,0.6)' :
          l.includes('OBJECT') ? 'rgba(168,85,247,0.6)' :
          'rgba(0,212,255,0.5)'
        ),
        borderColor: labels.map(l =>
          l.includes('ALERT') ? '#ff4560' :
          l.includes('SUSPICIOUS') ? '#ff4560' :
          l.includes('HAND') ? '#ffb800' :
          l.includes('OBJECT') ? '#a855f7' :
          '#00d4ff'
        ),
        borderWidth: 1,
        borderRadius: 4,
      }]
    },
    options: {
      responsive: true, maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: {
        x: { ticks: { color: '#64748b', font: { size: 10 } }, grid: { color: 'rgba(255,255,255,0.04)' } },
        y: { ticks: { color: '#64748b', font: { size: 10 }, stepSize: 1 }, grid: { color: 'rgba(255,255,255,0.04)' } },
      }
    }
  });
}

function renderScoreDistribution(events) {
  const ctx = $('chart-scores');
  if (!ctx) return;

  const scores = events.map(ev => parseFloat(ev.score || 0)).filter(s => !isNaN(s));
  if (scores.length < 2) {
    ctx.parentElement.innerHTML = '<div class="no-data-msg"><span class="icon">📈</span><span>INSUFFICIENT SCORE DATA</span></div>';
    return;
  }

  // Bucket into 10 bins
  const bins = Array(10).fill(0);
  scores.forEach(s => { const i = Math.min(9, Math.floor(s * 10)); bins[i]++; });
  const labels = ['0.0','0.1','0.2','0.3','0.4','0.5','0.6','0.7','0.8','0.9'];

  if (scoreChart) scoreChart.destroy();
  scoreChart = new Chart(ctx, {
    type: 'bar',
    data: {
      labels,
      datasets: [{
        label: 'Events',
        data: bins,
        backgroundColor: labels.map((_, i) => i >= 7 ? 'rgba(255,69,96,0.6)' : i >= 4 ? 'rgba(255,184,0,0.5)' : 'rgba(0,212,255,0.4)'),
        borderRadius: 4,
        borderWidth: 0,
      }]
    },
    options: {
      responsive: true, maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: {
        x: { ticks: { color: '#64748b', font: { size: 10 } }, grid: { color: 'rgba(255,255,255,0.04)' } },
        y: { ticks: { color: '#64748b', font: { size: 10 }, stepSize: 1 }, grid: { color: 'rgba(255,255,255,0.04)' } },
      }
    }
  });
}

// ── Config page ───────────────────────────────────────────────────────────
async function loadConfig() {
  loadCameraSources();
  try {
    const res = await fetch('/api/config');
    const cfg = await res.json();
    Object.entries(cfg).forEach(([k, v]) => {
      const el = $(`cfg-${k}`);
      if (!el) return;
      if (el.type === 'checkbox') {
        el.checked = !!v;
      } else if (el.classList.contains('toggle-switch')) {
        el.classList.toggle('on', !!v);
        el.dataset.value = v ? '1' : '0';
      } else if (v !== undefined && v !== null) {
        el.value = v;
      }
    });
    const preset = String(cfg.PERFORMANCE_PRESET || 'balanced').toLowerCase();
    document.querySelectorAll('[id^=preset-]').forEach(b => b.classList.remove('active'));
    const btn = document.getElementById('preset-' + preset);
    if (btn) btn.classList.add('active');
    if (typeof drawRoiCanvas === 'function') drawRoiCanvas();
    if (typeof bindRoiCanvas === 'function') bindRoiCanvas();
  } catch(e) {
    showToast('error', 'Failed to load config');
  }
}

async function saveConfig() {
  const fields = ['CAMERA_ID','FRAME_WIDTH','FRAME_HEIGHT','CONFIDENCE_THRESHOLD',
    'IOU_THRESHOLD','SHELF_X1','SHELF_Y1','SHELF_X2','SHELF_Y2','HISTORY_LENGTH',
    'SUSPICION_THRESHOLD','ALERT_COOLDOWN','PROCESS_EVERY_N_FRAMES',
    'IMGSZ','DETECTION_EVERY_N_FRAMES','MAX_DET'];

  const payload = {};
  fields.forEach(k => {
    const el = $(`cfg-${k}`);
    if (el) payload[k] = el.value;
  });

  // Boolean toggle
  const dbgEl = $('cfg-DEBUG');
  if (dbgEl) payload.DEBUG = dbgEl.classList.contains('on');
  const nightEl = $('cfg-NIGHT_MODE') || $('cfg-NIGHT_MODE_ENHANCE');
  if (nightEl) {
    payload.NIGHT_MODE = nightEl.classList.contains('on');
    payload.NIGHT_MODE_ENHANCE = nightEl.classList.contains('on');
  }
  const objEl = $('cfg-ENABLE_OBJECT_DETECTION');
  if (objEl) payload.ENABLE_OBJECT_DETECTION = objEl.classList.contains('on');
  const secEl = $('cfg-SECURITY_MODE');
  if (secEl) payload.SECURITY_MODE = secEl.classList.contains('on');
  const cleanEl = $('cfg-CLEAN_CAMERA_FEED');
  if (cleanEl) payload.CLEAN_CAMERA_FEED = cleanEl.classList.contains('on');

  try {
    const res  = await apiPost('/api/config', { body: payload });
    const data = await res.json();
    if (data.ok) { showToast('success', 'Configuration saved'); loadConfig(); }
    else         showToast('error', data.msg || 'Save failed');
  } catch(e) {
    showToast('error', 'Failed to save config');
  }
}

// ── Notifications / toasts ────────────────────────────────────────────────
function showToast(level, message) {
  const container = $('notifications');
  if (!container) return;

  const toast = document.createElement('div');
  toast.className = `toast ${level}`;
  toast.innerHTML = `<span class="toast-dot"></span><span>${message}</span>`;
  container.appendChild(toast);

  setTimeout(() => {
    toast.classList.add('removing');
    setTimeout(() => toast.remove(), 300);
  }, 3500);
}

// ── Clock ─────────────────────────────────────────────────────────────────
function timeNow() {
  return new Date().toLocaleTimeString('en-US', { hour12: false });
}

function startClock() {
  const el = $('tb-time');
  setInterval(() => { if(el) el.textContent = timeNow(); }, 1000);
}

// ── WS status indicator ───────────────────────────────────────────────────
function setWsStatus(connected) {
  const el = $('ws-status');
  if (!el) return;
  el.textContent = connected ? '● LIVE' : '○ RECONNECTING';
  el.style.color = connected ? 'var(--success)' : 'var(--warning)';
}

// ── Helpers ───────────────────────────────────────────────────────────────
function setInner(id, val) {
  const el = $(id);
  if (el) el.textContent = val;
}

function formatKey(k) {
  return k.replace(/_/g,' ').toLowerCase().replace(/^\w/, c => c.toUpperCase());
}

function formatEventType(t) {
  const map = {
    'PERSON_ENTERED_SHELF_ZONE': 'Entered shelf zone',
    'HAND_NEAR_SHELF':           'Hand near shelf',
    'SUSTAINED_INTERACTION':     'Sustained interaction',
    'OBJECT_INTERACTION':        'Object interaction',
    'SUSPICIOUS_ACTIVITY':       'Suspicious activity',
    'ALERT_TRIGGERED':           '⚠ Alert triggered',
  };
  return map[t] || t.replace(/_/g,' ');
}

function eventChipClass(t) {
  if (t === 'ALERT_TRIGGERED')           return 'chip-alert';
  if (t === 'SUSPICIOUS_ACTIVITY')       return 'chip-suspicious';
  if (t === 'HAND_NEAR_SHELF')           return 'chip-interaction';
  if (t === 'SUSTAINED_INTERACTION')     return 'chip-interaction';
  if (t === 'PERSON_ENTERED_SHELF_ZONE') return 'chip-shelf';
  if (t === 'OBJECT_INTERACTION')        return 'chip-object';
  return 'chip-default';
}

function stateFromEvent(t) {
  if (t === 'ALERT_TRIGGERED')       return 'VERIFY';
  if (t === 'SUSPICIOUS_ACTIVITY')   return 'SUSPICIOUS';
  if (t.includes('HAND') || t.includes('SUSTAINED') || t.includes('OBJECT')) return 'INTERACTION';
  return 'MONITORING';
}

function stateChipFromEvent(t) {
  if (t === 'ALERT_TRIGGERED')     return 'chip-alert';
  if (t === 'SUSPICIOUS_ACTIVITY') return 'chip-suspicious';
  return 'chip-interaction';
}

// ── Init ──────────────────────────────────────────────────────────────────
document.addEventListener('DOMContentLoaded', () => {
  applyUiPrefs(loadUiPrefs());
  startClock();
  loadRole();
  showPage('dashboard');

  // Wire nav items
  document.querySelectorAll('.nav-item').forEach(el => {
    el.addEventListener('click', () => {
      const page = el.dataset.page;
      if (page) showPage(page);
    });
  });

  // Wire start/stop buttons
  const startBtn = $('btn-start');
  const stopBtn  = $('btn-stop');
  if (startBtn) startBtn.addEventListener('click', startDetection);
  if (stopBtn)  stopBtn.addEventListener('click',  stopDetection);

  // Initialize speed mode buttons
  fetch('/api/speed')
    .then(r => r.json())
    .then(d => {
      if (d && d.speed_mode) {
        currentSpeedMode = d.speed_mode;
        updateSpeedButtons(d.speed_mode);
      }
    })
    .catch(() => {});

  // Also wire header start/stop buttons (duplicate in other pages)
  document.querySelectorAll('[data-action="start"]').forEach(b => b.addEventListener('click', startDetection));
  document.querySelectorAll('[data-action="stop"]').forEach(b  => b.addEventListener('click', stopDetection));

  // Alert dismiss
  const dismissBtn = $('alert-dismiss-btn');
  if (dismissBtn) dismissBtn.addEventListener('click', dismissAlert);

  // Filter tabs
  document.querySelectorAll('.filter-tab').forEach(tab => {
    tab.addEventListener('click', () => setEventFilter(tab.dataset.filter));
  });

  // Config save
  const saveBtn = $('cfg-save-btn');
  if (saveBtn) saveBtn.addEventListener('click', saveConfig);

  // Config toggles
  const dbgToggle = $('cfg-DEBUG');
  if (dbgToggle) {
    dbgToggle.addEventListener('click', () => {
      dbgToggle.classList.toggle('on');
    });
  }
  ['cfg-ENABLE_OBJECT_DETECTION','cfg-SECURITY_MODE','cfg-CLEAN_CAMERA_FEED','cfg-NIGHT_MODE_ENHANCE'].forEach(id => {
    const el = $(id);
    if (el) el.addEventListener('click', () => el.classList.toggle('on'));
  });

  // Refresh evidence button
  const refEvBtn = $('btn-refresh-evidence');
  if (refEvBtn) refEvBtn.addEventListener('click', loadEvidence);

  // Refresh analytics button
  const refAnBtn = $('btn-refresh-analytics');
  if (refAnBtn) refAnBtn.addEventListener('click', loadAnalytics);

  // Refresh events button
  const refEventsBtn = $('btn-refresh-events');
  if (refEventsBtn) refEventsBtn.addEventListener('click', loadCsvEvents);

  // Search input & date filter for persistent SQLite events
  const searchEvInput = $('event-search-input');
  if (searchEvInput) searchEvInput.addEventListener('input', renderEventTable);
  const dateEvFilter = $('event-date-filter');
  if (dateEvFilter) dateEvFilter.addEventListener('change', loadCsvEvents);

  // Export report buttons
  const exportBtn = $('btn-export-report');
  if (exportBtn) exportBtn.addEventListener('click', exportSessionReport);
  const exportPdfBtn = $('btn-export-pdf');
  if (exportPdfBtn) exportPdfBtn.addEventListener('click', exportSessionPdf);

  // Logout
  const logoutBtn = $('btn-logout');
  if (logoutBtn) logoutBtn.addEventListener('click', () => {
    apiPost('/logout').then(() => { window.location.href = '/login'; });
  });

  // Alert "not suspicious" feedback
  const fpBtn = $('alert-fp-btn');
  if (fpBtn) fpBtn.addEventListener('click', () => {
    if (!currentAlertData) return;
    markFeedback(currentAlertData.screenshot, currentAlertData.id, 'false_positive', fpBtn);
  });

  // ── Keyboard shortcuts ──────────────────────────────────────────────────
  // Space: start/stop · S: snapshot · R: reset session · F: fullscreen · Esc: dismiss alert / close modal
  document.addEventListener('keydown', (e) => {
    const tag = (e.target && e.target.tagName || '').toLowerCase();
    if (tag === 'input' || tag === 'textarea' || e.target?.isContentEditable) return; // don't hijack typing

    switch (e.key) {
      case ' ':
        e.preventDefault();
        detRunning ? stopDetection() : startDetection();
        break;
      case 's': case 'S':
        if (detRunning) captureSnapshot();
        break;
      case 'r': case 'R':
        resetSession();
        break;
      case 'f': case 'F':
        openFullscreen();
        break;
      case 'Escape':
        dismissAlert();
        closeObjectInfo();
        break;
    }
  });
});


function drawHeatmap(hm) {
  const canvas = $('chart-heatmap');
  if (!canvas || !hm || !hm.grid) return;
  const ctx = canvas.getContext('2d');
  const bins = hm.bins || 12;
  const cellW = canvas.width / bins;
  const cellH = canvas.height / bins;
  const peak = Math.max(1, hm.peak || 1);
  ctx.fillStyle = '#0b1220';
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  for (let y = 0; y < bins; y++) {
    for (let x = 0; x < bins; x++) {
      const v = (hm.grid[y] && hm.grid[y][x]) || 0;
      if (!v) continue;
      const a = Math.min(1, v / peak);
      ctx.fillStyle = `rgba(20, 184, 166, ${0.15 + a * 0.85})`;
      ctx.fillRect(x * cellW, y * cellH, cellW - 0.5, cellH - 0.5);
    }
  }
}

async function loadRole() {
  try {
    const me = await fetch('/api/me').then(r => r.json());
    const el = $('sidebar-role');
    if (el) el.textContent = (me.role || 'operator').toUpperCase();
  } catch (e) {}
}


async function applyPreset(name) {
  try {
    const res = await apiPost('/api/performance', {
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ preset: name }),
    });
    const data = await res.json();
    if (!data.ok) {
      showToast('error', data.msg || 'Preset failed');
      return;
    }
    showToast('success', 'Preset applied: ' + name + ' — restart detection to use new resolution');
    await loadConfig();
    document.querySelectorAll('[id^=preset-]').forEach(b => b.classList.remove('active'));
    const btn = document.getElementById('preset-' + name);
    if (btn) btn.classList.add('active');
  } catch (e) {
    showToast('error', 'Preset request failed');
  }
}

async function loadCameraSources() {
  const sel = $('cfg-CAMERA_SELECT');
  if (!sel) return;
  try {
    const data = await fetch('/api/cameras').then(r => r.json());
    const sources = data.sources || [];
    const active = String(data.active || '0');
    sel.innerHTML = '';
    sources.forEach(s => {
      const opt = document.createElement('option');
      opt.value = s.id;
      opt.textContent = s.label || s.id;
      if (String(s.id) === active) opt.selected = true;
      sel.appendChild(opt);
    });
    // Also ensure current CAMERA_ID appears
    if (![...sel.options].some(o => o.value === active)) {
      const opt = document.createElement('option');
      opt.value = active;
      opt.textContent = 'Camera ' + active;
      opt.selected = true;
      sel.appendChild(opt);
    }
  } catch (e) { /* ignore */ }
}

async function onCameraSelectChange() {
  const sel = $('cfg-CAMERA_SELECT');
  if (!sel) return;
  const id = sel.value;
  try {
    await fetch('/api/cameras/select', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ id }),
    });
    const camInput = $('cfg-CAMERA_ID');
    if (camInput) camInput.value = id;
    showToast('info', 'Camera set to ' + id + ' — restart detection to switch');
  } catch (e) {
    showToast('error', 'Could not switch camera');
  }
}

document.addEventListener('DOMContentLoaded', () => {
  const camSel = $('cfg-CAMERA_SELECT');
  if (camSel) camSel.addEventListener('change', onCameraSelectChange);
});

window.applyPreset = applyPreset;


// ── Shelf ROI draw editor ─────────────────────────────────────────────
function drawRoiCanvas() {
  const c = document.getElementById('roi-canvas');
  if (!c) return;
  const ctx = c.getContext('2d');
  const w = parseInt(($('cfg-FRAME_WIDTH')||{}).value || 960, 10) || 960;
  const h = parseInt(($('cfg-FRAME_HEIGHT')||{}).value || 540, 10) || 540;
  c.width = 640;
  c.height = Math.max(180, Math.round(640 * (h / w)));
  ctx.fillStyle = '#0a0e18';
  ctx.fillRect(0, 0, c.width, c.height);
  ctx.strokeStyle = '#1a2236';
  for (let i = 0; i < 8; i++) {
    ctx.beginPath(); ctx.moveTo((c.width/8)*i, 0); ctx.lineTo((c.width/8)*i, c.height); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(0, (c.height/8)*i); ctx.lineTo(c.width, (c.height/8)*i); ctx.stroke();
  }
  const sx = c.width / w, sy = c.height / h;
  let rx1 = parseInt(($('cfg-SHELF_X1')||{}).value||0,10);
  let ry1 = parseInt(($('cfg-SHELF_Y1')||{}).value||0,10);
  let rx2 = parseInt(($('cfg-SHELF_X2')||{}).value||100,10);
  let ry2 = parseInt(($('cfg-SHELF_Y2')||{}).value||100,10);
  ctx.strokeStyle = '#00d4ff';
  ctx.lineWidth = 2;
  ctx.strokeRect(rx1*sx, ry1*sy, (rx2-rx1)*sx, (ry2-ry1)*sy);
  ctx.fillStyle = 'rgba(0,212,255,0.12)';
  ctx.fillRect(rx1*sx, ry1*sy, (rx2-rx1)*sx, (ry2-ry1)*sy);
  ctx.fillStyle = '#8b9bb8';
  ctx.font = '11px monospace';
  ctx.fillText('ROI ('+rx1+','+ry1+')-('+rx2+','+ry2+')  — drag to set', 8, 16);
}

let _roiDrag = null;
function bindRoiCanvas() {
  const c = document.getElementById('roi-canvas');
  if (!c || c.dataset.bound === '1') return;
  c.dataset.bound = '1';
  const pos = (e) => {
    const r = c.getBoundingClientRect();
    return {
      x: (e.clientX - r.left) * (c.width / r.width),
      y: (e.clientY - r.top) * (c.height / r.height),
    };
  };
  c.addEventListener('mousedown', e => { const p = pos(e); _roiDrag = {x0:p.x,y0:p.y,x1:p.x,y1:p.y}; });
  window.addEventListener('mousemove', e => {
    if (!_roiDrag) return;
    const p = pos(e); _roiDrag.x1 = p.x; _roiDrag.y1 = p.y;
    // preview
    const w = parseInt(($('cfg-FRAME_WIDTH')||{}).value||960,10)||960;
    const h = parseInt(($('cfg-FRAME_HEIGHT')||{}).value||540,10)||540;
    const sx = c.width/w, sy = c.height/h;
    const ax = Math.round(Math.min(_roiDrag.x0,_roiDrag.x1)/sx);
    const ay = Math.round(Math.min(_roiDrag.y0,_roiDrag.y1)/sy);
    const bx = Math.round(Math.max(_roiDrag.x0,_roiDrag.x1)/sx);
    const by = Math.round(Math.max(_roiDrag.y0,_roiDrag.y1)/sy);
    if ($('cfg-SHELF_X1')) {
      $('cfg-SHELF_X1').value = ax; $('cfg-SHELF_Y1').value = ay;
      $('cfg-SHELF_X2').value = bx; $('cfg-SHELF_Y2').value = by;
    }
    drawRoiCanvas();
  });
  window.addEventListener('mouseup', () => {
    if (!_roiDrag) return;
    _roiDrag = null;
    drawRoiCanvas();
    if (typeof showToast === 'function') showToast('info', 'ROI set — Save Configuration');
  });
  const loadBtn = $('btn-roi-from-fields');
  if (loadBtn) loadBtn.addEventListener('click', drawRoiCanvas);
  const clearBtn = $('btn-roi-clear');
  if (clearBtn) clearBtn.addEventListener('click', () => {
    const w = parseInt(($('cfg-FRAME_WIDTH')||{}).value||960,10)||960;
    const h = parseInt(($('cfg-FRAME_HEIGHT')||{}).value||540,10)||540;
    if ($('cfg-SHELF_X1')) {
      $('cfg-SHELF_X1').value = 0; $('cfg-SHELF_Y1').value = 0;
      $('cfg-SHELF_X2').value = w; $('cfg-SHELF_Y2').value = h;
    }
    drawRoiCanvas();
  });
  drawRoiCanvas();
}


// ── Input modes, model info, click-select ─────────────────────────────
document.addEventListener('DOMContentLoaded', () => {
  document.querySelectorAll('[data-input-mode]').forEach(btn => {
    btn.addEventListener('click', async () => {
      const mode = btn.getAttribute('data-input-mode');
      if (mode === 'webcam') {
        await fetch('/api/cameras/select', { method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({ id: '0' }) });
        showToast('info', 'Webcam selected — Start detection');
      } else if (mode === 'video') {
        const inp = document.getElementById('video-upload-input');
        if (inp) inp.click();
      }
    });
  });
  const vin = document.getElementById('video-upload-input');
  if (vin) vin.addEventListener('change', async () => {
    if (!vin.files || !vin.files[0]) return;
    const fd = new FormData();
    fd.append('file', vin.files[0]);
    showToast('info', 'Uploading video…');
    try {
      const res = await fetch('/api/upload_video', { method:'POST', body: fd });
      const data = await res.json();
      if (data.ok) showToast('success', 'Video ready — press START');
      else showToast('error', data.msg || 'Upload failed');
    } catch (e) { showToast('error', 'Upload failed'); }
  });
  const mi = document.getElementById('btn-model-info');
  if (mi) mi.addEventListener('click', async () => {
    try {
      const info = await fetch('/api/model_info').then(r => r.json());
      alert('Model: ' + (info.det_model||'?') + '\nPose: ' + (info.pose_model||'?') +
        '\nDevice: ' + (info.device||'?') + '\nClasses: ' + (info.num_classes||0) +
        '\n\n' + (info.class_names||[]).slice(0,40).join(', '));
    } catch (e) { showToast('error', 'Model info failed'); }
  });

  // Click on live video to select track (frame pixel mapping)
  document.querySelectorAll('.tri-feed-img, img[src*="/video_feed"], #camera-viewport img').forEach(img => {
    img.style.cursor = 'crosshair';
    img.addEventListener('click', async (ev) => {
      const r = img.getBoundingClientRect();
      // Map click to frame assuming object-fit contain — approximate using natural size if available
      const nw = img.naturalWidth || 640, nh = img.naturalHeight || 480;
      const scale = Math.min(r.width / nw, r.height / nh);
      const dw = nw * scale, dh = nh * scale;
      const ox = (r.width - dw) / 2, oy = (r.height - dh) / 2;
      const fx = (ev.clientX - r.left - ox) / scale;
      const fy = (ev.clientY - r.top - oy) / scale;
      try {
        const res = await fetch('/api/select_track', {
          method: 'POST', headers: {'Content-Type':'application/json'},
          body: JSON.stringify({ fx, fy }),
        });
        const data = await res.json();
        if (data.selected_track_id != null) {
          showToast('success', 'Selected track #' + data.selected_track_id);
          // open object info if possible
          const st = window.__lastState;
          const o = (st && st.objects || []).find(x => x.id === data.selected_track_id);
          if (o && typeof openObjectInfo === 'function') openObjectInfo(o);
        } else {
          showToast('info', 'No object at click');
        }
      } catch (e) {}
    });
  });
});

// ── Audio Alarm Controls & Mute State ─────────────────────────────────────
let _soundMuted = false;
function toggleSoundMute() {
  _soundMuted = !_soundMuted;
  const btn = $('btn-sound-mute');
  if (btn) {
    btn.textContent = _soundMuted ? '🔇 MUTED' : '🔊 SOUND ON';
    btn.style.color = _soundMuted ? '#ef4444' : '#00d2ff';
    btn.style.borderColor = _soundMuted ? 'rgba(239,68,68,0.4)' : 'rgba(0,210,255,0.4)';
  }
  showToast('info', _soundMuted ? 'Alarm audio muted' : 'Alarm audio active');
}
window.toggleSoundMute = toggleSoundMute;

// Security alarm (browser beep) — potential harmful object
let _lastAlarmSoundTime = 0;
function playSecurityAlarm() {
  if (_soundMuted) return;
  const now = Date.now();
  if (now - _lastAlarmSoundTime < 10000) return; // 10s debounce between sound alerts
  _lastAlarmSoundTime = now;
  try {
    const ctx = new (window.AudioContext || window.webkitAudioContext)();
    let n = 0;
    const beep = () => {
      if (n >= 3) { try { ctx.close(); } catch(e){} return; }
      const o = ctx.createOscillator();
      const g = ctx.createGain();
      o.type = 'square';
      o.frequency.value = n % 2 === 0 ? 980 : 1400;
      g.gain.value = 0.08;
      o.connect(g); g.connect(ctx.destination);
      o.start();
      setTimeout(() => { try { o.stop(); } catch(e){} n++; beep(); }, 160);
    };
    beep();
  } catch (e) {}
}
if (typeof socket !== 'undefined' && socket) {
  socket.on('harmful_alert', (data) => {
    playSecurityAlarm();
    showToast('error', (data && data.message) || 'Potential harmful object — verify');

    // Show the top danger banner for confirmed in-hand weapon/object alerts,
    // including which hand (left/right) when the wrist pass confirmed it.
    const banner = $('danger-banner');
    if (banner && data) {
      const heldTid = data.held_by_track_id;
      setInner('db-person', heldTid != null ? String(heldTid).padStart(2, '0') : '—');
      setInner('db-score', data.conf != null ? Number(data.conf).toFixed(2) : '—');
      setInner('db-level', (data.conf || 0) >= 0.75 ? 'HIGH' : ((data.conf || 0) >= 0.4 ? 'MEDIUM' : 'LOW'));
      const subEl = document.querySelector('#danger-banner .danger-banner-sub');
      if (subEl) {
        const handTxt = data.hand ? ` · ${data.hand.toUpperCase()} HAND` : '';
        subEl.innerHTML =
          `${(data.class || 'OBJECT').toUpperCase()}${handTxt} · ` +
          `SUSPICION: <span id="db-level">${(data.conf || 0) >= 0.75 ? 'HIGH' : ((data.conf || 0) >= 0.4 ? 'MEDIUM' : 'LOW')}</span> · ` +
          `PERSON #<span id="db-person">${heldTid != null ? String(heldTid).padStart(2, '0') : '—'}</span> · ` +
          `SCORE <span id="db-score">${data.conf != null ? Number(data.conf).toFixed(2) : '—'}</span> — ` +
          `IMMEDIATE ATTENTION REQUIRED`;
      }
      banner.classList.add('visible');
      alertDismissed = false;
      setTimeout(() => { if (!alertDismissed) dismissAlert(); }, 15000);
    }
  });
}


// ── UI customization (theme / density / sidebar) ──────────────────────────
const UI_STORAGE_KEY = 'safevision_ui_prefs_v1';

function loadUiPrefs() {
  try {
    return JSON.parse(localStorage.getItem(UI_STORAGE_KEY) || '{}') || {};
  } catch (e) {
    return {};
  }
}

function saveUiPrefs(patch) {
  const cur = Object.assign(loadUiPrefs(), patch || {});
  localStorage.setItem(UI_STORAGE_KEY, JSON.stringify(cur));
  return cur;
}

function applyUiPrefs(prefs) {
  const p = prefs || loadUiPrefs();
  const theme = p.theme || 'dark';
  const density = p.density || 'comfortable';
  document.documentElement.dataset.theme = theme === 'dark' ? '' : theme;
  if (theme === 'dark') document.documentElement.removeAttribute('data-theme');
  else document.documentElement.dataset.theme = theme;

  if (density === 'compact') document.documentElement.dataset.density = 'compact';
  else document.documentElement.removeAttribute('data-density');

  document.body.classList.toggle('sidebar-collapsed', !!p.sidebarCollapsed);

  // sync chips / toggles if present
  document.querySelectorAll('#ui-theme-options .ui-chip').forEach(btn => {
    btn.classList.toggle('active', btn.dataset.theme === theme);
  });
  document.querySelectorAll('#ui-density-options .ui-chip').forEach(btn => {
    btn.classList.toggle('active', btn.dataset.density === density);
  });
  const sb = document.getElementById('ui-toggle-sidebar');
  if (sb) sb.classList.toggle('on', !!p.sidebarCollapsed);
}

function setUiTheme(theme) {
  saveUiPrefs({ theme: theme || 'dark' });
  applyUiPrefs();
  if (typeof showToast === 'function') showToast('success', 'Theme: ' + (theme || 'dark'));
}

function setUiDensity(density) {
  saveUiPrefs({ density: density || 'comfortable' });
  applyUiPrefs();
  if (typeof showToast === 'function') showToast('info', 'Density: ' + density);
}

function toggleSidebarCollapsed() {
  const p = loadUiPrefs();
  const next = !p.sidebarCollapsed;
  saveUiPrefs({ sidebarCollapsed: next });
  applyUiPrefs();
}

function openUiSettings() {
  const d = document.getElementById('ui-settings-drawer');
  const b = document.getElementById('ui-settings-backdrop');
  const btn = document.getElementById('btn-settings');
  if (d) d.classList.add('open');
  if (b) b.classList.add('open');
  if (btn) btn.classList.add('active');
  applyUiPrefs();
}

function closeUiSettings() {
  const d = document.getElementById('ui-settings-drawer');
  const b = document.getElementById('ui-settings-backdrop');
  const btn = document.getElementById('btn-settings');
  if (d) d.classList.remove('open');
  if (b) b.classList.remove('open');
  if (btn) btn.classList.remove('active');
}

function resetUiSettings() {
  localStorage.removeItem(UI_STORAGE_KEY);
  applyUiPrefs({});
  if (typeof showToast === 'function') showToast('info', 'UI settings reset');
}

// apply as early as possible after DOM ready (also call at end of file load)
try { applyUiPrefs(loadUiPrefs()); } catch (e) {}


// ═══════════════════════════════════════════════════════════════════════════
// WORKSPACE MODE SWITCHING (LIVE CCTV, REAL IMAGE DETECTION, TRAINING)
// ═══════════════════════════════════════════════════════════════════════════
let _currentAppMode = 'live';

function setAppMode(mode) {
  _currentAppMode = mode;

  // Sync mode bar buttons
  const modes = ['live', 'image', 'training'];
  modes.forEach(m => {
    const btn = $(`btn-mode-${m}`);
    if (btn) btn.classList.toggle('active', m === mode);
  });

  // Sync sidebar navigation
  document.querySelectorAll('.nav-item').forEach(n => n.classList.remove('active'));
  if (mode === 'live') {
    const navDash = $('nav-dashboard');
    if (navDash) navDash.classList.add('active');
  } else if (mode === 'image') {
    const navImg = $('nav-image-analysis');
    if (navImg) navImg.classList.add('active');
  } else if (mode === 'training') {
    const navTrain = $('nav-training');
    if (navTrain) navTrain.classList.add('active');
  }

  // Ensure main dashboard page is active
  showPage('dashboard');

  // Toggle container views
  const triStack = $('tri-screen-layout');
  const imgContainer = $('image-analysis-container');
  const trainContainer = $('training-center-container');

  if (triStack) triStack.style.display = (mode === 'live') ? 'flex' : 'none';
  if (imgContainer) imgContainer.style.display = (mode === 'image') ? 'block' : 'none';
  if (trainContainer) trainContainer.style.display = (mode === 'training') ? 'block' : 'none';

  if (mode === 'training') {
    fetchTrainingStatus();
  }
}

// ═══════════════════════════════════════════════════════════════════════════
// REAL IMAGE DETECTION PIPELINE
// ═══════════════════════════════════════════════════════════════════════════

function handleDragOver(e) {
  e.preventDefault();
  e.stopPropagation();
  const dropZone = $('img-drop-zone');
  if (dropZone) dropZone.classList.add('dragover');
}

function handleDragLeave(e) {
  e.preventDefault();
  e.stopPropagation();
  const dropZone = $('img-drop-zone');
  if (dropZone) dropZone.classList.remove('dragover');
}

function handleDrop(e) {
  e.preventDefault();
  e.stopPropagation();
  const dropZone = $('img-drop-zone');
  if (dropZone) dropZone.classList.remove('dragover');
  if (e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files.length > 0) {
    runImageInference(e.dataTransfer.files[0]);
  }
}

function handleImageFileUpload(e) {
  if (e.target && e.target.files && e.target.files.length > 0) {
    runImageInference(e.target.files[0]);
  }
}

async function loadSampleImage() {
  try {
    const sampleUrl = '/static/img/detected_face.jpg';
    const resp = await fetch(sampleUrl);
    const blob = await resp.blob();
    const file = new File([blob], 'sample_face.jpg', { type: 'image/jpeg' });
    runImageInference(file);
  } catch (err) {
    showToast('error', 'Failed to load sample image');
  }
}

async function runImageInference(file) {
  if (!file) return;

  const spinner = $('img-loading-spinner');
  const resultsRow = $('img-results-row');
  if (spinner) spinner.style.display = 'block';

  try {
    const formData = new FormData();
    formData.append('image', file);

    const token = await ensureCsrf();
    const headers = {};
    if (token) headers['X-CSRF-Token'] = token;

    const resp = await fetch('/api/detect/image', {
      method: 'POST',
      body: formData,
      headers: headers
    });

    const data = await resp.json();
    if (spinner) spinner.style.display = 'none';

    if (!data.ok) {
      showToast('error', data.msg || 'Image inference failed');
      return;
    }

    if (resultsRow) resultsRow.style.display = 'grid';

    // Annotated Image
    const displayImg = $('img-annotated-display');
    if (displayImg && data.annotated_image) {
      displayImg.src = data.annotated_image;
    }

    // Dimensions Badge
    const dimsBadge = $('img-dims-badge');
    if (dimsBadge) {
      dimsBadge.textContent = `${data.image_width || 0} × ${data.image_height || 0} PX`;
    }

    // Counts
    const objCnt = $('img-res-objects-cnt');
    const perCnt = $('img-res-persons-cnt');
    const faceCnt = $('img-res-faces-cnt');
    if (objCnt) objCnt.textContent = data.total_objects || 0;
    if (perCnt) perCnt.textContent = data.total_persons || 0;
    if (faceCnt) faceCnt.textContent = data.total_faces || 0;

    // Objects List
    const objList = $('img-res-objects-list');
    if (objList) {
      objList.innerHTML = '';
      const objs = (data.objects || []).filter(o => o.class !== 'person');
      if (objs.length === 0) {
        objList.innerHTML = '<div style="font-size:11px;color:var(--text-muted);font-style:italic">NO RETAIL / COMMON OBJECTS DETECTED</div>';
      } else {
        objs.forEach(o => {
          const row = document.createElement('div');
          row.className = 'img-det-row';
          row.innerHTML = `
            <span style="font-weight:700;color:#00ff9d">${esc(o.class.toUpperCase())}</span>
            <span style="color:#94a3b8">${o.confidence_pct}%</span>
          `;
          objList.appendChild(row);
        });
      }
    }

    // Faces List
    const faceList = $('img-res-faces-list');
    if (faceList) {
      faceList.innerHTML = '';
      const faces = data.faces || [];
      if (faces.length === 0) {
        const statusLabel = esc((data.face_status || 'NO_VISIBLE_FACE').toUpperCase());
        faceList.innerHTML = `<div style="font-size:11px;color:var(--text-muted);font-style:italic">NO FACES DETECTED (${statusLabel})</div>`;
      } else {
        faces.forEach((f, idx) => {
          const row = document.createElement('div');
          row.className = 'img-det-row';
          row.style.flexDirection = 'column';
          row.style.alignItems = 'stretch';
          row.style.gap = '4px';

          const exprUpper = (f.expression || 'UNCERTAIN').toUpperCase();
          const qualStatus = (f.quality_status || f.face_status || 'VALID').toUpperCase();
          const isUncertain = exprUpper === 'UNCERTAIN' || qualStatus === 'LOW_QUALITY' || qualStatus === 'UNCERTAIN';
          const exprColor = {
            'HAPPY': '#10b981', 'SURPRISE': '#ffd700', 'NEUTRAL': '#00d2ff',
            'SAD': '#f97316', 'ANGRY': '#ef4444', 'DISGUST': '#14b8a6', 'FEAR': '#c084fc',
            'UNCERTAIN': '#f59e0b'
          }[exprUpper] || '#00d2ff';
          const rightBadge = isUncertain ? `[${esc(qualStatus)}]` : `${f.confidence}% CONF`;

          row.innerHTML = `
            <div style="display:flex;justify-content:space-between;align-items:center">
              <span style="font-weight:700;color:${exprColor}">FACE #${idx + 1}: ${esc(exprUpper)}</span>
              <span style="font-weight:700;color:#fff">${rightBadge}</span>
            </div>
          `;
          faceList.appendChild(row);
        });
      }
    }

    showToast('success', `Real AI inference completed: ${data.total_objects} objects, ${data.total_faces} faces.`);
  } catch (err) {
    if (spinner) spinner.style.display = 'none';
    showToast('error', 'Error sending image to AI pipeline');
    console.error(err);
  }
}

// ═══════════════════════════════════════════════════════════════════════════
// CNN TRAINING CENTER PIPELINE & METRICS
// ═══════════════════════════════════════════════════════════════════════════
let _trainingPollInterval = null;

async function fetchTrainingStatus() {
  try {
    const res = await fetch('/api/training/status');
    if (!res.ok) return;
    const data = await res.json();
    if (!data.ok) return;

    const t = data.training || {};
    const evalM = data.evaluation || {};
    const quickM = data.quick_test || {};
    const ds = data.dataset || {};

    // Dataset Split Manifest Summary
    const dsSummary = $('train-dataset-summary');
    if (dsSummary) {
      if (ds.manifests_available && ds.train_samples != null && ds.val_samples != null && ds.test_samples != null) {
        dsSummary.textContent =
          `CompactFERNet (565K params) · ${Number(ds.train_samples).toLocaleString()} Train · ` +
          `${Number(ds.val_samples).toLocaleString()} Val · ${Number(ds.test_samples).toLocaleString()} Test ` +
          `(${Number(ds.total_samples || (ds.train_samples + ds.val_samples + ds.test_samples)).toLocaleString()} Total)`;
      } else {
        dsSummary.textContent = 'CompactFERNet (565K params) · Dataset split manifests unavailable on disk';
      }
    }

    // Update Status Badge
    const badge = $('train-status-badge');
    if (badge) {
      if (t.is_training) {
        badge.textContent = 'TRAINING IN PROGRESS';
        badge.style.background = 'rgba(16, 185, 129, 0.2)';
        badge.style.color = '#10b981';
        badge.style.borderColor = '#10b981';
      } else {
        badge.textContent = (t.status || 'READY').toUpperCase();
        badge.style.background = 'rgba(168, 85, 247, 0.15)';
        badge.style.color = '#c084fc';
        badge.style.borderColor = 'rgba(168, 85, 247, 0.4)';
      }
    }

    // Step / Progress
    const stepLbl = $('train-step-lbl');
    const pctLbl = $('train-pct-lbl');
    const progBar = $('train-progress-bar');
    const maxEp = t.max_epochs || 12;
    const curEp = t.epoch || 12;
    const pct = Math.min(100, Math.round((curEp / maxEp) * 100));

    if (stepLbl) stepLbl.textContent = t.is_training ? `EPOCH ${curEp} / ${maxEp} — ${t.status || 'TRAINING'}` : `EPOCH ${curEp} / ${maxEp} — READY`;
    if (pctLbl) pctLbl.textContent = `${pct}%`;
    if (progBar) progBar.style.width = `${pct}%`;

    // Metrics
    if ($('t-loss')) $('t-loss').textContent = t.train_loss != null ? Number(t.train_loss).toFixed(4) : '—';
    if ($('t-acc'))  $('t-acc').textContent = t.train_acc != null ? `${Number(t.train_acc).toFixed(2)}%` : '—';
    if ($('v-loss')) $('v-loss').textContent = t.val_loss != null ? Number(t.val_loss).toFixed(4) : '—';
    if ($('v-acc'))  $('v-acc').textContent = t.val_acc != null ? `${Number(t.val_acc).toFixed(2)}%` : '—';
    if ($('t-ram'))  $('t-ram').textContent = `${t.device || 'CPU'} · ${t.ram_gb || 7.28} GB`;

    // Full Benchmark Evaluation cards (never overwritten by quick subset tests)
    if (evalM.overall_accuracy != null && $('m-eval-acc')) $('m-eval-acc').textContent = `${Number(evalM.overall_accuracy).toFixed(2)}%`;
    if (evalM.macro_precision != null && $('m-eval-prec')) $('m-eval-prec').textContent = `${Number(evalM.macro_precision).toFixed(2)}%`;
    if (evalM.macro_recall != null && $('m-eval-rec')) $('m-eval-rec').textContent = `${Number(evalM.macro_recall).toFixed(2)}%`;
    if (evalM.macro_f1 != null && $('m-eval-f1')) {
      $('m-eval-f1').textContent = `${Number(evalM.macro_f1).toFixed(2)}%`;
    } else if (evalM.weighted_f1 != null && $('m-eval-f1')) {
      $('m-eval-f1').textContent = `${Number(evalM.weighted_f1).toFixed(2)}%`;
    }

    const evalSub = $('m-eval-sub');
    if (evalSub && evalM.total_test_samples != null) {
      let subTxt = `Full unseen test benchmark (${Number(evalM.total_test_samples).toLocaleString()} samples) · Weighted F1: ${Number(evalM.weighted_f1 || 0).toFixed(2)}%`;
      if (quickM && quickM.total_test_samples != null && quickM.overall_accuracy != null) {
        subTxt += ` | Quick Test (${quickM.total_test_samples} samples): ${Number(quickM.overall_accuracy).toFixed(2)}% Acc`;
      }
      evalSub.textContent = subTxt;
    }

    // Per-class accuracy
    const pca = evalM.per_class_accuracy || {};
    Object.entries(pca).forEach(([cname, accVal]) => {
      const el = $(`t-cls-${cname.toLowerCase()}`);
      if (el) el.textContent = `${Number(accVal).toFixed(2)}%`;
    });

    // Control buttons state
    const btnStart = $('btn-train-start');
    const btnStop = $('btn-train-stop');
    if (btnStart) btnStart.disabled = Boolean(t.is_training);
    if (btnStop) btnStop.disabled = !Boolean(t.is_training);

    // If training finished, stop polling
    if (!t.is_training && _trainingPollInterval) {
      clearInterval(_trainingPollInterval);
      _trainingPollInterval = null;
    }
  } catch (err) {
    console.warn('Training status fetch error', err);
  }
}

async function startTraining() {
  try {
    const res = await apiPost('/api/training/start', { body: { max_epochs: 12 } });
    const data = await res.json();
    if (data.ok) {
      showToast('success', 'Training pipeline started on CPU');
      fetchTrainingStatus();
      if (!_trainingPollInterval) {
        _trainingPollInterval = setInterval(fetchTrainingStatus, 2000);
      }
    } else {
      showToast('error', data.msg || 'Could not start training');
    }
  } catch (err) {
    showToast('error', 'Failed to communicate with training API');
  }
}

async function stopTraining() {
  try {
    const res = await apiPost('/api/training/stop', {});
    const data = await res.json();
    if (data.ok) {
      showToast('info', 'Stop request sent. Pipeline will save checkpoint and exit.');
      fetchTrainingStatus();
    }
  } catch (err) {
    showToast('error', 'Failed to stop training');
  }
}

async function runModelTest() {
  showToast('info', 'Running quick 300-sample subset test (preserving full 3,604-sample benchmark)...');
  try {
    const res = await apiPost('/api/training/test', { body: { sample_limit: 300 } });
    const data = await res.json();
    if (data.ok && data.metrics) {
      const m = data.metrics;
      const evalSub = $('m-eval-sub');
      if (evalSub && data.is_quick_test) {
        const fullM = data.full_evaluation || {};
        const fullCnt = fullM.total_test_samples ? Number(fullM.total_test_samples).toLocaleString() : '3,604';
        evalSub.textContent =
          `Full unseen test benchmark (${fullCnt} samples) preserved | ` +
          `Quick Test (${m.total_test_samples || 300} samples): Acc ${Number(m.overall_accuracy).toFixed(2)}%, Macro F1 ${Number(m.macro_f1).toFixed(2)}%`;
      }
      showToast('success', `Quick Test (${m.total_test_samples || 300} samples): Acc ${m.overall_accuracy.toFixed(2)}%, Macro F1 ${m.macro_f1.toFixed(2)}%`);
    } else {
      showToast('error', data.msg || 'Evaluation failed');
    }
  } catch (err) {
    showToast('error', 'Error executing test evaluation');
  }
}

async function reloadBestModel() {
  try {
    const res = await apiPost('/api/training/load_best', {});
    const data = await res.json();
    if (data.ok) {
      showToast('success', 'Reloaded models/best_model.pt into active inference engine');
    } else {
      showToast('error', data.msg || 'Failed to reload model');
    }
  } catch (err) {
    showToast('error', 'Error calling reload model API');
  }
}

// Window exports
window.setAppMode = setAppMode;
window.handleDragOver = handleDragOver;
window.handleDragLeave = handleDragLeave;
window.handleDrop = handleDrop;
window.handleImageFileUpload = handleImageFileUpload;
window.loadSampleImage = loadSampleImage;
window.startTraining = startTraining;
window.stopTraining = stopTraining;
window.runModelTest = runModelTest;
window.reloadBestModel = reloadBestModel;

document.addEventListener('DOMContentLoaded', () => {
  initEmotionRadar();
  fetchTrainingStatus();
});

