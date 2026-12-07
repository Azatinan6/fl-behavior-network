// Kiosk Spatial Web Arayüzü: GPU dostu performans modu + WebSocket + 3D hologram
(function () {
  const $ = (id) => document.getElementById(id);
  let lastScreen = null;
  let lastQuestionText = '';
  let busy = false;
  let scoreHistory = [];
  const MAX_HISTORY = 80;

  // Tema renklerini ve canvas boyutunu önbelleğe al (her karede reflow engellenir)
  const themeColors = { cyan: '#64d2ff', orange: '#ff9f0a', red: '#ff453a', muted: '#71717a' };
  let sparkW = 500;
  const sparkH = 68;
  let sparkCtx = null;

  function cacheThemeColors() {
    const style = getComputedStyle(document.documentElement);
    themeColors.cyan = style.getPropertyValue('--cyan').trim() || '#64d2ff';
    themeColors.orange = style.getPropertyValue('--orange').trim() || '#ff9f0a';
    themeColors.red = style.getPropertyValue('--red').trim() || '#ff453a';
    themeColors.muted = style.getPropertyValue('--text-3').trim() || '#71717a';
  }

  function resizeSparkCanvas() {
    const canvas = $('sparkCanvas');
    if (!canvas || !canvas.clientWidth) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    sparkW = canvas.clientWidth;
    canvas.width = Math.floor(sparkW * dpr);
    canvas.height = Math.floor(sparkH * dpr);
    sparkCtx = canvas.getContext('2d');
    sparkCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
    drawSparkline();
  }

  // --- Theme Switcher ---
  function applyTheme(theme) {
    document.documentElement.setAttribute('data-theme', theme);
    localStorage.setItem('fl-kiosk-spatial-theme', theme);
    $('themeLight').classList.toggle('active', theme === 'light');
    $('themeDark').classList.toggle('active', theme === 'dark');
    cacheThemeColors();
    drawSparkline();
  }
  applyTheme(localStorage.getItem('fl-kiosk-spatial-theme') || 'dark');
  $('themeLight').addEventListener('click', () => applyTheme('light'));
  $('themeDark').addEventListener('click', () => applyTheme('dark'));

  // --- 3D Skeleton Hologram (Sadece Idle ekranında çalışır) ---
  let holoRaf = null;
  let pointerX = 0, pointerY = 0;
  let smoothX = 0, smoothY = 0;

  const SKELETON_NODES = [
    [0, -0.58, 0.08], [-0.11, -0.66, 0.04], [0.11, -0.66, 0.04],
    [-0.23, -0.60, -0.04], [0.23, -0.60, -0.04],
    [-0.46, -0.14, 0.0], [0.46, -0.14, 0.0],
    [-0.62, 0.28, 0.08], [0.62, 0.28, 0.08],
    [-0.50, 0.64, 0.18], [0.50, 0.64, 0.18],
    [-0.30, 0.62, -0.04], [0.30, 0.62, -0.04],
  ];
  const SKELETON_EDGES = [
    [0, 1], [0, 2], [1, 3], [2, 4],
    [5, 6], [5, 7], [7, 9], [6, 8], [8, 10],
    [5, 11], [6, 12], [11, 12], [0, 5], [0, 6],
  ];
  const ORBIT_DOTS = Array.from({ length: 24 }, (_, i) => {
    const phi = Math.acos(1 - (2 * (i + 0.5)) / 24);
    const theta = Math.PI * (1 + Math.sqrt(5)) * i;
    return {
      x: Math.sin(phi) * Math.cos(theta) * 0.98,
      y: Math.cos(phi) * 0.98,
      z: Math.sin(phi) * Math.sin(theta) * 0.98,
    };
  });

  window.addEventListener('mousemove', (e) => {
    if (!holoRaf) return;
    pointerX = (e.clientX / window.innerWidth - 0.5) * 2;
    pointerY = (e.clientY / window.innerHeight - 0.5) * 2;
  }, { passive: true });

  function startHolo() {
    if (holoRaf) return;
    const canvas = $('idleOrbCanvas');
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const size = Math.min(canvas.clientWidth || 420, 440);
    canvas.width = Math.floor(size * dpr);
    canvas.height = Math.floor(size * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    function frame(ts) {
      holoRaf = requestAnimationFrame(frame);
      const t = ts * 0.001;
      smoothX += (pointerX - smoothX) * 0.06;
      smoothY += (pointerY - smoothY) * 0.06;

      ctx.clearRect(0, 0, size, size);
      const cx = size / 2;
      const cy = size / 2;
      const scale = size * 0.34;
      const isDark = document.documentElement.getAttribute('data-theme') !== 'light';

      const glow = ctx.createRadialGradient(cx, cy, 10, cx, cy, scale * 1.35);
      glow.addColorStop(0, isDark ? 'rgba(10, 132, 255, 0.24)' : 'rgba(0, 113, 227, 0.16)');
      glow.addColorStop(0.55, isDark ? 'rgba(191, 90, 242, 0.10)' : 'rgba(125, 60, 232, 0.08)');
      glow.addColorStop(1, 'transparent');
      ctx.fillStyle = glow;
      ctx.beginPath();
      ctx.arc(cx, cy, scale * 1.35, 0, Math.PI * 2);
      ctx.fill();

      ctx.save();
      ctx.translate(cx, cy);
      ctx.rotate(t * 0.18);
      ctx.strokeStyle = isDark ? 'rgba(100, 210, 255, 0.22)' : 'rgba(0, 113, 227, 0.2)';
      ctx.lineWidth = 1.2;
      ctx.setLineDash([6, 10]);
      ctx.beginPath();
      ctx.arc(0, 0, scale * 1.12, 0, Math.PI * 2);
      ctx.stroke();
      ctx.restore();

      const rotY = Math.sin(t * 0.55) * 0.38 + smoothX * 0.45;
      const rotX = Math.cos(t * 0.4) * 0.12 - smoothY * 0.28;

      function project(x, y, z, extraRot = 0) {
        const ry = rotY + extraRot;
        const x1 = x * Math.cos(ry) - z * Math.sin(ry);
        const z1 = x * Math.sin(ry) + z * Math.cos(ry);
        const y2 = y * Math.cos(rotX) - z1 * Math.sin(rotX);
        const z2 = y * Math.sin(rotX) + z1 * Math.cos(rotX);
        const persp = 2.6 / (2.6 - z2);
        return { x: cx + x1 * scale * persp, y: cy + y2 * scale * persp, z: z2, p: persp };
      }

      const orbPts = ORBIT_DOTS.map((d) => project(d.x, d.y, d.z, t * 0.22));
      ctx.strokeStyle = isDark ? 'rgba(100, 210, 255, 0.09)' : 'rgba(0, 113, 227, 0.09)';
      ctx.lineWidth = 1;
      for (let i = 0; i < orbPts.length; i++) {
        for (let j = i + 1; j < orbPts.length; j++) {
          const dist = Math.hypot(orbPts[i].x - orbPts[j].x, orbPts[i].y - orbPts[j].y);
          if (dist < size * 0.22) {
            ctx.beginPath();
            ctx.moveTo(orbPts[i].x, orbPts[i].y);
            ctx.lineTo(orbPts[j].x, orbPts[j].y);
            ctx.stroke();
          }
        }
      }
      orbPts.forEach((pt) => {
        const alpha = Math.max(0.15, (pt.z + 1.1) * 0.42);
        ctx.fillStyle = isDark ? `rgba(191, 90, 242, ${alpha})` : `rgba(88, 86, 214, ${alpha})`;
        ctx.beginPath();
        ctx.arc(pt.x, pt.y, 2.2 * pt.p, 0, Math.PI * 2);
        ctx.fill();
      });

      const breath = Math.sin(t * 2.1) * 0.025;
      const skPts = SKELETON_NODES.map(([x, y, z], idx) => {
        const dy = idx >= 5 ? breath : breath * 0.6;
        return project(x * 0.85, (y + dy) * 0.85, z * 0.85, 0);
      });

      const edgeGrad = ctx.createLinearGradient(cx - scale, cy - scale, cx + scale, cy + scale);
      edgeGrad.addColorStop(0, isDark ? '#64d2ff' : '#0071e3');
      edgeGrad.addColorStop(1, isDark ? '#30d158' : '#1f8a3b');

      ctx.strokeStyle = edgeGrad;
      ctx.lineWidth = 2.4;
      ctx.lineCap = 'round';
      SKELETON_EDGES.forEach(([a, b]) => {
        ctx.beginPath();
        ctx.moveTo(skPts[a].x, skPts[a].y);
        ctx.lineTo(skPts[b].x, skPts[b].y);
        ctx.stroke();
      });

      skPts.forEach((pt, idx) => {
        ctx.fillStyle = idx < 5 ? (isDark ? '#64d2ff' : '#0071e3') : (isDark ? '#30d158' : '#1f8a3b');
        ctx.beginPath();
        ctx.arc(pt.x, pt.y, (idx < 5 ? 3.2 : 4.2) * pt.p, 0, Math.PI * 2);
        ctx.fill();
      });
    }
    holoRaf = requestAnimationFrame(frame);
  }

  function stopHolo() {
    if (holoRaf) {
      cancelAnimationFrame(holoRaf);
      holoRaf = null;
    }
  }

  // --- REST Helper ---
  async function post(path) {
    try {
      const res = await fetch(path, { method: 'POST' });
      if (!res.ok) {
        const body = await res.json().catch(() => ({}));
        showError(body.message || ('Request failed: ' + res.status));
      }
    } catch (e) {
      showError('Cannot reach the server. Is web_main.py running?');
    }
  }

  function showError(msg) {
    const box = $('errorBox');
    if (!msg) { box.hidden = true; return; }
    box.textContent = msg;
    box.hidden = false;
  }

  function setScreen(screen) {
    $('screenIdle').hidden = screen !== 'idle';
    $('screenRun').hidden = screen !== 'running';
    $('screenSummary').hidden = screen !== 'summary';
    document.body.classList.toggle('is-running', screen === 'running');

    if (screen === 'idle') startHolo();
    else stopHolo();

    const video = $('video');
    if (screen === 'running' && lastScreen !== 'running') {
      scoreHistory = [];
      lastQuestionText = '';
      $('camWait').hidden = false;
      video.src = '/video_feed?t=' + Date.now();
      video.onload = () => { $('camWait').hidden = true; };
      requestAnimationFrame(resizeSparkCanvas);
    } else if (screen !== 'running' && lastScreen === 'running') {
      video.removeAttribute('src');
    }
    if (screen === 'summary' && lastScreen !== 'summary') loadSummary();
    lastScreen = screen;
  }

  function render(s) {
    const on = Boolean(s.server_online);
    const pill = $('srvPill');
    pill.className = 'pill ' + (on ? 'on' : 'off');
    $('srvText').textContent = on ? 'Server online' : 'Offline mode';

    const srvShort = $('srvShort');
    srvShort.textContent = on ? 'Online' : 'Offline';
    srvShort.className = on ? 'status-on' : 'status-off';

    $('nodeName').textContent = s.node_name || '—';
    $('flText').textContent = s.fl_status || s.model_version || '—';
    $('qCount').textContent = s.question_count + ' steps (1 cal + ' + Math.max(0, s.question_count - 1) + ' Qs)';
    $('qSeconds').textContent = s.question_seconds + ' s';
    showError(s.error ? 'Session error: ' + s.error : '');

    setScreen(s.screen);
    if (s.screen === 'running') renderLive(s, s.live || {});
  }

  function renderLive(s, l) {
    if (l.phase === 'STARTING' || l.question_index === undefined) {
      $('qText').textContent = 'Preparing camera and model…';
      $('phaseTag').textContent = 'PREPARING';
      $('phaseTag').className = 'phase cal';
      $('statusBadge').textContent = 'STARTING';
      $('statusBadge').className = 'badge cal';
      return;
    }

    $('camWait').hidden = true;
    const total = s.question_count;
    const idx = l.question_index;
    const base = l.phase === 'BASELINE';

    $('stepNo').textContent = idx + 1;
    $('stepTotal').textContent = total;

    const qEl = $('qText');
    if (l.question_text !== lastQuestionText) {
      lastQuestionText = l.question_text;
      qEl.textContent = l.question_text;
      qEl.classList.remove('q-swap');
      void qEl.offsetWidth;
      qEl.classList.add('q-swap');
    }

    const tag = $('phaseTag');
    tag.textContent = base ? 'CALIBRATION' : 'INTERVIEW';
    tag.className = 'phase' + (base ? ' cal' : '');

    const rem = Number(l.remaining || 0);
    $('remainText').textContent = rem.toFixed(1) + ' s';
    $('barFill').style.width = Math.max(0, Math.min(100, (rem / s.question_seconds) * 100)) + '%';

    const dots = $('dots');
    if (dots.children.length !== total) {
      dots.innerHTML = '';
      for (let i = 0; i < total; i++) dots.appendChild(document.createElement('span'));
    }
    Array.from(dots.children).forEach((d, i) => {
      d.className = i < idx ? 'done' : (i === idx ? 'now' : '');
    });

    const badge = $('statusBadge');
    const cam = $('camBox');
    const map = {
      CALIBRATING: ['LEARNING BASELINE', 'cal'],
      READY: ['MODEL READY', ''],
      NORMAL: ['NORMAL', 'normal'],
      ANOMALY: ['ANOMALY', 'anomaly'],
    };
    let [text, cls] = map[l.status] || ['—', ''];
    if (!l.person_detected) { text = 'NO PERSON DETECTED'; cls = ''; }
    badge.textContent = text;
    badge.className = 'badge ' + cls;
    cam.classList.toggle('anomaly', l.status === 'ANOMALY');

    $('mScore').textContent = l.score == null ? '— / —' : l.score.toFixed(4) + ' / ' + l.threshold.toFixed(4);
    $('mFace').textContent = base || l.face_dev == null ? '—' : Number(l.face_dev).toFixed(2);
    $('mAlerts').textContent = l.alerts ?? 0;
    $('mFps').textContent = Number(l.fps || 0).toFixed(1);

    if (l.score != null && l.threshold != null) {
      scoreHistory.push({
        score: Number(l.score),
        threshold: Number(l.threshold),
        anomaly: l.status === 'ANOMALY',
      });
      if (scoreHistory.length > MAX_HISTORY) scoreHistory.shift();
      drawSparkline();
    }

    $('btnNext').querySelector('span:last-child').textContent = base
      ? 'Finish calibration, go to questions'
      : (idx + 1 >= total ? 'Answered, finish session' : 'Answered, next question');
  }

  // --- Lightweight Sparkline (sıfır reflow) ---
  function drawSparkline() {
    if (!sparkCtx) return;
    const ctx = sparkCtx;
    const w = sparkW;
    const h = sparkH;
    ctx.clearRect(0, 0, w, h);

    if (scoreHistory.length < 2) {
      ctx.fillStyle = themeColors.muted;
      ctx.font = '12px -apple-system, system-ui, sans-serif';
      ctx.fillText('Awaiting post-calibration inference scores…', 2, h / 2 + 4);
      return;
    }

    let maxVal = 0.03;
    for (let i = 0; i < scoreHistory.length; i++) {
      const p = scoreHistory[i];
      if (p.score > maxVal) maxVal = p.score;
      if (p.threshold > maxVal) maxVal = p.threshold;
    }
    maxVal *= 1.18;

    const toX = (i) => (i / (MAX_HISTORY - 1)) * w;
    const toY = (v) => h - 8 - (Math.min(v, maxVal) / maxVal) * (h - 16);
    const offset = MAX_HISTORY - scoreHistory.length;

    const thrY = toY(scoreHistory[scoreHistory.length - 1].threshold);
    ctx.save();
    ctx.strokeStyle = themeColors.orange;
    ctx.lineWidth = 1.4;
    ctx.setLineDash([5, 5]);
    ctx.beginPath();
    ctx.moveTo(0, thrY);
    ctx.lineTo(w, thrY);
    ctx.stroke();
    ctx.restore();

    const lastPt = scoreHistory[scoreHistory.length - 1];
    ctx.beginPath();
    for (let i = 0; i < scoreHistory.length; i++) {
      const x = toX(offset + i);
      const y = toY(scoreHistory[i].score);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.strokeStyle = lastPt.anomaly ? themeColors.red : themeColors.cyan;
    ctx.lineWidth = 2.2;
    ctx.lineJoin = 'round';
    ctx.stroke();
  }

  // --- Summary ---
  async function loadSummary() {
    try {
      const res = await fetch('/api/session/summary');
      if (!res.ok) return;
      const data = await res.json();
      $('sAnswered').textContent = data.answered;
      renderDecision(data.decision);
      const flaggedIds = new Set((data.decision ? data.decision.flagged : []).map((f) => f.id));
      const body = $('sumRows');
      body.innerHTML = '';
      data.rows.forEach((r, i) => {
        const base = r.phase === 'BASELINE';
        const tr = document.createElement('tr');
        if (flaggedIds.has(r.id)) tr.className = 'flagged';
        const cells = [
          [(base ? 'Calibration' : 'Question ' + i) + ' · ' + r.text, ''],
          [r.frames, 'num'],
          [r.blinks, 'num'],
          [Number(r.avg_motion || 0).toFixed(4), 'num'],
          [base ? 'Baseline' : ratioText(r), base ? 'base' : (flaggedIds.has(r.id) ? 'bad' : 'ok')],
        ];
        cells.forEach(([v, c]) => {
          const td = document.createElement('td');
          td.textContent = v;
          if (c) td.className = c;
          tr.appendChild(td);
        });
        body.appendChild(tr);
      });
    } catch (e) { /* keep table empty */ }
  }

  const pct = (x) => Math.round(x * 100) + '%';

  function ratioText(r) {
    if (!r.scored) return 'No data';
    const times = r.anomalies ? ', ' + r.anomalies + (r.anomalies === 1 ? ' episode' : ' episodes') : '';
    return pct(r.anomaly_ratio) + times;
  }

  function renderDecision(d) {
    const box = $('decision');
    const list = $('decFlagged');
    list.innerHTML = '';
    list.hidden = true;
    if (!d) { box.hidden = true; return; }
    box.hidden = false;

    const texts = {
      clear: ['No further check required', 'Your behaviour was consistent with your calibrated baseline. You may proceed.'],
      review: ['Further check required', 'Your behaviour deviated noticeably from your baseline on some questions. Please proceed to the officer checkpoint.'],
      insufficient: ['Not enough data for an assessment', 'Please see an officer.'],
    };
    const [title, text] = texts[d.result] || ['—', ''];
    box.className = 'decision anim-rise delay-1 ' + d.result;
    $('decTitle').textContent = title;
    $('decText').textContent = text;
    $('decIconOk').toggleAttribute('hidden', d.result !== 'clear');
    $('decIconWarn').toggleAttribute('hidden', d.result === 'clear');

    $('sFlagged').textContent = d.flagged_count + ' / ' + d.evaluated_count;
    $('sFlagged').className = 'stat-val mono' + (d.flagged_count ? ' warn' : '');

    if (d.result === 'review' && d.flagged.length) {
      d.flagged.forEach((f) => {
        const li = document.createElement('li');
        const no = f.id.replace(/^Q(\d+).*/, 'Question $1');
        li.textContent = no + ': ' + pct(f.ratio) + ' · ' + f.text;
        list.appendChild(li);
      });
      list.hidden = false;
    }
  }

  function guard(fn) {
    return async () => {
      if (busy) return;
      busy = true;
      try { await fn(); } finally { setTimeout(() => { busy = false; }, 300); }
    };
  }

  $('btnStart').addEventListener('click', guard(() => post('/api/session/start')));
  $('btnNext').addEventListener('click', guard(() => post('/api/session/next')));
  $('btnStop').addEventListener('click', guard(() => post('/api/session/stop')));
  $('btnReset').addEventListener('click', guard(() => post('/api/session/reset')));

  window.addEventListener('resize', resizeSparkCanvas);
  startHolo();

  function connect() {
    const proto = location.protocol === 'https:' ? 'wss://' : 'ws://';
    const ws = new WebSocket(proto + location.host + '/ws');
    ws.onmessage = (ev) => render(JSON.parse(ev.data));
    ws.onclose = () => {
      $('srvText').textContent = 'Reconnecting…';
      setTimeout(connect, 1500);
    };
  }
  connect();
})();