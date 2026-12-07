// Kiosk web arayüzü: durum WebSocket ile gelir, butonlar REST uçlarını çağırır.
(function () {
  const $ = (id) => document.getElementById(id);
  let lastScreen = null;
  let busy = false;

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
    const video = $('video');
    if (screen === 'running' && lastScreen !== 'running') {
      $('camWait').hidden = false;
      video.src = '/video_feed?t=' + Date.now();
      video.onload = () => { $('camWait').hidden = true; };
    } else if (screen !== 'running' && lastScreen === 'running') {
      video.removeAttribute('src');
    }
    if (screen === 'summary' && lastScreen !== 'summary') loadSummary();
    lastScreen = screen;
  }

  function render(s) {
    const on = s.server_online;
    const pill = $('srvPill');
    pill.className = 'pill ' + (on ? 'on' : 'off');
    $('srvText').textContent = on ? 'Server online' : 'Offline mode';
    $('srvShort').textContent = on ? 'Online' : 'Offline';
    $('srvShort').style.color = on ? '#047857' : '#C2410C';
    $('nodeName').textContent = s.node_name;
    $('flText').textContent = s.fl_status || s.model_version;
    $('qCount').textContent = s.question_count + ' steps (1 calibration + ' + (s.question_count - 1) + ' questions)';
    $('qSeconds').textContent = s.question_seconds + ' s';
    showError(s.error ? 'Session error: ' + s.error : '');

    setScreen(s.screen);
    if (s.screen === 'running') renderLive(s, s.live || {});
  }

  function renderLive(s, l) {
    if (l.phase === 'STARTING' || l.question_index === undefined) {
      $('qText').textContent = 'Preparing camera and model…';
      $('phaseTag').textContent = 'PREPARING';
      $('statusBadge').textContent = '—';
      return;
    }
    $('camWait').hidden = true; // ilk canlı durum geldi, kamera akışı başladı
    const total = s.question_count;
    const idx = l.question_index;
    const base = l.phase === 'BASELINE';
    $('stepNo').textContent = idx + 1;
    $('stepTotal').textContent = total;
    $('qText').textContent = l.question_text;
    const tag = $('phaseTag');
    tag.textContent = base ? 'CALIBRATION' : 'INTERVIEW';
    tag.className = 'phase' + (base ? ' cal' : '');

    $('remainText').textContent = l.remaining.toFixed(1) + ' s';
    $('barFill').style.width = Math.max(0, (l.remaining / s.question_seconds) * 100) + '%';

    const dots = $('dots');
    if (dots.children.length !== total) {
      dots.innerHTML = '';
      for (let i = 0; i < total; i++) dots.appendChild(document.createElement('span'));
    }
    Array.from(dots.children).forEach((d, i) => { d.className = i < idx ? 'done' : (i === idx ? 'now' : ''); });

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
    $('mFace').textContent = base ? '—' : l.face_dev.toFixed(2);
    $('mAlerts').textContent = l.alerts;
    $('mFps').textContent = l.fps.toFixed(1);

    $('btnNext').textContent = base
      ? 'Finish calibration, go to questions'
      : (idx + 1 >= total ? 'Answered, finish session' : 'Answered, next question');
  }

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
          [r.avg_motion.toFixed(4), 'num'],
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
    } catch (e) { /* if the summary cannot be loaded the table stays empty */ }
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
    box.className = 'decision ' + d.result;
    $('decTitle').textContent = title;
    $('decText').textContent = text;
    // SVG öğelerinde .hidden özelliği yok, öznitelikle gizle
    $('decIconOk').toggleAttribute('hidden', d.result !== 'clear');
    $('decIconWarn').toggleAttribute('hidden', d.result === 'clear');
    $('sFlagged').textContent = d.flagged_count + ' / ' + d.evaluated_count;
    $('sFlagged').className = 'stat-val' + (d.flagged_count ? ' warn' : '');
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

  // Durum akışı: WebSocket, kopunca yeniden bağlanır
  function connect() {
    const proto = location.protocol === 'https:' ? 'wss://' : 'ws://';
    const ws = new WebSocket(proto + location.host + '/ws');
    ws.onmessage = (ev) => render(JSON.parse(ev.data));
    ws.onclose = () => {
      $('srvText').textContent = 'Connection to the interface lost';
      setTimeout(connect, 1500);
    };
  }
  connect();
})();
