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
        showError(body.message || ('İstek başarısız: ' + res.status));
      }
    } catch (e) {
      showError('Sunucuya ulaşılamadı. web_main.py çalışıyor mu?');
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
    $('srvText').textContent = on ? 'Sunucu çevrimiçi' : 'Çevrimdışı mod';
    $('srvShort').textContent = on ? 'Çevrimiçi' : 'Çevrimdışı (yerel çalışır)';
    $('srvShort').style.color = on ? '#047857' : '#C2410C';
    $('nodeName').textContent = s.node_name;
    $('flText').textContent = s.fl_status || s.model_version;
    $('qCount').textContent = s.question_count + ' adım (1 kalibrasyon + ' + (s.question_count - 1) + ' soru)';
    $('qSeconds').textContent = s.question_seconds + ' sn';
    showError(s.error ? 'Oturum hatası: ' + s.error : '');

    setScreen(s.screen);
    if (s.screen === 'running') renderLive(s, s.live || {});
  }

  function renderLive(s, l) {
    if (l.phase === 'STARTING' || l.question_index === undefined) {
      $('qText').textContent = 'Kamera ve model hazırlanıyor…';
      $('phaseTag').textContent = 'HAZIRLANIYOR';
      $('statusBadge').textContent = '—';
      return;
    }
    const total = s.question_count;
    const idx = l.question_index;
    const base = l.phase === 'BASELINE';
    $('stepNo').textContent = idx + 1;
    $('stepTotal').textContent = total;
    $('qText').textContent = l.question_text;
    const tag = $('phaseTag');
    tag.textContent = base ? 'KALİBRASYON' : 'MÜLAKAT';
    tag.className = 'phase' + (base ? ' cal' : '');

    $('remainText').textContent = l.remaining.toFixed(1) + ' sn';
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
      CALIBRATING: ['NORMAL HAL ÖĞRENİLİYOR', 'cal'],
      READY: ['MODEL HAZIR', ''],
      NORMAL: ['NORMAL', 'normal'],
      ANOMALY: ['ANOMALİ', 'anomaly'],
    };
    let [text, cls] = map[l.status] || ['—', ''];
    if (!l.person_detected) { text = 'KİŞİ ALGILANMADI'; cls = ''; }
    badge.textContent = text;
    badge.className = 'badge ' + cls;
    cam.classList.toggle('anomaly', l.status === 'ANOMALY');

    $('mScore').textContent = l.score == null ? '— / —' : l.score.toFixed(4) + ' / ' + l.threshold.toFixed(4);
    $('mFace').textContent = base ? '—' : l.face_dev.toFixed(2);
    $('mAlerts').textContent = l.alerts;
    $('mFps').textContent = l.fps.toFixed(1);

    $('btnNext').textContent = base
      ? 'Kalibrasyonu bitir, soruya geç'
      : (idx + 1 >= total ? 'Cevapladı, oturumu bitir' : 'Cevapladı, sonraki soru');
  }

  async function loadSummary() {
    try {
      const res = await fetch('/api/session/summary');
      if (!res.ok) return;
      const data = await res.json();
      $('sAnswered').textContent = data.answered;
      $('sAnomaly').textContent = data.anomaly_total;
      const body = $('sumRows');
      body.innerHTML = '';
      data.rows.forEach((r, i) => {
        const base = r.phase === 'BASELINE';
        const tr = document.createElement('tr');
        const cells = [
          [(base ? 'Kalibrasyon' : 'Soru ' + i) + ' · ' + r.text, ''],
          [r.frames, 'num'],
          [r.blinks, 'num'],
          [r.avg_motion.toFixed(4), 'num'],
          [base ? 'Taban' : (r.anomalies ? r.anomalies + ' kez' : 'Yok'), base ? 'base' : (r.anomalies ? 'bad' : 'ok')],
        ];
        cells.forEach(([v, c]) => {
          const td = document.createElement('td');
          td.textContent = v;
          if (c) td.className = c;
          tr.appendChild(td);
        });
        body.appendChild(tr);
      });
    } catch (e) { /* özet yüklenemezse tablo boş kalır */ }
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
      $('srvText').textContent = 'Arayüz bağlantısı koptu';
      setTimeout(connect, 1500);
    };
  }
  connect();
})();
