// FL Behavior Network — Browser Edge AI (MediaPipe Tasks Vision WASM + No-Camera Demo Mode)
import {
  FilesetResolver,
  PoseLandmarker,
  FaceLandmarker,
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs";

const $ = (id) => document.getElementById(id);

const QUESTION_SECONDS = 15;
const QUESTIONS = [
  { id: "Q0_BASELINE", phase: "BASELINE", text: "Calibration: Please look at the camera and breathe normally." },
  { id: "Q1_PURPOSE", phase: "INTERVIEW", text: "What is the primary purpose of your trip to the country?" },
  { id: "Q2_DURATION", phase: "INTERVIEW", text: "How long do you plan to stay in the country?" },
  { id: "Q3_ACCOMMODATION", phase: "INTERVIEW", text: "Where will you be staying during your visit?" },
  { id: "Q4_RETURN", phase: "INTERVIEW", text: "Do you have a return ticket? When are you planning to return home?" },
  { id: "Q5_FINANCES", phase: "INTERVIEW", text: "Who is paying for your trip, and how will you cover your expenses?" },
];

const UPPER_BODY_INDICES = [0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24];
const UPPER_BODY_EDGES = [
  [0, 1], [0, 2], [1, 3], [2, 4],
  [5, 6], [5, 7], [7, 9], [6, 8], [8, 10],
  [5, 11], [6, 12], [11, 12], [0, 5], [0, 6],
];
const LEFT_EYE_IDX = [33, 160, 158, 133, 153, 144];
const RIGHT_EYE_IDX = [362, 385, 387, 263, 373, 380];

// --- Theme & Cached Colors ---
const themeColors = { cyan: "#64d2ff", orange: "#ff9f0a", red: "#ff453a", muted: "#71717a" };
let sparkW = 500;
const sparkH = 68;
let sparkCtx = null;

function cacheThemeColors() {
  const s = getComputedStyle(document.documentElement);
  themeColors.cyan = s.getPropertyValue("--cyan").trim() || "#64d2ff";
  themeColors.orange = s.getPropertyValue("--orange").trim() || "#ff9f0a";
  themeColors.red = s.getPropertyValue("--red").trim() || "#ff453a";
  themeColors.muted = s.getPropertyValue("--text-3").trim() || "#71717a";
}

function applyTheme(theme) {
  document.documentElement.setAttribute("data-theme", theme);
  localStorage.setItem("fl-demo-theme", theme);
  $("themeLight").classList.toggle("active", theme === "light");
  $("themeDark").classList.toggle("active", theme === "dark");
  cacheThemeColors();
  drawSparkline();
}
applyTheme(localStorage.getItem("fl-demo-theme") || "dark");
$("themeLight").addEventListener("click", () => applyTheme("light"));
$("themeDark").addEventListener("click", () => applyTheme("dark"));

function showError(msg) {
  const box = $("errorBox");
  if (!msg) { box.hidden = true; return; }
  box.textContent = msg;
  box.hidden = false;
}

// --- MediaPipe Lazy Loader (runs once, cached by browser) ---
let poseLandmarker = null;
let faceLandmarker = null;
let faceContourPairs = [];
let faceIrisPairs = [];

async function ensureMediaPipe() {
  if (poseLandmarker && faceLandmarker) return;
  $("camWaitText").textContent = "Loading MediaPipe Pose & Face models (runs locally in browser)…";
  const vision = await FilesetResolver.forVisionTasks(
    "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm"
  );
  poseLandmarker = await PoseLandmarker.createFromOptions(vision, {
    baseOptions: {
      modelAssetPath: "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task",
      delegate: "GPU",
    },
    runningMode: "VIDEO",
    numPoses: 1,
    minPoseDetectionConfidence: 0.5,
    minTrackingConfidence: 0.5,
  });
  faceLandmarker = await FaceLandmarker.createFromOptions(vision, {
    baseOptions: {
      modelAssetPath: "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
      delegate: "GPU",
    },
    runningMode: "VIDEO",
    numFaces: 1,
    minFaceDetectionConfidence: 0.5,
    minTrackingConfidence: 0.5,
  });

  const contours = FaceLandmarker.FACE_LANDMARKS_CONTOURS || [];
  const lIris = FaceLandmarker.FACE_LANDMARKS_LEFT_IRIS || [];
  const rIris = FaceLandmarker.FACE_LANDMARKS_RIGHT_IRIS || [];
  faceContourPairs = contours.map((c) => [c.start, c.end]);
  faceIrisPairs = [...lIris, ...rIris].map((c) => [c.start, c.end]);
}

// --- Kinematics & Anomaly Engine (mirrors edge-node/src/model/scorer.py) ---
let session = null;
let mediaStream = null;
let loopRaf = null;
let lastVideoTime = -1;
let scoreHistory = [];
const MAX_HISTORY = 80;

function createSession(mode) {
  return {
    mode, // "camera" | "demo"
    running: true,
    qIndex: 0,
    stepStartMs: performance.now(),
    calibrated: false,
    threshold: 0.03,
    baselinePoses: [],
    baselineMotions: [],
    baselineFaces: [],
    meanPose: null,
    meanMotion: 0.01,
    meanFace: [0, 0, 0.25, 0.05],
    prevNormPose: null,
    smoothScore: 0,
    alerts: 0,
    lastAlertMs: 0,
    wasBlinking: false,
    demoSpikeUntil: 0,
    fpsFrames: 0,
    fpsLastMs: performance.now(),
    fps: 0,
    stats: QUESTIONS.map((q) => ({
      id: q.id,
      phase: q.phase,
      text: q.text,
      frames: 0,
      blinks: 0,
      motionSum: 0,
      scored: 0,
      anomalousFrames: 0,
      episodes: 0,
      inEpisode: false,
    })),
  };
}

function normalizePose(joints) {
  // Center on shoulder midpoint, scale by shoulder width
  const ls = joints[5];
  const rs = joints[6];
  const cx = (ls.x + rs.x) * 0.5;
  const cy = (ls.y + rs.y) * 0.5;
  const cz = (ls.z + rs.z) * 0.5;
  const scale = Math.max(Math.hypot(ls.x - rs.x, ls.y - rs.y), 0.12);
  return joints.map((j) => ({
    x: (j.x - cx) / scale,
    y: (j.y - cy) / scale,
    z: (j.z - cz) / scale,
    v: j.v,
  }));
}

function poseDistance(a, b) {
  let sum = 0;
  let wSum = 0;
  for (let i = 0; i < a.length; i++) {
    const w = Math.max(0.15, Math.min(a[i].v, b[i].v));
    const dx = a[i].x - b[i].x;
    const dy = a[i].y - b[i].y;
    sum += w * (dx * dx + dy * dy);
    wSum += w;
  }
  return Math.sqrt(sum / Math.max(wSum, 1e-6));
}

function extractFaceMetrics(flm) {
  if (!flm || flm.length < 468) {
    return { ear: 0.30, mar: 0.05, yaw: 0, gaze: 0, brow: 0.25 };
  }
  const dist = (i, j) => Math.hypot(flm[i].x - flm[j].x, flm[i].y - flm[j].y);
  const earOf = (idx) => {
    const v1 = dist(idx[1], idx[5]);
    const v2 = dist(idx[2], idx[4]);
    const h = dist(idx[0], idx[3]);
    return h > 1e-6 ? (v1 + v2) / (2 * h) : 0.3;
  };
  const ear = (earOf(LEFT_EYE_IDX) + earOf(RIGHT_EYE_IDX)) * 0.5;
  const mar = dist(13, 14) / Math.max(dist(78, 308), 1e-6);
  const dLeft = Math.abs(flm[1].x - flm[234].x);
  const dRight = Math.abs(flm[454].x - flm[1].x);
  const yaw = (dRight - dLeft) / (dRight + dLeft + 1e-6);
  let gaze = 0;
  if (flm.length >= 478) {
    const lRatio = (flm[468].x - flm[33].x) / (flm[133].x - flm[33].x + 1e-6);
    const rRatio = (flm[473].x - flm[362].x) / (flm[263].x - flm[362].x + 1e-6);
    gaze = Math.abs((lRatio + rRatio) * 0.5 - 0.5);
  }
  const eyeDist = Math.max(dist(33, 263), 1e-6);
  const brow = (Math.abs(flm[105].y - flm[159].y) + Math.abs(flm[334].y - flm[386].y)) * 0.5 / eyeDist;
  return { ear, mar, yaw, gaze, brow };
}

function calibrateModel(s) {
  if (s.calibrated) return;
  s.calibrated = true;
  if (s.baselinePoses.length < 6) {
    s.threshold = 0.03;
    return;
  }
  // Mean pose across baseline
  const n = s.baselinePoses.length;
  const meanPose = Array.from({ length: 13 }, (_, j) => ({ x: 0, y: 0, z: 0, v: 1 }));
  for (const p of s.baselinePoses) {
    for (let j = 0; j < 13; j++) {
      meanPose[j].x += p[j].x / n;
      meanPose[j].y += p[j].y / n;
      meanPose[j].z += p[j].z / n;
    }
  }
  s.meanPose = meanPose;
  s.meanMotion = s.baselineMotions.reduce((a, b) => a + b, 0) / Math.max(s.baselineMotions.length, 1);

  if (s.baselineFaces.length > 0) {
    const fn = s.baselineFaces.length;
    s.meanFace = [0, 1, 2, 3].map((k) => s.baselineFaces.reduce((acc, f) => acc + f[k], 0) / fn);
  }

  // Personal threshold tau = max(q95 * 1.8, 0.008)
  const valScores = [];
  for (let i = 0; i < n; i++) {
    const posErr = poseDistance(s.baselinePoses[i], meanPose);
    const motErr = Math.abs((s.baselineMotions[i] || 0) - s.meanMotion);
    valScores.push(0.4 * posErr + 0.6 * motErr);
  }
  valScores.sort((a, b) => a - b);
  const q95 = valScores[Math.min(valScores.length - 1, Math.floor(valScores.length * 0.95))];
  s.threshold = Math.max(q95 * 1.8, 0.018);
}

// --- Procedural Demo Skeleton Generator (No-Camera Mode) ---
const DEMO_BASE = [
  [0.50, 0.28], [0.48, 0.25], [0.52, 0.25], [0.45, 0.27], [0.55, 0.27],
  [0.39, 0.45], [0.61, 0.45], [0.33, 0.64], [0.67, 0.64],
  [0.37, 0.80], [0.63, 0.80], [0.43, 0.84], [0.57, 0.84],
];

function generateDemoFrame(s, nowMs) {
  const t = nowMs * 0.001;
  const qId = QUESTIONS[s.qIndex]?.id || "Q0_BASELINE";
  // Auto-inject realistic deviation during Q3/Q4 or manual spike button
  const autoSpike = (qId === "Q3_ACCOMMODATION" && Math.sin(t * 0.9) > 0.45) ||
                    (qId === "Q4_RETURN" && Math.sin(t * 1.15) > 0.35);
  const spiking = nowMs < s.demoSpikeUntil || autoSpike;

  const breath = Math.sin(t * 2.0) * 0.004;
  const jitter = spiking ? Math.sin(t * 13.0) * 0.032 : Math.sin(t * 2.7) * 0.003;
  const headTurn = spiking ? Math.sin(t * 6.5) * 0.048 : Math.sin(t * 1.3) * 0.004;
  const armLift = spiking ? Math.abs(Math.sin(t * 7.5)) * 0.095 : 0;

  const joints = DEMO_BASE.map(([bx, by], i) => {
    let x = bx;
    let y = by + breath;
    if (i < 5) x += headTurn;
    if (i === 5 || i === 6) y -= armLift * 0.25;
    if (i === 7 || i === 8) { x += jitter * 0.8; y -= armLift * 0.55; }
    if (i === 9 || i === 10) { x += jitter * 1.4; y -= armLift; }
    return { x, y, z: 0, v: 0.96 };
  });

  const blinking = Math.sin(t * 1.7) > 0.96;
  const faceMetrics = {
    ear: blinking ? 0.16 : 0.31,
    mar: spiking ? 0.24 : 0.06,
    yaw: headTurn * 5.2,
    gaze: spiking ? 0.28 : 0.03,
    brow: spiking ? 0.19 : 0.25,
  };
  return { joints, faceLandmarks: null, faceMetrics, headOffset: headTurn, blinking };
}

// --- Canvas Rendering (Black Background, Identity-Free Skeleton + Face Mesh) ---
function drawLiveSkeleton(ctx, w, h, joints, faceLandmarks, isAnomaly, demoInfo) {
  ctx.fillStyle = "#04060a";
  ctx.fillRect(0, 0, w, h);

  // Subtle dark grid
  ctx.strokeStyle = "rgba(255, 255, 255, 0.03)";
  ctx.lineWidth = 1;
  for (let gx = 80; gx < w; gx += 80) {
    ctx.beginPath(); ctx.moveTo(gx, 0); ctx.lineTo(gx, h); ctx.stroke();
  }
  for (let gy = 80; gy < h; gy += 80) {
    ctx.beginPath(); ctx.moveTo(0, gy); ctx.lineTo(w, gy); ctx.stroke();
  }

  if (!joints) return;

  const bodyColor = isAnomaly ? "#ff453a" : "#30d158";
  const faceColor = isAnomaly ? "#ff6961" : "#64d2ff";
  const irisColor = "#ffd60a";

  // Mirror X horizontally so movement matches natural mirror perspective
  const px = (x) => (1 - x) * w;
  const py = (y) => y * h;

  // Body skeleton edges
  ctx.strokeStyle = bodyColor;
  ctx.lineWidth = 3.2;
  ctx.lineCap = "round";
  for (const [a, b] of UPPER_BODY_EDGES) {
    if (joints[a].v < 0.3 || joints[b].v < 0.3) continue;
    ctx.beginPath();
    ctx.moveTo(px(joints[a].x), py(joints[a].y));
    ctx.lineTo(px(joints[b].x), py(joints[b].y));
    ctx.stroke();
  }

  // Body joints
  for (let i = 0; i < joints.length; i++) {
    if (joints[i].v < 0.3) continue;
    ctx.fillStyle = i < 5 ? faceColor : bodyColor;
    ctx.beginPath();
    ctx.arc(px(joints[i].x), py(joints[i].y), i < 5 ? 4 : 5.5, 0, Math.PI * 2);
    ctx.fill();
  }

  // Real FaceMesh contours + irises (camera mode)
  if (faceLandmarks && faceLandmarks.length >= 468) {
    ctx.strokeStyle = faceColor;
    ctx.lineWidth = 1.25;
    ctx.beginPath();
    for (const [a, b] of faceContourPairs) {
      ctx.moveTo(px(faceLandmarks[a].x), py(faceLandmarks[a].y));
      ctx.lineTo(px(faceLandmarks[b].x), py(faceLandmarks[b].y));
    }
    ctx.stroke();

    ctx.strokeStyle = irisColor;
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    for (const [a, b] of faceIrisPairs) {
      if (faceLandmarks[a] && faceLandmarks[b]) {
        ctx.moveTo(px(faceLandmarks[a].x), py(faceLandmarks[a].y));
        ctx.lineTo(px(faceLandmarks[b].x), py(faceLandmarks[b].y));
      }
    }
    ctx.stroke();
  } else if (demoInfo) {
    // Stylized wireframe face for Demo Mode
    const nx = px(joints[0].x);
    const ny = py(joints[0].y);
    ctx.strokeStyle = faceColor;
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.ellipse(nx, ny, 44, 58, 0, 0, Math.PI * 2);
    ctx.stroke();

    // Eyes & Mouth
    ctx.beginPath();
    const eyeH = demoInfo.blinking ? 1 : 6;
    ctx.ellipse(nx - 16, ny - 12, 10, eyeH, 0, 0, Math.PI * 2);
    ctx.ellipse(nx + 16, ny - 12, 10, eyeH, 0, 0, Math.PI * 2);
    ctx.stroke();

    ctx.beginPath();
    ctx.ellipse(nx, ny + 22, 16, 4 + demoInfo.faceMetrics.mar * 22, 0, 0, Math.PI * 2);
    ctx.stroke();
  }
}

// --- Session Step Control ---
function updateQuestionUI(s) {
  const q = QUESTIONS[s.qIndex];
  const base = q.phase === "BASELINE";
  $("stepNo").textContent = s.qIndex + 1;
  $("stepTotal").textContent = QUESTIONS.length;

  const qEl = $("qText");
  qEl.textContent = q.text;
  qEl.classList.remove("q-swap");
  void qEl.offsetWidth;
  qEl.classList.add("q-swap");

  const tag = $("phaseTag");
  tag.textContent = base ? "CALIBRATION" : "INTERVIEW";
  tag.className = "phase" + (base ? " cal" : "");

  const dots = $("dots");
  if (dots.children.length !== QUESTIONS.length) {
    dots.innerHTML = "";
    for (let i = 0; i < QUESTIONS.length; i++) dots.appendChild(document.createElement("span"));
  }
  Array.from(dots.children).forEach((d, i) => {
    d.className = i < s.qIndex ? "done" : (i === s.qIndex ? "now" : "");
  });

  $("btnSpike").hidden = !(s.mode === "demo" && !base);
  $("btnNext").querySelector("span").textContent = base
    ? "Finish calibration, go to questions"
    : (s.qIndex + 1 >= QUESTIONS.length ? "Answered, finish session" : "Answered, next question");
}

function advanceQuestion() {
  if (!session || !session.running) return;
  if (session.qIndex === 0) calibrateModel(session);

  if (session.qIndex + 1 >= QUESTIONS.length) {
    finishSession();
    return;
  }
  session.qIndex += 1;
  session.stepStartMs = performance.now();
  updateQuestionUI(session);
}

// --- Main Loop ---
function runFrame(nowMs) {
  if (!session || !session.running) return;
  loopRaf = requestAnimationFrame(runFrame);

  // FPS counter
  session.fpsFrames += 1;
  if (nowMs - session.fpsLastMs >= 500) {
    session.fps = (session.fpsFrames * 1000) / (nowMs - session.fpsLastMs);
    session.fpsFrames = 0;
    session.fpsLastMs = nowMs;
    $("mFps").textContent = session.fps.toFixed(1);
  }

  // Timer
  const elapsed = (nowMs - session.stepStartMs) / 1000;
  const remaining = Math.max(0, QUESTION_SECONDS - elapsed);
  $("remainText").textContent = remaining.toFixed(1) + " s";
  $("barFill").style.width = ((remaining / QUESTION_SECONDS) * 100) + "%";
  if (remaining <= 0) {
    advanceQuestion();
    if (!session || !session.running) return;
  }

  // Acquire joints + face metrics
  let joints = null;
  let faceLandmarks = null;
  let faceMetrics = { ear: 0.3, mar: 0.05, yaw: 0, gaze: 0, brow: 0.25 };
  let demoInfo = null;

  if (session.mode === "camera") {
    const video = $("hiddenCam");
    if (video.readyState < 2 || video.currentTime === lastVideoTime) return;
    lastVideoTime = video.currentTime;
    const poseRes = poseLandmarker.detectForVideo(video, nowMs);
    const faceRes = faceLandmarker.detectForVideo(video, nowMs);

    if (poseRes.landmarks && poseRes.landmarks.length > 0) {
      const lm = poseRes.landmarks[0];
      joints = UPPER_BODY_INDICES.map((idx) => ({
        x: lm[idx].x,
        y: lm[idx].y,
        z: lm[idx].z,
        v: lm[idx].visibility ?? 0.9,
      }));
    }
    if (faceRes.faceLandmarks && faceRes.faceLandmarks.length > 0) {
      faceLandmarks = faceRes.faceLandmarks[0];
      faceMetrics = extractFaceMetrics(faceLandmarks);
    }
  } else {
    demoInfo = generateDemoFrame(session, nowMs);
    joints = demoInfo.joints;
    faceMetrics = demoInfo.faceMetrics;
  }

  const stat = session.stats[session.qIndex];
  const base = QUESTIONS[session.qIndex].phase === "BASELINE";
  let isAnomaly = false;
  let statusText = base ? "LEARNING BASELINE" : "NORMAL";
  let statusCls = base ? "cal" : "normal";

  if (!joints) {
    statusText = "NO PERSON DETECTED";
    statusCls = "";
  } else {
    stat.frames += 1;
    const blinking = faceMetrics.ear < 0.21;
    if (blinking && !session.wasBlinking) stat.blinks += 1;
    session.wasBlinking = blinking;

    const normPose = normalizePose(joints);
    const motion = session.prevNormPose ? poseDistance(normPose, session.prevNormPose) : 0;
    session.prevNormPose = normPose;
    stat.motionSum += motion;

    const faceVec = [faceMetrics.yaw, faceMetrics.gaze, faceMetrics.brow, faceMetrics.mar];

    if (base) {
      if (session.baselinePoses.length < 180) {
        session.baselinePoses.push(normPose);
        session.baselineMotions.push(motion);
        session.baselineFaces.push(faceVec);
      }
      $("mScore").textContent = "— / —";
      $("mFace").textContent = "—";
    } else {
      const posErr = session.meanPose ? poseDistance(normPose, session.meanPose) : 0;
      const motErr = Math.abs(motion - session.meanMotion);
      const faceDev = Math.hypot(
        faceVec[0] - session.meanFace[0],
        faceVec[1] - session.meanFace[1],
        faceVec[2] - session.meanFace[2],
        faceVec[3] - session.meanFace[3]
      );
      const rawScore = 0.4 * posErr + 0.6 * motErr + 0.12 * Math.max(0, faceDev - 0.10);
      session.smoothScore = session.smoothScore === 0 ? rawScore : (0.72 * session.smoothScore + 0.28 * rawScore);

      isAnomaly = session.smoothScore > session.threshold;
      stat.scored += 1;
      if (isAnomaly) {
        stat.anomalousFrames += 1;
        if (!stat.inEpisode) {
          stat.episodes += 1;
          stat.inEpisode = true;
        }
        if (nowMs - session.lastAlertMs > 2500) {
          session.alerts += 1;
          session.lastAlertMs = nowMs;
          $("mAlerts").textContent = session.alerts;
        }
        statusText = "ANOMALY";
        statusCls = "anomaly";
      } else {
        stat.inEpisode = false;
      }

      $("mScore").textContent = session.smoothScore.toFixed(4) + " / " + session.threshold.toFixed(4);
      $("mFace").textContent = faceDev.toFixed(2);

      scoreHistory.push({ score: session.smoothScore, threshold: session.threshold, anomaly: isAnomaly });
      if (scoreHistory.length > MAX_HISTORY) scoreHistory.shift();
      drawSparkline();
    }
  }

  const badge = $("statusBadge");
  badge.textContent = statusText;
  badge.className = "badge " + statusCls;
  $("camBox").classList.toggle("anomaly", isAnomaly);

  const canvas = $("liveCanvas");
  const ctx = canvas.getContext("2d");
  drawLiveSkeleton(ctx, canvas.width, canvas.height, joints, faceLandmarks, isAnomaly, demoInfo);
}

// --- Session Lifecycle ---
function stopMedia() {
  if (loopRaf) { cancelAnimationFrame(loopRaf); loopRaf = null; }
  if (mediaStream) {
    mediaStream.getTracks().forEach((t) => t.stop());
    mediaStream = null;
  }
  const video = $("hiddenCam");
  video.srcObject = null;
  lastVideoTime = -1;
}

function setScreen(screen) {
  $("screenIdle").hidden = screen !== "idle";
  $("screenRun").hidden = screen !== "running";
  $("screenSummary").hidden = screen !== "summary";
  document.body.classList.toggle("is-running", screen === "running");

  if (screen === "idle") startHolo();
  else stopHolo();
}

async function startSession(mode) {
  showError("");
  stopMedia();
  scoreHistory = [];
  session = createSession(mode);

  setScreen("running");
  updateQuestionUI(session);
  $("mScore").textContent = "— / —";
  $("mFace").textContent = "—";
  $("mAlerts").textContent = "0";
  $("mFps").textContent = "—";
  $("camBox").classList.remove("anomaly");
  requestAnimationFrame(resizeSparkCanvas);

  const pill = $("modePill");
  if (mode === "camera") {
    pill.className = "pill on";
    $("modeText").textContent = "Live Camera · Local WASM";
    $("hudSourceTag").textContent = "Raw frames deleted · browser-only skeleton";
    $("camWait").hidden = false;
    try {
      await ensureMediaPipe();
      $("camWaitText").textContent = "Requesting camera access…";
      mediaStream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 960 }, height: { ideal: 540 }, facingMode: "user" },
        audio: false,
      });
      const video = $("hiddenCam");
      video.srcObject = mediaStream;
      await video.play();
      $("camWait").hidden = true;
      session.stepStartMs = performance.now();
      loopRaf = requestAnimationFrame(runFrame);
    } catch (err) {
      stopMedia();
      session = null;
      setScreen("idle");
      showError("Camera unavailable or permission denied. You can click 'Try Demo (No Camera)' to test the full system without a webcam.");
    }
  } else {
    pill.className = "pill demo";
    $("modeText").textContent = "Simulated Demo Mode";
    $("hudSourceTag").textContent = "Simulated skeleton stream · no camera required";
    $("camWait").hidden = true;
    session.stepStartMs = performance.now();
    loopRaf = requestAnimationFrame(runFrame);
  }
}

function finishSession() {
  if (!session) return;
  session.running = false;
  stopMedia();
  renderSummary(session);
  setScreen("summary");
}

function renderSummary(s) {
  const interviewStats = s.stats.filter((r) => r.phase === "INTERVIEW");
  const evaluated = interviewStats.filter((r) => r.scored > 0);
  const flagged = evaluated.filter((r) => (r.anomalousFrames / r.scored) >= 0.20);
  const totalScored = evaluated.reduce((acc, r) => acc + r.scored, 0);
  const totalAnom = evaluated.reduce((acc, r) => acc + r.anomalousFrames, 0);
  const overallRatio = totalScored > 0 ? totalAnom / totalScored : 0;

  let result = "clear";
  if (evaluated.length < 2) result = "insufficient";
  else if (flagged.length >= 2 || overallRatio >= 0.15) result = "review";

  const texts = {
    clear: ["No further check required", "Your behaviour was consistent with your calibrated baseline. You may proceed."],
    review: ["Further check required", "Your behaviour deviated noticeably from your baseline on some questions. Please proceed to the officer checkpoint."],
    insufficient: ["Not enough data for an assessment", "Fewer than 2 interview questions had sufficient frames. Please see an officer."],
  };
  const [title, text] = texts[result];
  const box = $("decision");
  box.className = "decision anim-rise delay-1 " + result;
  $("decTitle").textContent = title;
  $("decText").textContent = text;
  $("decIconOk").toggleAttribute("hidden", result !== "clear");
  $("decIconWarn").toggleAttribute("hidden", result === "clear");

  const list = $("decFlagged");
  list.innerHTML = "";
  list.hidden = true;
  if (result === "review" && flagged.length) {
    flagged.forEach((f) => {
      const li = document.createElement("li");
      const ratio = Math.round((f.anomalousFrames / f.scored) * 100);
      li.textContent = f.id.replace(/^Q(\d+).*/, "Question $1") + ": " + ratio + "% · " + f.text;
      list.appendChild(li);
    });
    list.hidden = false;
  }

  $("sAnswered").textContent = evaluated.length;
  $("sFlagged").textContent = flagged.length + " / " + evaluated.length;
  $("sFlagged").className = "stat-val mono" + (flagged.length ? " warn" : "");

  const flaggedIds = new Set(flagged.map((f) => f.id));
  const body = $("sumRows");
  body.innerHTML = "";
  s.stats.forEach((r, i) => {
    const base = r.phase === "BASELINE";
    const tr = document.createElement("tr");
    if (flaggedIds.has(r.id)) tr.className = "flagged";
    const avgMot = r.frames > 0 ? r.motionSum / r.frames : 0;
    let rateText = "Baseline";
    let rateCls = "base";
    if (!base) {
      if (r.scored === 0) {
        rateText = "No data";
        rateCls = "base";
      } else {
        const pct = Math.round((r.anomalousFrames / r.scored) * 100);
        const ep = r.episodes ? `, ${r.episodes} ${r.episodes === 1 ? "episode" : "episodes"}` : "";
        rateText = `${pct}%${ep}`;
        rateCls = flaggedIds.has(r.id) ? "bad" : "ok";
      }
    }
    const cells = [
      [(base ? "Calibration" : "Question " + i) + " · " + r.text, ""],
      [r.frames, "num"],
      [r.blinks, "num"],
      [avgMot.toFixed(4), "num"],
      [rateText, rateCls],
    ];
    cells.forEach(([v, c]) => {
      const td = document.createElement("td");
      td.textContent = v;
      if (c) td.className = c;
      tr.appendChild(td);
    });
    body.appendChild(tr);
  });
}

// --- Sparkline Chart ---
function resizeSparkCanvas() {
  const canvas = $("sparkCanvas");
  if (!canvas || !canvas.clientWidth) return;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  sparkW = canvas.clientWidth;
  canvas.width = Math.floor(sparkW * dpr);
  canvas.height = Math.floor(sparkH * dpr);
  sparkCtx = canvas.getContext("2d");
  sparkCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
  drawSparkline();
}

function drawSparkline() {
  if (!sparkCtx) return;
  const ctx = sparkCtx;
  ctx.clearRect(0, 0, sparkW, sparkH);

  if (scoreHistory.length < 2) {
    ctx.fillStyle = themeColors.muted;
    ctx.font = "12px -apple-system, system-ui, sans-serif";
    ctx.fillText("Awaiting post-calibration inference scores…", 2, sparkH / 2 + 4);
    return;
  }

  let maxVal = 0.03;
  for (const p of scoreHistory) {
    if (p.score > maxVal) maxVal = p.score;
    if (p.threshold > maxVal) maxVal = p.threshold;
  }
  maxVal *= 1.18;

  const toX = (i) => (i / (MAX_HISTORY - 1)) * sparkW;
  const toY = (v) => sparkH - 8 - (Math.min(v, maxVal) / maxVal) * (sparkH - 16);
  const offset = MAX_HISTORY - scoreHistory.length;

  const thrY = toY(scoreHistory[scoreHistory.length - 1].threshold);
  ctx.save();
  ctx.strokeStyle = themeColors.orange;
  ctx.lineWidth = 1.4;
  ctx.setLineDash([5, 5]);
  ctx.beginPath();
  ctx.moveTo(0, thrY);
  ctx.lineTo(sparkW, thrY);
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
  ctx.lineJoin = "round";
  ctx.stroke();
}

// --- Idle 3D Skeleton Hologram ---
let holoRaf = null;
let pointerX = 0, pointerY = 0, smoothX = 0, smoothY = 0;

const HOLO_NODES = [
  [0, -0.58, 0.08], [-0.11, -0.66, 0.04], [0.11, -0.66, 0.04],
  [-0.23, -0.60, -0.04], [0.23, -0.60, -0.04],
  [-0.46, -0.14, 0.0], [0.46, -0.14, 0.0],
  [-0.62, 0.28, 0.08], [0.62, 0.28, 0.08],
  [-0.50, 0.64, 0.18], [0.50, 0.64, 0.18],
  [-0.30, 0.62, -0.04], [0.30, 0.62, -0.04],
];
const ORBIT_DOTS = Array.from({ length: 24 }, (_, i) => {
  const phi = Math.acos(1 - (2 * (i + 0.5)) / 24);
  const theta = Math.PI * (1 + Math.sqrt(5)) * i;
  return { x: Math.sin(phi) * Math.cos(theta) * 0.98, y: Math.cos(phi) * 0.98, z: Math.sin(phi) * Math.sin(theta) * 0.98 };
});

window.addEventListener("mousemove", (e) => {
  if (!holoRaf) return;
  pointerX = (e.clientX / window.innerWidth - 0.5) * 2;
  pointerY = (e.clientY / window.innerHeight - 0.5) * 2;
}, { passive: true });

function startHolo() {
  if (holoRaf) return;
  const canvas = $("idleOrbCanvas");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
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

    const cx = size / 2, cy = size / 2, scale = size * 0.34;
    const isDark = document.documentElement.getAttribute("data-theme") !== "light";

    const glow = ctx.createRadialGradient(cx, cy, 10, cx, cy, scale * 1.35);
    glow.addColorStop(0, isDark ? "rgba(10,132,255,0.24)" : "rgba(0,113,227,0.16)");
    glow.addColorStop(0.55, isDark ? "rgba(191,90,242,0.10)" : "rgba(125,60,232,0.08)");
    glow.addColorStop(1, "transparent");
    ctx.fillStyle = glow;
    ctx.beginPath(); ctx.arc(cx, cy, scale * 1.35, 0, Math.PI * 2); ctx.fill();

    ctx.save();
    ctx.translate(cx, cy);
    ctx.rotate(t * 0.18);
    ctx.strokeStyle = isDark ? "rgba(100,210,255,0.22)" : "rgba(0,113,227,0.2)";
    ctx.lineWidth = 1.2;
    ctx.setLineDash([6, 10]);
    ctx.beginPath(); ctx.arc(0, 0, scale * 1.12, 0, Math.PI * 2); ctx.stroke();
    ctx.restore();

    const rotY = Math.sin(t * 0.55) * 0.38 + smoothX * 0.45;
    const rotX = Math.cos(t * 0.4) * 0.12 - smoothY * 0.28;
    const project = (x, y, z, extra = 0) => {
      const ry = rotY + extra;
      const x1 = x * Math.cos(ry) - z * Math.sin(ry);
      const z1 = x * Math.sin(ry) + z * Math.cos(ry);
      const y2 = y * Math.cos(rotX) - z1 * Math.sin(rotX);
      const z2 = y * Math.sin(rotX) + z1 * Math.cos(rotX);
      const p = 2.6 / (2.6 - z2);
      return { x: cx + x1 * scale * p, y: cy + y2 * scale * p, z: z2, p };
    };

    const orbPts = ORBIT_DOTS.map((d) => project(d.x, d.y, d.z, t * 0.22));
    ctx.strokeStyle = isDark ? "rgba(100,210,255,0.09)" : "rgba(0,113,227,0.09)";
    ctx.lineWidth = 1;
    for (let i = 0; i < orbPts.length; i++) {
      for (let j = i + 1; j < orbPts.length; j++) {
        if (Math.hypot(orbPts[i].x - orbPts[j].x, orbPts[i].y - orbPts[j].y) < size * 0.22) {
          ctx.beginPath(); ctx.moveTo(orbPts[i].x, orbPts[i].y); ctx.lineTo(orbPts[j].x, orbPts[j].y); ctx.stroke();
        }
      }
    }
    orbPts.forEach((pt) => {
      const a = Math.max(0.15, (pt.z + 1.1) * 0.42);
      ctx.fillStyle = isDark ? `rgba(191,90,242,${a})` : `rgba(88,86,214,${a})`;
      ctx.beginPath(); ctx.arc(pt.x, pt.y, 2.2 * pt.p, 0, Math.PI * 2); ctx.fill();
    });

    const breath = Math.sin(t * 2.1) * 0.025;
    const skPts = HOLO_NODES.map(([x, y, z], idx) => project(x * 0.85, (y + (idx >= 5 ? breath : breath * 0.6)) * 0.85, z * 0.85));
    const grad = ctx.createLinearGradient(cx - scale, cy - scale, cx + scale, cy + scale);
    grad.addColorStop(0, isDark ? "#64d2ff" : "#0071e3");
    grad.addColorStop(1, isDark ? "#30d158" : "#1f8a3b");
    ctx.strokeStyle = grad;
    ctx.lineWidth = 2.4;
    ctx.lineCap = "round";
    UPPER_BODY_EDGES.forEach(([a, b]) => {
      ctx.beginPath(); ctx.moveTo(skPts[a].x, skPts[a].y); ctx.lineTo(skPts[b].x, skPts[b].y); ctx.stroke();
    });
    skPts.forEach((pt, idx) => {
      ctx.fillStyle = idx < 5 ? (isDark ? "#64d2ff" : "#0071e3") : (isDark ? "#30d158" : "#1f8a3b");
      ctx.beginPath(); ctx.arc(pt.x, pt.y, (idx < 5 ? 3.2 : 4.2) * pt.p, 0, Math.PI * 2); ctx.fill();
    });
  }
  holoRaf = requestAnimationFrame(frame);
}

function stopHolo() {
  if (holoRaf) { cancelAnimationFrame(holoRaf); holoRaf = null; }
}

// --- Button Bindings ---
$("btnStartCam").addEventListener("click", () => startSession("camera"));
$("btnStartDemo").addEventListener("click", () => startSession("demo"));
$("btnNext").addEventListener("click", advanceQuestion);
$("btnStop").addEventListener("click", finishSession);
$("btnReset").addEventListener("click", () => {
  stopMedia();
  session = null;
  $("modePill").className = "pill on";
  $("modeText").textContent = "Browser Edge AI";
  setScreen("idle");
});
$("btnSpike").addEventListener("click", () => {
  if (session) session.demoSpikeUntil = performance.now() + 2600;
});

window.addEventListener("resize", resizeSparkCanvas);
startHolo();