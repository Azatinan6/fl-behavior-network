"""Kiosk mülakat oturumu.

Kamera okuma, MediaPipe çıkarımı, ST-GCN kalibrasyonu, anomali skoru ve DP-FL
yüklemesi tek bir sınıfta toplanır. Aynı sınıf iki şekilde kullanılır:

* Terminal modu (src/main.py): ``run(show_window=True)`` ana iş parçacığında
  çalışır, OpenCV penceresi açar (SPACE = sonraki soru, Q = çıkış).
* Web modu (src/web_main.py): ``start()`` döngüyü arka planda başlatır; web
  sunucusu ``request_next()``, ``request_stop()``, ``get_state()`` ve
  ``get_jpeg()`` ile oturumu yönetir.

Ham kamera karesi her iki modda da çıkarımdan hemen sonra silinir; dışarıya
yalnızca siyah tuval üzerine çizilmiş iskelet görüntüsü verilir.
"""
import threading
import time
from typing import Dict, List, Optional

import cv2
import numpy as np
import yaml

from capture.video_source import VideoSource
from perception.mediapipe_extractor import MediaPipeExtractor
from perception.feature_builder import FeatureWindowBuilder
from interview.prompt_manager import InterviewPromptManager
from model.scorer import EdgeAnomalyDetector, ScoreResult
from fl_client.api_client import CoordinatorApiClient
from fl_client.dp_privacy import privatize_model_update
from kiosk.hud import draw_privacy_hud


def load_config(path: str = "config.yaml") -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


# Oturum sonu karar kuralının varsayılanları (config.yaml içinde "decision:" ile değiştirilebilir)
DEFAULT_DECISION = {
    "question_ratio": 0.20,  # Bir soru, pencerelerinin en az bu oranı eşiği geçerse "işaretli" sayılır
    "min_flagged": 2,  # En az bu kadar işaretli soru varsa ek kontrol
    "overall_ratio": 0.15,  # ... ya da tüm mülakattaki toplam oran bunu geçerse ek kontrol
    "min_answered": 2,  # Bundan az soru değerlendirilebildiyse "yetersiz veri"
}


def evaluate_session(rows: List[Dict], decision_cfg: Optional[Dict] = None) -> Dict:
    """Soru bazlı anomali oranlarından oturum sonu kararını üretir.

    Sonuç bir niyet ya da suç tespiti değildir; yalnızca kişinin görevli
    incelemesine yönlendirilip yönlendirilmeyeceğini belirtir.
    Dönen "result": "clear" | "review" | "insufficient".
    """
    rule = dict(DEFAULT_DECISION)
    rule.update(decision_cfg or {})

    interview_rows = [r for r in rows if r["phase"] != "BASELINE" and r["scored"] > 0]
    flagged = [
        {"id": r["id"], "text": r["text"], "ratio": r["anomaly_ratio"]}
        for r in interview_rows
        if r["anomaly_ratio"] >= rule["question_ratio"]
    ]
    total_scored = sum(r["scored"] for r in interview_rows)
    total_anomalous = sum(r["anomalous"] for r in interview_rows)
    overall = total_anomalous / total_scored if total_scored else 0.0

    if len(interview_rows) < rule["min_answered"]:
        result = "insufficient"
    elif len(flagged) >= rule["min_flagged"] or overall >= rule["overall_ratio"]:
        result = "review"
    else:
        result = "clear"

    return {
        "result": result,
        "flagged": flagged,
        "flagged_count": len(flagged),
        "evaluated_count": len(interview_rows),
        "overall_ratio": overall,
        "rule": rule,
    }


class KioskSession:
    def __init__(self, cfg: Dict, api_client: Optional[CoordinatorApiClient] = None):
        self.cfg = cfg
        if api_client is None:
            api_client = CoordinatorApiClient(
                coordinator_url=cfg["node"]["coordinator_url"],
                node_name=cfg["node"]["name"],
                site_code=cfg["node"]["site_code"],
                alert_cooldown_seconds=cfg["node"].get("alert_cooldown_seconds", 2.5),
            )
            api_client.connect_or_register()
        self.api_client = api_client

        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._next_requested = False
        self._jpeg: Optional[bytes] = None

        self._screen = "idle"  # idle | running | summary
        self._error: Optional[str] = None
        self._live: Dict = {}
        self._summary: Optional[Dict] = None
        self._alerts_at_start = 0

    # ------------------------------------------------------------------
    # Web sunucusunun kullandığı kontrol metotları
    # ------------------------------------------------------------------
    def start(self) -> bool:
        """Oturumu arka plan iş parçacığında başlatır. Zaten çalışıyorsa False."""
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return False
            self._stop_event.clear()
            self._next_requested = False
            self._error = None
            self._summary = None
            self._jpeg = None
            self._screen = "running"
            self._live = {"phase": "STARTING"}
        self._thread = threading.Thread(target=self.run, kwargs={"show_window": False}, daemon=True)
        self._thread.start()
        return True

    def request_next(self) -> None:
        self._next_requested = True

    def request_stop(self) -> None:
        self._stop_event.set()

    def reset(self) -> None:
        """Özet ekranından başlangıç ekranına döner."""
        with self._lock:
            if self._screen == "summary":
                self._screen = "idle"

    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def get_jpeg(self) -> Optional[bytes]:
        return self._jpeg

    def get_summary(self) -> Optional[Dict]:
        with self._lock:
            return self._summary

    def get_state(self) -> Dict:
        with self._lock:
            live = dict(self._live)
            screen = self._screen
            error = self._error
        mcfg = self.cfg["model"]
        return {
            "screen": screen,
            "error": error,
            "server_online": self.api_client.connected,
            "node_name": self.cfg["node"]["name"],
            "model_version": live.get("model_version", mcfg["version"]),
            "fl_status": live.get("fl_status", "FL: R0 (LOCAL)"),
            "question_count": len(self.cfg["interview"]["questions"]),
            "question_seconds": self.cfg["interview"]["auto_advance_seconds"],
            "live": live,
        }

    # ------------------------------------------------------------------
    # Ana döngü
    # ------------------------------------------------------------------
    def run(self, show_window: bool = False) -> None:
        cfg = self.cfg
        api_client = self.api_client
        if not api_client.connected:
            # Sunucu sonradan açılmış olabilir; her oturum başında tekrar dene
            api_client.connect_or_register()
        self._alerts_at_start = api_client.sent_events_count

        with self._lock:
            self._screen = "running"

        source = None
        extractor = None
        interview = None
        try:
            source = VideoSource(
                source=cfg["camera"]["source"],
                width=cfg["camera"]["width"],
                height=cfg["camera"]["height"],
            )
            extractor = MediaPipeExtractor(
                min_detection_conf=cfg["perception"]["min_detection_conf"],
                min_tracking_conf=cfg["perception"]["min_tracking_conf"],
            )
            builder = FeatureWindowBuilder(window_size=cfg["perception"]["window_size"])
            interview = InterviewPromptManager(
                questions=cfg["interview"]["questions"],
                auto_advance_seconds=cfg["interview"]["auto_advance_seconds"],
            )

            mcfg = cfg["model"]
            detector = EdgeAnomalyDetector(
                alpha=mcfg["alpha"],
                threshold_margin=mcfg["threshold_margin"],
                min_threshold=mcfg["min_threshold"],
                pos_weight=mcfg["pos_weight"],
                calibration_epochs=mcfg["calibration_epochs"],
                model_version=mcfg["version"],
            )

            fl_cfg = cfg.get("federated", {"enabled": True, "clip_norm": 1.0, "noise_multiplier": 0.05})
            fl_state = {"status": "FL: R0 (LOCAL)"}

            # Başlangıçta sunucuda birleştirilmiş global model varsa indir ve yükle
            if fl_cfg.get("enabled", True) and api_client.connected:
                latest_global = api_client.fetch_latest_global_model()
                if latest_global is not None:
                    detector.apply_global_model(
                        round_number=latest_global["roundNumber"],
                        model_version=latest_global["modelVersion"],
                        weights=latest_global["weights"],
                    )
                    fl_state["status"] = f"FL: {latest_global['modelVersion']}"

            def upload_dp_weights_bg():
                if not (fl_cfg.get("enabled", True) and api_client.connected and detector.base_params_snapshot):
                    return
                privatized, report = privatize_model_update(
                    base_params=detector.base_params_snapshot,
                    local_params=detector.get_local_params(),
                    clip_norm=fl_cfg["clip_norm"],
                    noise_multiplier=fl_cfg["noise_multiplier"],
                )
                print(
                    f"[DP] Kırpma={'EVET' if report.was_clipped else 'HAYIR'} | "
                    f"||dW||_2: {report.raw_delta_l2:.4f} -> {report.clipped_delta_l2:.4f} (C={report.clip_norm}) | "
                    f"Gauss sigma={report.noise_multiplier} | params={report.num_parameters}"
                )
                receipt = api_client.submit_dp_update(
                    base_round=detector.base_round,
                    sample_count=detector.last_train_samples,
                    clip_norm=report.clip_norm,
                    noise_multiplier=report.noise_multiplier,
                    privatized_weights=privatized,
                )
                if receipt:
                    if receipt["aggregated"]:
                        fl_state["status"] = f"FL AGGREGATED: {receipt['globalModelVersion']}"
                    else:
                        fl_state["status"] = f"FL SENT ({receipt['pendingCountForRound']}/{receipt['requiredNodes']})"

            # Yüz davranış kalibrasyonu için taban vektörü: [head_yaw, gaze_offset, brow_height, mar]
            face_baseline: List[List[float]] = []
            face_mean: Optional[np.ndarray] = None
            face_dev: float = 0.0

            prev_time = time.perf_counter()
            fps = 0.0
            latest_score: Optional[ScoreResult] = None
            was_anomaly = False

            print("[INFO] Canlı DP-FL ST-GCN + Yüz Analizi Kiosku başlatıldı.")

            while not interview.finished and not self._stop_event.is_set():
                if self._next_requested:
                    self._next_requested = False
                    interview.next_question()
                    was_anomaly = False
                    if interview.finished:
                        break

                frame = source.read_frame()
                if frame is None:
                    break

                h, w = frame.shape[:2]
                result = extractor.extract_and_discard(frame)
                del frame

                question = interview.current_question()
                window_tensor = None
                motion_energy = 0.0

                if result is not None:
                    window_tensor, motion_energy = builder.push(result.joints)
                    interview.update(motion_energy, result.is_blinking)
                    if interview.finished:
                        break
                    if interview.current_question()["id"] != question["id"]:
                        was_anomaly = False
                    question = interview.current_question()

                if question["phase"] == "BASELINE":
                    if window_tensor is not None:
                        detector.collect_baseline(window_tensor)
                    if result is not None and result.face_points is not None:
                        face_baseline.append([result.head_yaw, result.gaze_offset, result.brow_height, result.mar])
                else:
                    if not detector.is_calibrated:
                        detector.fit_on_baseline()
                        detector.save_weights(mcfg["save_path"])
                        if face_baseline:
                            face_mean = np.mean(np.asarray(face_baseline, dtype=np.float32), axis=0)
                        threading.Thread(target=upload_dp_weights_bg, daemon=True).start()

                    if result is not None and result.face_points is not None and face_mean is not None:
                        cur_face = np.array(
                            [result.head_yaw, result.gaze_offset, result.brow_height, result.mar],
                            dtype=np.float32,
                        )
                        face_dev = float(np.linalg.norm(cur_face - face_mean))
                    else:
                        face_dev = 0.0

                    if window_tensor is not None:
                        raw_score = detector.score_window(window_tensor)
                        # Küçük doğal yüz mimiklerini (0.10 altı) yoksay, belirgin sapmaları ST-GCN skoruyla birleştir
                        face_excess = max(0.0, face_dev - 0.10)
                        combined_score = raw_score.score + 0.12 * face_excess
                        latest_score = ScoreResult(
                            score=combined_score,
                            threshold=raw_score.threshold,
                            is_anomaly=(combined_score > raw_score.threshold),
                            latency_ms=raw_score.latency_ms,
                        )
                        interview.record_score(latest_score.is_anomaly)
                        if latest_score.is_anomaly:
                            if not was_anomaly:
                                interview.record_anomaly()
                            api_client.send_anomaly_async(
                                model_version=detector.model_version,
                                anomaly_score=latest_score.score,
                                threshold_used=latest_score.threshold,
                                inference_latency_ms=latest_score.latency_ms,
                                question_id=question["id"],
                            )
                        was_anomaly = latest_score.is_anomaly

                now = time.perf_counter()
                dt = now - prev_time
                prev_time = now
                fps = 0.9 * fps + 0.1 * (1.0 / max(dt, 1e-6))

                canvas = np.zeros((h, w, 3), dtype=np.uint8)
                draw_privacy_hud(
                    canvas=canvas,
                    result=result,
                    question=question,
                    remaining_sec=interview.remaining_seconds(),
                    fps=fps,
                    score_res=latest_score,
                    detector=detector,
                    api_client=api_client,
                    fl_status=fl_state["status"],
                    face_dev=face_dev,
                    text_overlay=show_window,
                )

                self._publish_live(
                    interview=interview,
                    question=question,
                    detector=detector,
                    latest_score=latest_score,
                    face_dev=face_dev,
                    fps=fps,
                    fl_status=fl_state["status"],
                    person_detected=result is not None,
                )

                if show_window:
                    cv2.imshow("FL Behavior Network - Identity-Free Edge Node", canvas)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord("q"):
                        break
                    elif key == ord(" "):
                        self.request_next()
                else:
                    ok, buf = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                    if ok:
                        self._jpeg = buf.tobytes()
        except Exception as exc:  # kamera açılamadı vb.
            print(f"[ERROR] Oturum hatası: {exc}")
            with self._lock:
                self._error = str(exc)
        finally:
            if source is not None:
                source.release()
            if extractor is not None:
                extractor.close()
            if show_window:
                cv2.destroyAllWindows()

            alerts = api_client.sent_events_count - self._alerts_at_start
            with self._lock:
                if interview is not None and self._error is None:
                    interview.print_session_summary()
                    rows = interview.summary_rows()
                    decision = evaluate_session(rows, cfg.get("decision"))
                    labels = {"clear": "EK KONTROL GEREKMİYOR", "review": "EK KONTROL GEREKLİ", "insufficient": "YETERSİZ VERİ"}
                    print(
                        f"[KARAR] {labels[decision['result']]} | işaretli soru: {decision['flagged_count']}/"
                        f"{decision['evaluated_count']} | toplam anomali oranı: {decision['overall_ratio']:.1%}"
                    )
                    self._summary = {
                        "rows": rows,
                        "decision": decision,
                        "answered": sum(1 for r in rows if r["phase"] != "BASELINE"),
                        "alerts": alerts,
                        "anomaly_total": sum(r["anomalies"] for r in rows),
                    }
                    self._screen = "summary"
                else:
                    self._screen = "idle"
                self._jpeg = None
            print(f"[INFO] Sunucuya gönderilen toplam canlı anomali olayı: {alerts}")

    def _publish_live(self, interview, question, detector, latest_score, face_dev, fps, fl_status, person_detected):
        if question["phase"] == "BASELINE" or not detector.is_calibrated:
            status = "CALIBRATING"
        elif latest_score is None:
            status = "READY"
        else:
            status = "ANOMALY" if latest_score.is_anomaly else "NORMAL"

        live = {
            "phase": question["phase"],
            "question_id": question["id"],
            "question_text": question["text"],
            "question_index": interview.current_idx,
            "remaining": round(interview.remaining_seconds(), 1),
            "status": status,
            "score": None if latest_score is None else round(latest_score.score, 5),
            "threshold": None if latest_score is None else round(latest_score.threshold, 5),
            "face_dev": round(face_dev, 3),
            "alerts": self.api_client.sent_events_count - self._alerts_at_start,
            "fps": round(fps, 1),
            "calibration_windows": len(detector.baseline_windows),
            "model_version": detector.model_version,
            "fl_status": fl_status,
            "person_detected": person_detected,
        }
        with self._lock:
            self._live = live
