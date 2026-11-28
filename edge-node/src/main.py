import threading
import time
import yaml
import cv2
import numpy as np

from capture.video_source import VideoSource
from perception.mediapipe_extractor import (
    MediaPipeExtractor,
    UPPER_BODY_EDGES,
    FACE_CONTOUR_EDGES,
    FACE_IRIS_EDGES,
)
from perception.feature_builder import FeatureWindowBuilder
from interview.prompt_manager import InterviewPromptManager
from model.scorer import EdgeAnomalyDetector, ScoreResult
from fl_client.api_client import CoordinatorApiClient
from fl_client.dp_privacy import privatize_model_update


def draw_privacy_hud(
    canvas,
    result,
    question,
    remaining_sec,
    fps,
    score_res: ScoreResult | None,
    detector: EdgeAnomalyDetector,
    api_client: CoordinatorApiClient,
    fl_status: str,
    face_dev: float = 0.0,
):
    h, w = canvas.shape[:2]
    is_anomaly = score_res is not None and score_res.is_anomaly

    edge_color = (50, 60, 255) if is_anomaly else (0, 230, 140)
    joint_color = (0, 120, 255) if is_anomaly else (0, 200, 255)

    # 1a. Üst vücut iskeleti
    if result is not None:
        pts = []
        for x, y, _, vis in result.joints:
            px, py = int(x * w), int(y * h)
            pts.append((px, py, vis))

        for a, b in UPPER_BODY_EDGES:
            if pts[a][2] > 0.4 and pts[b][2] > 0.4:
                cv2.line(canvas, (pts[a][0], pts[a][1]), (pts[b][0], pts[b][1]), edge_color, 2, cv2.LINE_AA)

        for px, py, vis in pts:
            if vis > 0.4:
                cv2.circle(canvas, (px, py), 5, joint_color, -1)

    # 1b. Yüz ayrıntıları (yüz ovali, kaş, göz, dudak + göz bebekleri)
    if result is not None and result.face_points is not None:
        fp = result.face_points
        face_color = (90, 110, 255) if is_anomaly else (255, 210, 80)
        iris_color = (0, 255, 255)

        for a, b in FACE_CONTOUR_EDGES:
            p1 = (int(fp[a, 0] * w), int(fp[a, 1] * h))
            p2 = (int(fp[b, 0] * w), int(fp[b, 1] * h))
            cv2.line(canvas, p1, p2, face_color, 1, cv2.LINE_AA)

        for a, b in FACE_IRIS_EDGES:
            p1 = (int(fp[a, 0] * w), int(fp[a, 1] * h))
            p2 = (int(fp[b, 0] * w), int(fp[b, 1] * h))
            cv2.line(canvas, p1, p2, iris_color, 1, cv2.LINE_AA)

    if is_anomaly:
        cv2.rectangle(canvas, (2, 97), (w - 3, h - 57), (40, 40, 255), 3)

    # 2. Üst şerit: Mülakat sorusu ve sunucu durumu
    cv2.rectangle(canvas, (0, 0), (w, 95), (20, 24, 34), -1)
    phase_color = (80, 210, 255) if question["phase"] == "BASELINE" else (80, 255, 160)
    server_tag = "SERVER: ONLINE" if api_client.connected else "SERVER: OFFLINE"

    cv2.putText(
        canvas,
        f"AI BORDER KIOSK | {question['phase']} | NEXT: {remaining_sec:4.1f}s | {server_tag} | ALERTS: {api_client.sent_events_count}",
        (20, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.54,
        phase_color,
        2,
    )
    cv2.putText(
        canvas,
        question["text"],
        (20, 72),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.70,
        (255, 255, 255),
        2,
    )

    # 3. Yapay zeka + FL durum rozeti
    if not detector.is_calibrated:
        badge_text = f"CALIBRATING ST-GCN + FACE ({len(detector.baseline_windows)} windows) | {fl_status}"
        badge_color = (80, 210, 255)
    elif score_res is None:
        badge_text = f"MODEL READY | {fl_status}"
        badge_color = (200, 200, 200)
    elif score_res.is_anomaly:
        badge_text = f"ANOMALY | E={score_res.score:.4f} > T={score_res.threshold:.4f} | FACE_DEV={face_dev:.2f} | {fl_status}"
        badge_color = (60, 70, 255)
    else:
        badge_text = f"NORMAL | E={score_res.score:.4f} <= T={score_res.threshold:.4f} | FACE_DEV={face_dev:.2f} | {fl_status}"
        badge_color = (80, 235, 140)

    cv2.putText(canvas, badge_text, (20, 128), cv2.FONT_HERSHEY_SIMPLEX, 0.54, badge_color, 2)

    # 4. Alt şerit: Performans ve yüz telemetrisi
    cv2.rectangle(canvas, (0, h - 55), (w, h), (20, 24, 34), -1)
    ear_val = result.ear if result is not None else 0.0
    yaw_val = result.head_yaw if result is not None else 0.0
    gaze_val = result.gaze_offset if result is not None else 0.0
    lat_ms = score_res.latency_ms if score_res is not None else 0.0

    cv2.putText(
        canvas,
        f"RAW FRAME DELETED + DP-FL | FPS:{fps:4.1f} | LAT:{lat_ms:4.1f}ms | EYE:{ear_val:.2f} | YAW:{yaw_val:+.2f} | GAZE:{gaze_val:.2f} | [SPACE/Q]",
        (16, h - 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (180, 220, 255),
        1,
    )


def main():
    with open("config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    api_client = CoordinatorApiClient(
        coordinator_url=cfg["node"]["coordinator_url"],
        node_name=cfg["node"]["name"],
        site_code=cfg["node"]["site_code"],
        alert_cooldown_seconds=cfg["node"].get("alert_cooldown_seconds", 2.5),
    )
    api_client.connect_or_register()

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
    face_baseline: list[list[float]] = []
    face_mean: np.ndarray | None = None
    face_dev: float = 0.0

    prev_time = time.perf_counter()
    fps = 0.0
    latest_score: ScoreResult | None = None

    print("[INFO] Canlı DP-FL ST-GCN + Yüz Analizi Kiosku başlatıldı.")

    try:
        while not interview.finished:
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
                    if latest_score.is_anomaly:
                        api_client.send_anomaly_async(
                            model_version=detector.model_version,
                            anomaly_score=latest_score.score,
                            threshold_used=latest_score.threshold,
                            inference_latency_ms=latest_score.latency_ms,
                            question_id=question["id"],
                        )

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
            )

            cv2.imshow("FL Behavior Network - Identity-Free Edge Node", canvas)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord(" "):
                interview.next_question()
    finally:
        source.release()
        extractor.close()
        cv2.destroyAllWindows()
        interview.print_session_summary()
        print(f"[INFO] Sunucuya gönderilen toplam canlı anomali olayı: {api_client.sent_events_count}")


if __name__ == "__main__":
    main()
