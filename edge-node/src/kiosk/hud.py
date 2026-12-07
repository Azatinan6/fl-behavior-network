"""Gizlilik korumalı kiosk görüntüsünün çizimi (siyah tuval + iskelet + HUD).

Terminal modu (OpenCV penceresi) tam HUD'u, web modu ise yalnızca iskeleti çizer;
web arayüzü soru, süre ve skor bilgisini kendi panellerinde gösterir.
"""
import cv2

from perception.mediapipe_extractor import (
    UPPER_BODY_EDGES,
    FACE_CONTOUR_EDGES,
    FACE_IRIS_EDGES,
)
from model.scorer import EdgeAnomalyDetector, ScoreResult
from fl_client.api_client import CoordinatorApiClient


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
    text_overlay: bool = True,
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

    if is_anomaly and text_overlay:
        cv2.rectangle(canvas, (2, 97), (w - 3, h - 57), (40, 40, 255), 3)

    if not text_overlay:
        return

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
