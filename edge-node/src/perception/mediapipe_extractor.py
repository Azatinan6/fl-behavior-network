from dataclasses import dataclass
from typing import Optional
import cv2
import mediapipe as mp
import numpy as np

UPPER_BODY_INDICES = [0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24]

UPPER_BODY_EDGES = [
    (0, 1), (0, 2), (1, 3), (2, 4),
    (5, 6),
    (5, 7), (7, 9),
    (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12),
    (0, 5), (0, 6),
]

LEFT_EYE_IDX = [33, 160, 158, 133, 153, 144]
RIGHT_EYE_IDX = [362, 385, 387, 263, 373, 380]

# Yüz konturu, kaş, göz, dudak ve göz bebeği bağlantıları
FACE_CONTOUR_EDGES = list(mp.solutions.face_mesh.FACEMESH_CONTOURS)
FACE_IRIS_EDGES = list(mp.solutions.face_mesh.FACEMESH_IRISES)


@dataclass
class PerceptionResult:
    joints: np.ndarray                 # (13, 4) üst vücut eklemleri
    face_points: Optional[np.ndarray]  # (478, 2) normalize [x, y] yüz + iris noktaları
    ear: float                         # Göz açıklık oranı (blink)
    mar: float                         # Ağız açıklık oranı (konuşma/çene gerginliği)
    head_yaw: float                    # Başın sağa/sola dönüşü (-1..+1, 0 = tam karşı)
    gaze_offset: float                 # Göz bebeğinin merkezden sapması (göz kaçırma)
    brow_height: float                 # Kaş-göz mesafesi (kaş çatma/kaldırma)
    is_blinking: bool
    frame_width: int
    frame_height: int


class MediaPipeExtractor:
    def __init__(self, min_detection_conf=0.5, min_tracking_conf=0.5, blink_threshold=0.21):
        self.mp_pose = mp.solutions.pose
        self.mp_face = mp.solutions.face_mesh

        self.pose = self.mp_pose.Pose(
            static_image_mode=False,
            model_complexity=1,
            smooth_landmarks=True,
            min_detection_confidence=min_detection_conf,
            min_tracking_confidence=min_tracking_conf,
        )
        self.face_mesh = self.mp_face.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,  # İris (göz bebeği) takibi aktif (478 nokta)
            min_detection_confidence=min_detection_conf,
            min_tracking_confidence=min_tracking_conf,
        )
        self.blink_threshold = blink_threshold

    def extract_and_discard(self, frame: np.ndarray) -> Optional[PerceptionResult]:
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False

        pose_out = self.pose.process(rgb)
        face_out = self.face_mesh.process(rgb)

        # Ham görüntü karesi işlendikten hemen sonra RAM'den silinir
        del rgb
        frame.fill(0)

        if not pose_out.pose_landmarks:
            return None

        lm = pose_out.pose_landmarks.landmark
        joints = np.array(
            [[lm[idx].x, lm[idx].y, lm[idx].z, lm[idx].visibility] for idx in UPPER_BODY_INDICES],
            dtype=np.float32,
        )

        face_points = None
        ear, mar, head_yaw, gaze_offset, brow_height = 0.30, 0.05, 0.0, 0.0, 0.25

        if face_out.multi_face_landmarks:
            flm = face_out.multi_face_landmarks[0].landmark
            face_points = np.array([[p.x, p.y] for p in flm], dtype=np.float32)

            ear = float((self._compute_ear(flm, LEFT_EYE_IDX) + self._compute_ear(flm, RIGHT_EYE_IDX)) / 2.0)
            mar = self._compute_mar(flm)
            head_yaw = self._compute_yaw(flm)
            gaze_offset = self._compute_gaze_offset(flm)
            brow_height = self._compute_brow_height(flm)

        return PerceptionResult(
            joints=joints,
            face_points=face_points,
            ear=ear,
            mar=mar,
            head_yaw=head_yaw,
            gaze_offset=gaze_offset,
            brow_height=brow_height,
            is_blinking=(ear < self.blink_threshold),
            frame_width=w,
            frame_height=h,
        )

    @staticmethod
    def _compute_ear(landmarks, indices) -> float:
        pts = np.array([[landmarks[i].x, landmarks[i].y] for i in indices], dtype=np.float32)
        v1 = np.linalg.norm(pts[1] - pts[5])
        v2 = np.linalg.norm(pts[2] - pts[4])
        horiz = np.linalg.norm(pts[0] - pts[3])
        return float((v1 + v2) / (2.0 * horiz)) if horiz > 1e-6 else 0.30

    @staticmethod
    def _compute_mar(lm) -> float:
        v = np.hypot(lm[13].x - lm[14].x, lm[13].y - lm[14].y)
        h = np.hypot(lm[78].x - lm[308].x, lm[78].y - lm[308].y)
        return float(v / h) if h > 1e-6 else 0.05

    @staticmethod
    def _compute_yaw(lm) -> float:
        d_left = abs(lm[1].x - lm[234].x)
        d_right = abs(lm[454].x - lm[1].x)
        return float((d_right - d_left) / (d_right + d_left + 1e-6))

    @staticmethod
    def _compute_gaze_offset(lm) -> float:
        if len(lm) < 478:
            return 0.0
        l_ratio = (lm[468].x - lm[33].x) / (lm[133].x - lm[33].x + 1e-6)
        r_ratio = (lm[473].x - lm[362].x) / (lm[263].x - lm[362].x + 1e-6)
        return float(abs(((l_ratio + r_ratio) / 2.0) - 0.5))

    @staticmethod
    def _compute_brow_height(lm) -> float:
        eye_dist = np.hypot(lm[33].x - lm[263].x, lm[33].y - lm[263].y)
        l_brow = abs(lm[105].y - lm[159].y)
        r_brow = abs(lm[334].y - lm[386].y)
        return float(((l_brow + r_brow) / 2.0) / max(eye_dist, 1e-6))

    def close(self):
        self.pose.close()
        self.face_mesh.close()
