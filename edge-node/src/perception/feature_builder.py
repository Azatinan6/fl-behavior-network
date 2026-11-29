from collections import deque
from typing import Optional, Tuple
import numpy as np


class FeatureWindowBuilder:
    """
    Her kareyi konum/ölçek bağımsız normalize eder, hız (ΔX) kanallarını ekler
    ve PyTorch ST-GCN modeli için (T, J, D) şeklinde zaman penceresi üretir.
    D = 6 -> [norm_x, norm_y, norm_z, vx, vy, visibility]
    """

    def __init__(self, window_size: int = 30, keep_global_motion: bool = False):
        """
        keep_global_motion:
            False (varsayılan, kiosk): hız, omuz merkezine göre hizalanmış koordinatlardan hesaplanır.
                Kişinin sahnede yer değiştirmesi silinir, sadece eklemlerin gövdeye göre hareketi kalır.
                Kioskta yolcu yerinde durduğu için bu doğru davranış.
            True (ör. ShanghaiTech deneyi): hız, sahnedeki gerçek yer değiştirmeden hesaplanır ve
                kişinin boyuna bölünür. Koşma, bisiklet gibi hızlı yer değiştirmeler korunur.
            Kanal sayısı iki durumda da aynıdır, model değişmez.
        """
        self.window_size = window_size
        self.keep_global_motion = keep_global_motion
        self.buffer = deque(maxlen=window_size)
        self.prev_norm_xyz: Optional[np.ndarray] = None
        self.prev_raw_xy: Optional[np.ndarray] = None

    def push(self, joints: np.ndarray) -> Tuple[Optional[np.ndarray], float]:
        """
        joints: (13, 4) -> [x, y, z, visibility]
        Döndürür: (window_tensor veya None, anlık hareket enerjisi)
        """
        xyz = joints[:, :3].copy()
        vis = joints[:, 3:4].copy()

        # İndeks 5: Sol Omuz, İndeks 6: Sağ Omuz
        left_sh = xyz[5]
        right_sh = xyz[6]
        shoulder_center = (left_sh + right_sh) / 2.0
        shoulder_width = float(np.linalg.norm(left_sh[:2] - right_sh[:2]))
        scale = max(shoulder_width, 0.08)

        # Konum ve ölçek bağımsız koordinatlar
        norm_xyz = (xyz - shoulder_center) / scale

        # Zamansal fark (hareket hızı: ΔX)
        if self.prev_norm_xyz is None:
            vel_xy = np.zeros((joints.shape[0], 2), dtype=np.float32)
        elif self.keep_global_motion:
            # Sahnedeki gerçek yer değiştirme / kişinin boyu (burun-kalça dikey mesafesi)
            body_height = max(float(np.ptp(xyz[:, 1])), 0.05)
            vel_xy = ((xyz[:, :2] - self.prev_raw_xy) / body_height).astype(np.float32)
        else:
            vel_xy = (norm_xyz[:, :2] - self.prev_norm_xyz[:, :2]).astype(np.float32)

        self.prev_norm_xyz = norm_xyz
        self.prev_raw_xy = xyz[:, :2].copy()

        # Görsel geri bildirim için basit anlık hareket enerjisi (Adım 4'te yerini ST-GCN skoru alacak)
        motion_energy = float(np.mean(np.linalg.norm(vel_xy, axis=1)))

        # (13, 6) -> [nx, ny, nz, vx, vy, visibility]
        frame_features = np.concatenate([norm_xyz, vel_xy, vis], axis=1).astype(np.float32)
        self.buffer.append(frame_features)

        if len(self.buffer) < self.window_size:
            return None, motion_energy

        window_tensor = np.stack(list(self.buffer), axis=0)  # (T, 13, 6)
        return window_tensor, motion_energy

    def reset(self):
        self.buffer.clear()
        self.prev_norm_xyz = None
        self.prev_raw_xy = None
