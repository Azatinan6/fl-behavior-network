"""
ShanghaiTech Campus iskelet (pose) verisini, kioskun kullandığı pencere formatına çevirir.

Veri kaynağı: STG-NF (Hirschorn & Avidan, ICCV 2023) deposunun paylaştığı, AlphaPose ile
çıkarılmış iskeletler. İndirme adımları için experiments/datasets/README.md dosyasına bak.

Beklenen klasör yapısı (--data-dir ile verilen klasör):
    <data-dir>/pose/train/<sahne>_<klip>_alphapose_tracked_person.json
    <data-dir>/pose/test/<sahne>_<klip>_alphapose_tracked_person.json
    <data-dir>/gt/test_frame_mask/<sahne>_<klip>.npy   (kare başına 0 = normal, 1 = anormal)

JSON formatı:
    { "<kişi_id>": { "<kare_no>": {"keypoints": [x1, y1, c1, ..., x17, y17, c17], "scores": ...}, ... }, ... }

Neden doğrudan kullanılabiliyor?
    COCO-17 formatının ilk 13 noktası (burun, gözler, kulaklar, omuzlar, dirsekler, bilekler,
    kalçalar), kioskta MediaPipe'tan aldığımız 13 eklemle (UPPER_BODY_INDICES) aynı sırada
    ve aynı anlamda. Bu yüzden ilk 13 noktayı alıp kioskun FeatureWindowBuilder'ından
    geçirmek yeterli; model, kioskta gördüğü formatın aynısını görüyor.
"""
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_DIR / "edge-node" / "src"))

from perception.feature_builder import FeatureWindowBuilder  # noqa: E402

# ShanghaiTech videoları 856x480. Pikselleri 0-1 aralığına çekerek MediaPipe ile aynı ölçeğe getiriyoruz.
FRAME_WIDTH = 856.0
FRAME_HEIGHT = 480.0
NUM_COCO_KEYPOINTS = 17
NUM_JOINTS = 13

_FILE_RE = re.compile(r"^(\d+)_(\d+)_alphapose_tracked_person\.json$")


def _person_tracks(clip_dict: Dict) -> List[List[Tuple[int, np.ndarray]]]:
    """
    Bir klipteki her kişinin iskelet dizisini döndürür.
    Takipte kare atlanmışsa dizi o noktada bölünür (pencere kesintisiz karelerden oluşmalı).
    Dönüş: [ [(kare_no, joints(13,4)), ...], ... ]
    """
    tracks = []
    for person in clip_dict.values():
        if isinstance(person, list):  # Bazı dosyalarda kişi verisi parça parça liste olarak gelir
            merged = {}
            for part in person:
                merged.update(part)
            person = merged

        current: List[Tuple[int, np.ndarray]] = []
        prev_frame = None
        for frame_key in sorted(person.keys(), key=int):
            frame_no = int(frame_key)
            kp = np.asarray(person[frame_key]["keypoints"], dtype=np.float32).reshape(NUM_COCO_KEYPOINTS, 3)
            kp = kp[:NUM_JOINTS]

            joints = np.zeros((NUM_JOINTS, 4), dtype=np.float32)
            joints[:, 0] = kp[:, 0] / FRAME_WIDTH
            joints[:, 1] = kp[:, 1] / FRAME_HEIGHT
            joints[:, 2] = 0.0                        # 2D veri: derinlik (z) yok
            joints[:, 3] = np.clip(kp[:, 2], 0.0, 1.0)  # AlphaPose güven skoru -> visibility

            if prev_frame is not None and frame_no != prev_frame + 1:
                tracks.append(current)
                current = []
            current.append((frame_no, joints))
            prev_frame = frame_no
        if current:
            tracks.append(current)
    return tracks


def _clip_windows(clip_dict: Dict, window_size: int, stride: int, frame_mask=None, keep_global_motion=False):
    """
    Klipteki her kişi için kayan pencereler üretir.
    frame_mask verilirse pencerenin etiketi, ortadaki karenin etiketidir (1 = anormal).
    Ayrıca her pencerenin kapsadığı kare aralığını (ilk, son) döndürür; kare bazında değerlendirme bunu kullanır.
    """
    windows, labels, spans = [], [], []
    for track in _person_tracks(clip_dict):
        if len(track) < window_size:
            continue
        builder = FeatureWindowBuilder(window_size=window_size, keep_global_motion=keep_global_motion)
        for i, (frame_no, joints) in enumerate(track):
            window, _ = builder.push(joints)
            if window is None:
                continue
            # i, pencerenin son karesi. Sadece her 'stride' karede bir pencere al.
            if (i - (window_size - 1)) % stride != 0:
                continue
            windows.append(window)
            spans.append((track[i - (window_size - 1)][0], frame_no))
            if frame_mask is not None:
                center_frame = track[i - window_size // 2][0]
                label = int(frame_mask[center_frame]) if center_frame < len(frame_mask) else 0
                labels.append(label)
    return windows, labels, spans


def _scene_to_site(scene_id: int, num_sites: int) -> int:
    """13 sahneyi kiosklara dağıtır. Her sahne farklı kamera açısı -> doğal non-IID veri."""
    return (scene_id - 1) % num_sites


def _subsample(rng, arrays, max_count):
    n = len(arrays[0])
    if max_count is None or n <= max_count:
        return arrays
    idx = np.sort(rng.choice(n, size=max_count, replace=False))
    return [a[idx] for a in arrays]


def load_shanghaitech_sites(
    data_dir: str,
    num_sites: int = 4,
    window_size: int = 30,
    train_stride: int = 6,
    test_stride: int = 15,
    max_train_per_site: int = 2000,
    max_test_per_site: Optional[int] = None,
    seed: int = 42,
    keep_global_motion: bool = False,
):
    """
    ShanghaiTech'i 'num_sites' sanal kioska böler.
    Dönüş: [(train_normal_windows, x_test, y_test, frame_meta), ...]   her eleman bir kiosk
        İlk üç eleman sentetik veri üretecinin (generate_kiosk_dataset) formatıyla aynı:
        train_normal_windows: (N, T, 13, 6), x_test: (M, T, 13, 6), y_test: (M,)
        frame_meta: kare bazında değerlendirme için
            {"clip": (M,) klip adı, "start": (M,) ilk kare, "end": (M,) son kare,
             "masks": {klip adı: kare etiketleri}}

    Kare bazında değerlendirmede her kare gerektiği için test kümesi varsayılan olarak alt örneklenmez
    (max_test_per_site=None). Eğitim kümesi CPU süresi için max_train_per_site ile sınırlanır.
    """
    root = Path(data_dir)
    train_dir = root / "pose" / "train"
    test_dir = root / "pose" / "test"
    mask_dir = root / "gt" / "test_frame_mask"
    for d in (train_dir, test_dir, mask_dir):
        if not d.is_dir():
            raise FileNotFoundError(
                f"Klasör bulunamadı: {d}\nİndirme adımları için experiments/datasets/README.md dosyasına bak."
            )

    rng = np.random.default_rng(seed)
    train_w: List[list] = [[] for _ in range(num_sites)]
    test_w: List[list] = [[] for _ in range(num_sites)]
    test_y: List[list] = [[] for _ in range(num_sites)]
    test_clip: List[list] = [[] for _ in range(num_sites)]
    test_span: List[list] = [[] for _ in range(num_sites)]
    site_masks: List[dict] = [{} for _ in range(num_sites)]

    for path in sorted(train_dir.iterdir()):
        m = _FILE_RE.match(path.name)
        if not m:
            continue
        site = _scene_to_site(int(m.group(1)), num_sites)
        with open(path, "r", encoding="utf-8") as f:
            windows, _, _ = _clip_windows(json.load(f), window_size, train_stride,
                                          keep_global_motion=keep_global_motion)
        train_w[site].extend(windows)

    missing_masks = 0
    for path in sorted(test_dir.iterdir()):
        m = _FILE_RE.match(path.name)
        if not m:
            continue
        mask_path = mask_dir / f"{m.group(1)}_{m.group(2)}.npy"
        if not mask_path.exists():
            missing_masks += 1
            continue
        frame_mask = np.load(mask_path)
        site = _scene_to_site(int(m.group(1)), num_sites)
        with open(path, "r", encoding="utf-8") as f:
            windows, labels, spans = _clip_windows(json.load(f), window_size, test_stride, frame_mask,
                                                   keep_global_motion=keep_global_motion)
        clip_name = f"{m.group(1)}_{m.group(2)}"
        site_masks[site][clip_name] = frame_mask.astype(np.int64)
        test_w[site].extend(windows)
        test_y[site].extend(labels)
        test_clip[site].extend([clip_name] * len(windows))
        test_span[site].extend(spans)

    if missing_masks:
        print(f"[WARN] {missing_masks} test klibinin etiket (mask) dosyası yok, atlandı.")

    sites = []
    for s in range(num_sites):
        if not train_w[s] or not test_w[s]:
            raise ValueError(f"Kiosk {s} için yeterli pencere çıkmadı. Veri klasörünü kontrol et.")
        tr = np.stack(train_w[s]).astype(np.float32)
        xt = np.stack(test_w[s]).astype(np.float32)
        yt = np.asarray(test_y[s], dtype=np.float32)
        clips = np.asarray(test_clip[s])
        spans = np.asarray(test_span[s], dtype=np.int64)

        rng.shuffle(tr)  # Doğrulama kümesi tek bir klipten oluşmasın
        (tr,) = _subsample(rng, [tr], max_train_per_site)
        xt, yt, clips, spans = _subsample(rng, [xt, yt, clips, spans], max_test_per_site)

        frame_meta = {"clip": clips, "start": spans[:, 0], "end": spans[:, 1], "masks": site_masks[s]}
        n_frames = sum(len(v) for v in site_masks[s].values())
        print(
            f"[DATA] Kiosk {s}: train={len(tr)} normal pencere | "
            f"test={len(xt)} pencere, {len(site_masks[s])} klip, {n_frames} kare"
        )
        sites.append((tr, xt, yt, frame_meta))
    return sites
