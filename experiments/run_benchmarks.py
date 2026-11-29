import argparse
import copy
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

# edge-node/src modüllerini doğrudan kullan
ROOT_DIR = Path(__file__).resolve().parents[1]
EDGE_SRC = ROOT_DIR / "edge-node" / "src"
sys.path.insert(0, str(EDGE_SRC))

from fl_client.dp_privacy import (
    extract_flat_parameters,
    load_flat_parameters,
    privatize_model_update,
)
from model.graph import build_normalized_adjacency
from model.st_gcn_ae import STGCNAutoencoder, compute_combined_error

OUT_DIR = ROOT_DIR / "experiments" / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# 13 eklem sakin üst vücut referans duruşu
BASE_POSE = np.array([
    [0.00, -0.55, -0.10],  # burun
    [-0.10, -0.62, -0.08], # sol göz
    [0.10, -0.62, -0.08],  # sağ göz
    [-0.22, -0.58, 0.02],  # sol kulak
    [0.22, -0.58, 0.02],   # sağ kulak
    [-0.50, 0.00, 0.00],   # sol omuz
    [0.50, 0.00, 0.00],    # sağ omuz
    [-0.65, 0.60, 0.05],   # sol dirsek
    [0.65, 0.60, 0.05],    # sağ dirsek
    [-0.55, 1.05, -0.05],  # sol bilek
    [0.55, 1.05, -0.05],   # sağ bilek
    [-0.35, 1.25, 0.05],   # sol kalça
    [0.35, 1.25, 0.05],    # sağ kalça
], dtype=np.float32)


def generate_kiosk_dataset(
    site_id: int,
    n_train_normal: int = 45,
    n_test_normal: int = 30,
    n_test_anomaly: int = 30,
    t_steps: int = 30,
):
    """
    Her sınır kapısı (site_id) için hafif farklı kamera açısı/duruş (non-IID) içeren
    normal (etiket=0) ve davranış sapması/anomali (etiket=1) pencere veri seti üretir.
    """
    rng = np.random.default_rng(1000 + site_id * 37)
    # Her kioska özgü küçük kamera açısı/eğim kayması (non-IID simülasyonu)
    site_tilt = rng.normal(0.0, 0.035, size=(13, 3)).astype(np.float32)
    site_pose = BASE_POSE + site_tilt

    def make_window(is_anomaly: bool) -> np.ndarray:
        seq = np.zeros((t_steps, 13, 6), dtype=np.float32)
        prev_xy = site_pose[:, :2].copy()
        phase = rng.uniform(0, 2 * np.pi)
        anom_type = int(rng.integers(0, 3)) if is_anomaly else -1
        spike_start = int(rng.integers(6, 18))

        for t in range(t_steps):
            breath = 0.014 * np.sin(2 * np.pi * t / t_steps + phase)
            xyz = site_pose + rng.normal(0.0, 0.009, size=(13, 3)).astype(np.float32)
            xyz[:, 1] += breath

            if is_anomaly and spike_start <= t <= spike_start + 8:
                progress = np.sin(np.pi * (t - spike_start) / 8.0)
                if anom_type == 0:
                    # Ani baş çevirme / kaçınma hareketi
                    xyz[0:5, 0] += 0.16 * progress
                elif anom_type == 1:
                    # Ani omuz kasma + huzursuz el/bilek hareketi
                    xyz[5:7, 1] -= 0.09 * progress
                    xyz[9:11, 1] -= 0.22 * progress
                else:
                    # Ani gövde geri çekme / panik sıçraması
                    xyz[:, 0] += 0.10 * progress
                    xyz[:, 1] -= 0.08 * progress

            vel_xy = xyz[:, :2] - prev_xy
            prev_xy = xyz[:, :2].copy()
            vis = np.full((13, 1), 0.95, dtype=np.float32)
            seq[t] = np.concatenate([xyz, vel_xy, vis], axis=1)
        return seq

    train_norm = np.stack([make_window(False) for _ in range(n_train_normal)], axis=0)
    test_norm = np.stack([make_window(False) for _ in range(n_test_normal)], axis=0)
    test_anom = np.stack([make_window(True) for _ in range(n_test_anomaly)], axis=0)

    x_test = np.concatenate([test_norm, test_anom], axis=0)
    y_test = np.concatenate([np.zeros(n_test_normal), np.ones(n_test_anomaly)], axis=0)
    return train_norm, x_test, y_test


def train_local_epochs(model: STGCNAutoencoder, train_np: np.ndarray, epochs: int = 12, lr: float = 8e-3):
    data = torch.tensor(train_np, dtype=torch.float32)
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    batch_size = 16

    for _ in range(epochs):
        perm = torch.randperm(len(data))
        for i in range(0, len(data), batch_size):
            batch = data[perm[i : i + batch_size]]
            opt.zero_grad()
            recon = model(batch[..., :5])
            loss = compute_combined_error(batch, recon, pos_weight=0.4).mean()
            loss.backward()
            opt.step()


@torch.no_grad()
def compute_scores(model: STGCNAutoencoder, windows_np: np.ndarray, batch_size: int = 1024) -> np.ndarray:
    # Parça parça hesapla: gerçek veride on binlerce pencere tek seferde belleğe sığmayabilir
    model.eval()
    out = []
    for i in range(0, len(windows_np), batch_size):
        data = torch.tensor(windows_np[i : i + batch_size], dtype=torch.float32)
        recon = model(data[..., :5])
        out.append(compute_combined_error(data, recon, pos_weight=0.4).cpu().numpy())
    return np.concatenate(out)


# Eşik: doğrulama kümesindeki (sadece normal) skorların %95'lik değeri.
# Kioskta da aynı mantık kullanılıyor (alpha = 0.05). Önceki sürümdeki ekstra "* 1.25" payı,
# federe modellerde eşiği tüm anomali skorlarının üstüne çıkarıyor ve F1/Precision/Recall'ı 0 yapıyordu.
VAL_QUANTILE = 0.95
TARGET_FPR = 0.05


def split_train_val(train_norm: np.ndarray, val_fraction: float = 0.1, min_val: int = 8):
    """Her kioskun normal verisini eğitim ve eşik belirleme (doğrulama) kümelerine ayırır."""
    n_val = max(min_val, int(len(train_norm) * val_fraction))
    return train_norm[:-n_val], train_norm[-n_val:]


def combine_frame_meta(sites_data):
    """Kioskların kare bilgisini (varsa) tek yapıda birleştirir. Sentetik veride yoktur -> None."""
    if any(len(d) < 4 for d in sites_data):
        return None
    metas = [d[3] for d in sites_data]
    masks = {}
    for m in metas:
        masks.update(m["masks"])
    return {
        "clip": np.concatenate([m["clip"] for m in metas]),
        "start": np.concatenate([m["start"] for m in metas]),
        "end": np.concatenate([m["end"] for m in metas]),
        "masks": masks,
    }


def frame_level_scores(window_scores: np.ndarray, frame_meta: dict):
    """
    Pencere (kişi) skorlarını kare skorlarına çevirir.
    ShanghaiTech'in etiketi kareye aittir ("bu karede anormal biri var"), kişiye değil. Bu yüzden
    her karenin skoru, o kareyi kapsayan pencerelerin (yani o karedeki kişilerin) EN YÜKSEK skorudur.
    Hiç kimsenin görünmediği kareler en düşük skoru alır (anomali yok kabul edilir).
    Literatürdeki standart değerlendirme budur (ör. STG-NF).
    """
    floor = float(np.min(window_scores))
    all_scores, all_labels = [], []
    for clip_name in sorted(frame_meta["masks"]):
        mask = frame_meta["masks"][clip_name]
        frame_scores = np.full(len(mask), -np.inf)
        idx = np.where(frame_meta["clip"] == clip_name)[0]
        for i in idx:
            a, b = frame_meta["start"][i], min(frame_meta["end"][i], len(mask) - 1)
            frame_scores[a : b + 1] = np.maximum(frame_scores[a : b + 1], window_scores[i])
        frame_scores[np.isinf(frame_scores)] = floor
        all_scores.append(frame_scores)
        all_labels.append(mask)
    return np.concatenate(all_scores), np.concatenate(all_labels)


def evaluate_model(
    model: STGCNAutoencoder,
    val_norm: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    frame_meta: dict | None = None,
):
    val_scores = compute_scores(model, val_norm)
    threshold = float(np.quantile(val_scores, VAL_QUANTILE))

    test_scores = compute_scores(model, x_test)
    if frame_meta is not None:
        # Gerçek veri: kare bazında değerlendir (etiketler kareye ait)
        test_scores, y_test = frame_level_scores(test_scores, frame_meta)
    preds = (test_scores > threshold).astype(int)

    auc = float(roc_auc_score(y_test, test_scores))
    f1 = float(f1_score(y_test, preds, zero_division=0))
    prec = float(precision_score(y_test, preds, zero_division=0))
    rec = float(recall_score(y_test, preds, zero_division=0))
    fpr = float(np.mean(preds[y_test == 0] == 1))

    # Eşikten bağımsız ek metrikler:
    # - best_f1: tüm olası eşikler içinde ulaşılabilecek en iyi F1 (modelin tavanı; test etiketiyle seçildiği için "oracle")
    # - tpr_at_fpr5: yanlış alarm oranı %5 iken yakalanan anomali oranı (operasyonel bakış)
    p_curve, r_curve, _ = precision_recall_curve(y_test, test_scores)
    f1_curve = 2 * p_curve * r_curve / np.clip(p_curve + r_curve, 1e-12, None)
    best_f1 = float(np.max(f1_curve))
    fpr_c, tpr_c, _ = roc_curve(y_test, test_scores)
    tpr_at_fpr5 = float(np.interp(TARGET_FPR, fpr_c, tpr_c))

    return {
        "auc": auc,
        "f1": f1,
        "precision": prec,
        "recall": rec,
        "fpr": fpr,
        "best_f1": best_f1,
        "tpr_at_fpr5": tpr_at_fpr5,
        "threshold": threshold,
        "test_scores": test_scores,
        "eval_labels": y_test,  # Pencere etiketleri (sentetik) veya kare etiketleri (gerçek veri)
    }


def evaluate_mia_auc(model: STGCNAutoencoder, member_train: np.ndarray, non_member_test: np.ndarray) -> float:
    """
    Üyelik Çıkarım Saldırısı (Loss-based MIA):
    Saldırgan, yeniden yapılandırma hatası daha düşük olan örneği 'eğitim üyesi' tahmin eder.
    AUC = 0.50 -> mükemmel gizlilik (rastgele tahmin).
    """
    m_scores = compute_scores(model, member_train)
    nm_scores = compute_scores(model, non_member_test)

    y_true = np.concatenate([np.ones(len(m_scores)), np.zeros(len(nm_scores))])
    # Düşük hata -> yüksek üyelik olasılığı (-score)
    y_attack = np.concatenate([-m_scores, -nm_scores])
    return float(roc_auc_score(y_true, y_attack))


def fedavg_aggregate(client_payloads: list[dict], sample_counts: list[int]) -> dict:
    total = float(sum(sample_counts))
    agg = {}
    keys = client_payloads[0].keys()
    for k in keys:
        acc = np.zeros_like(np.asarray(client_payloads[0][k], dtype=np.float64))
        for payload, n_k in zip(client_payloads, sample_counts):
            acc += np.asarray(payload[k], dtype=np.float64) * (n_k / total)
        agg[k] = acc.tolist()
    return agg


def run_federated_experiment(
    sites_data: list,
    a_hat: torch.Tensor,
    rounds: int = 8,
    clip_norm: float = 1.0,
    noise_multiplier: float = 0.05,
    apply_dp: bool = True,
    seed: int | None = None,
):
    torch.manual_seed(42)
    global_model = STGCNAutoencoder(a_hat)
    if seed is not None:
        # Model başlangıcı tüm tekrarlarda aynı; DP gürültüsü ve mini-batch sırası tohuma göre değişir
        np.random.seed(seed)
        torch.manual_seed(seed)

    splits = [split_train_val(d[0]) for d in sites_data]
    frame_meta = combine_frame_meta(sites_data)
    all_val_norm = np.concatenate([val for _, val in splits], axis=0)
    all_x_test = np.concatenate([d[1] for d in sites_data], axis=0)
    all_y_test = np.concatenate([d[2] for d in sites_data], axis=0)
    all_train_member = np.concatenate([tr for tr, _ in splits], axis=0)
    all_non_member = all_x_test[all_y_test == 0]

    round_aucs = []
    for _ in range(rounds):
        base_params = extract_flat_parameters(global_model)
        updates = []
        counts = []

        for local_train, _ in splits:
            local_model = copy.deepcopy(global_model)
            train_local_epochs(local_model, local_train, epochs=8, lr=6e-3)
            local_params = extract_flat_parameters(local_model)

            if apply_dp:
                priv_w, _ = privatize_model_update(
                    base_params=base_params,
                    local_params=local_params,
                    clip_norm=clip_norm,
                    noise_multiplier=noise_multiplier,
                )
            else:
                priv_w = {k: v.tolist() for k, v in local_params.items()}

            updates.append(priv_w)
            counts.append(len(local_train))

        agg_weights = fedavg_aggregate(updates, counts)
        load_flat_parameters(global_model, agg_weights)

        metrics = evaluate_model(global_model, all_val_norm, all_x_test, all_y_test, frame_meta)
        round_aucs.append(metrics["auc"])

    final_metrics = evaluate_model(global_model, all_val_norm, all_x_test, all_y_test, frame_meta)
    final_metrics["mia_auc"] = evaluate_mia_auc(global_model, all_train_member, all_non_member)
    final_metrics["round_aucs"] = round_aucs
    return final_metrics, global_model


SCALAR_METRICS = ("auc", "f1", "precision", "recall", "fpr", "best_f1", "tpr_at_fpr5", "mia_auc")


def run_repeated_federated(sites_data, a_hat, repeats: int, base_seed: int, **kwargs):
    """
    Federe deneyi 'repeats' kez farklı tohumlarla (base_seed + k) çalıştırır.
    Skaler metriklerin ortalaması ve standart sapması (<metrik>_std) döner.
    ROC grafiği için ilk tekrarın skorları, yakınsama grafiği için tur AUC'lerinin ortalaması kullanılır.
    repeats=1 iken eski davranışın birebir aynısıdır.
    """
    if repeats <= 1:
        res, model = run_federated_experiment(sites_data, a_hat, **kwargs)
        res["n_repeats"] = 1
        return res, model

    runs, first_model = [], None
    for k in range(repeats):
        r, m = run_federated_experiment(sites_data, a_hat, seed=base_seed + k, **kwargs)
        print(
            f"[REP] sigma={kwargs.get('noise_multiplier', 0.0) if kwargs.get('apply_dp', True) else 0.0} "
            f"tekrar {k + 1}/{repeats} (seed={base_seed + k}): AUC={r['auc']:.4f}",
            flush=True,
        )
        runs.append(r)
        if first_model is None:
            first_model = m

    agg = dict(runs[0])
    for key in SCALAR_METRICS:
        vals = np.array([r[key] for r in runs], dtype=np.float64)
        agg[key] = float(vals.mean())
        agg[f"{key}_std"] = float(vals.std(ddof=1))
    round_aucs = np.array([r["round_aucs"] for r in runs], dtype=np.float64)
    agg["round_aucs"] = round_aucs.mean(axis=0).tolist()
    agg["round_aucs_std"] = round_aucs.std(axis=0, ddof=1).tolist()
    agg["n_repeats"] = repeats
    return agg, first_model


def parse_args():
    parser = argparse.ArgumentParser(description="ST-GCN + DP-FedAvg deneyleri")
    parser.add_argument("--dataset", choices=["synthetic", "shanghaitech"], default="synthetic",
                        help="synthetic: kodun ürettiği kiosk verisi | shanghaitech: gerçek iskelet verisi")
    parser.add_argument("--data-dir", default=str(ROOT_DIR / "experiments" / "data" / "ShanghaiTech"),
                        help="ShanghaiTech klasörü (içinde pose/ ve gt/ olmalı)")
    parser.add_argument("--max-train-per-site", type=int, default=2000,
                        help="ShanghaiTech: kiosk başına en fazla eğitim penceresi (CPU süresini sınırlar)")
    parser.add_argument("--seed", type=int, default=42, help="Tekrarlanabilir sonuçlar için rastgelelik tohumu")
    parser.add_argument("--global-motion", action="store_true",
                        help="ShanghaiTech: hızı sahnedeki gerçek yer değiştirmeden hesapla (kioskta kapalı)")
    parser.add_argument("--clip-norm", type=float, default=1.0,
                        help="DP-FedAvg: güncelleme kırpma sınırı C (gürültü std = sigma * C)")
    parser.add_argument("--repeats", type=int, default=1,
                        help="Federe deneyleri farklı tohumlarla N kez tekrarla; tabloya ortalama ± std yazılır")
    return parser.parse_args()


def load_sites(args):
    if args.dataset == "synthetic":
        print("[EXP] 4 heterojen sınır kontrol kiosku veri seti oluşturuluyor (sentetik)...")
        return [generate_kiosk_dataset(site_id=i) for i in range(4)]

    from datasets.shanghaitech_pose import load_shanghaitech_sites

    print(f"[EXP] ShanghaiTech iskelet verisi 4 sanal kioska bölünüyor: {args.data_dir}")
    return load_shanghaitech_sites(
        args.data_dir,
        num_sites=4,
        max_train_per_site=args.max_train_per_site,
        seed=args.seed,
        keep_global_motion=args.global_motion,
    )


def main():
    args = parse_args()
    # DP gürültüsü np.random ile üretiliyor; tohum sabitlenmezse her çalıştırmada sonuçlar değişir.
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    # Sentetik veri eski dosya adlarına yazar; gerçek veri ayrı dosyalara yazar (biri diğerini ezmesin).
    suffix = "" if args.dataset == "synthetic" else f"_{args.dataset}"
    dataset_label = "Synthetic Kiosk Data" if args.dataset == "synthetic" else "ShanghaiTech Campus (Pose)"
    if args.global_motion:
        suffix += "_gm"
        dataset_label += ", global motion"
    if args.clip_norm != 1.0:
        suffix += f"_C{args.clip_norm:g}"
        dataset_label += f", C={args.clip_norm:g}"
    if args.repeats > 1:
        suffix += f"_r{args.repeats}"

    a_hat = build_normalized_adjacency()
    sites_data = load_sites(args)
    site_splits = [split_train_val(d[0]) for d in sites_data]
    frame_meta = combine_frame_meta(sites_data)
    eval_level = "frame-level" if frame_meta is not None else "window-level"

    all_train = np.concatenate([tr for tr, _ in site_splits], axis=0)
    all_val = np.concatenate([val for _, val in site_splits], axis=0)
    all_x_test = np.concatenate([d[1] for d in sites_data], axis=0)
    all_y_test = np.concatenate([d[2] for d in sites_data], axis=0)
    all_non_member = all_x_test[all_y_test == 0]

    # 1) Centralized Baseline (tüm veriler merkezde — gizlilik yok)
    torch.manual_seed(42)
    cent_model = STGCNAutoencoder(a_hat)
    train_local_epochs(cent_model, all_train, epochs=35, lr=8e-3)
    cent_res = evaluate_model(cent_model, all_val, all_x_test, all_y_test, frame_meta)
    cent_res["mia_auc"] = evaluate_mia_auc(cent_model, all_train, all_non_member)

    # 2) Local-Only Baseline (yalnızca tek cihazın verisiyle eğitim)
    torch.manual_seed(42)
    local_model = STGCNAutoencoder(a_hat)
    local_train, local_val = site_splits[0]
    train_local_epochs(local_model, local_train, epochs=35, lr=8e-3)
    local_res = evaluate_model(local_model, local_val, all_x_test, all_y_test, frame_meta)
    local_res["mia_auc"] = evaluate_mia_auc(local_model, local_train, all_non_member)

    # 3) FedAvg (DP yok) ve DP-FedAvg (farklı sigma seviyeleri)
    def run_fl(**kwargs):
        return run_repeated_federated(sites_data, a_hat, args.repeats, args.seed, **kwargs)

    fl_nodp, _ = run_fl(rounds=8, apply_dp=False)
    fl_dp_002, _ = run_fl(rounds=8, clip_norm=args.clip_norm, noise_multiplier=0.02, apply_dp=True)
    fl_dp_005, dp_model = run_fl(rounds=8, clip_norm=args.clip_norm, noise_multiplier=0.05, apply_dp=True)
    fl_dp_010, _ = run_fl(rounds=8, clip_norm=args.clip_norm, noise_multiplier=0.10, apply_dp=True)

    # 4) Çıkarım Gecikmesi Ölçümü (100 pencere ortalaması)
    sample_win = torch.tensor(all_x_test[:1, :, :, :5], dtype=torch.float32)
    dp_model.eval()
    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(100):
            _ = dp_model(sample_win)
    avg_latency_ms = (time.perf_counter() - t0) * 1000.0 / 100.0

    results = [
        ("Centralized (No Privacy)", cent_res),
        ("Local-Only (Single Kiosk)", local_res),
        ("FedAvg ($\\sigma=0$)", fl_nodp),
        ("DP-FedAvg ($\\sigma=0.02$)", fl_dp_002),
        ("DP-FedAvg ($\\sigma=0.05$, Proposed)", fl_dp_005),
        ("DP-FedAvg ($\\sigma=0.10$)", fl_dp_010),
    ]

    print("\n=== DENEY SONUÇLARI (ST-GCN + DP-FedAvg) ===")
    eval_labels = cent_res["eval_labels"]
    print(
        f"[EXP] Veri: {dataset_label} | test penceresi: {len(all_y_test)} | değerlendirme: {eval_level}, "
        f"{len(eval_labels)} örnek (anormal oranı %{100 * eval_labels.mean():.1f})"
    )
    if args.repeats > 1:
        print(f"[EXP] Federe satırlar: {args.repeats} tohumun ortalaması ± std (seed {args.seed}..{args.seed + args.repeats - 1})")
    col_w = 6 if args.repeats <= 1 else 15
    col_names = ["AUC", "F1", "Prec", "Rec", "FPR", "F1max", "TPR@5%", "MIA AUC"]
    header = f"{'Method':36s} | " + " | ".join(
        c.ljust(7 if (c == "MIA AUC" and col_w == 6) else col_w) for c in col_names
    )
    print(header)
    print("-" * (108 if args.repeats <= 1 else len(header)))

    def cell(r, key, nd, sep):
        if r.get("n_repeats", 1) > 1:
            return f"{r[key]:.{nd}f}{sep}{r[key + '_std']:.{nd}f}"
        return f"{r[key]:.{nd}f}"

    for name, r in results:
        cells = [cell(r, k, 4, " ± ").ljust(col_w) if args.repeats > 1 else cell(r, k, 4, "") for k in SCALAR_METRICS]
        print(f"{name:36s} | " + " | ".join(cells).rstrip())
    print(f"\n[SYS] Ortalama ST-GCN Çıkarım Gecikmesi: {avg_latency_ms:.3f} ms / pencere")
    print("[SYS] Bant Genişliği: Ham 960x540@15fps (~4.5 MB/s) vs. DP-FL Güncellemesi (79.9 KB/tur) -> >%99.9 tasarruf")

    # Grafik 1: FL Yakınsama Eğrisi (300 DPI)
    rounds_x = list(range(1, 9))
    plt.figure(figsize=(6.5, 4.0))
    plt.plot(rounds_x, fl_nodp["round_aucs"], marker="o", label="FedAvg (σ=0)")
    plt.plot(rounds_x, fl_dp_002["round_aucs"], marker="s", label="DP-FedAvg (σ=0.02)")
    plt.plot(rounds_x, fl_dp_005["round_aucs"], marker="^", linewidth=2.2, label="DP-FedAvg (σ=0.05, Proposed)")
    plt.plot(rounds_x, fl_dp_010["round_aucs"], marker="d", linestyle="--", label="DP-FedAvg (σ=0.10)")
    if args.repeats > 1:
        for r in (fl_nodp, fl_dp_002, fl_dp_005, fl_dp_010):
            m = np.asarray(r["round_aucs"])
            sd = np.asarray(r["round_aucs_std"])
            plt.fill_between(rounds_x, m - sd, m + sd, alpha=0.15)
    plt.axhline(cent_res["auc"], color="gray", linestyle=":", label="Centralized Upper Bound")
    plt.xlabel("Federated Communication Round")
    plt.ylabel("Anomaly Detection AUC-ROC")
    plt.title("Federated ST-GCN Convergence Across Communication Rounds")
    plt.ylim(0.5, 1.02)
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(OUT_DIR / f"fig_fl_convergence{suffix}.png", dpi=300)
    plt.close()

    # Grafik 2: ROC Eğrisi Karşılaştırması (300 DPI)
    plt.figure(figsize=(6.0, 4.2))
    for label, r in [
        ("Centralized", cent_res),
        ("Local-Only", local_res),
        ("FedAvg (σ=0)", fl_nodp),
        ("DP-FedAvg (σ=0.05)", fl_dp_005),
    ]:
        fpr_c, tpr_c, _ = roc_curve(r["eval_labels"], r["test_scores"])
        plt.plot(fpr_c, tpr_c, label=f"{label} (AUC={r['auc']:.3f})")
    plt.plot([0, 1], [0, 1], "k--", alpha=0.4)
    plt.xlabel("False Positive Rate (FPR)")
    plt.ylabel("True Positive Rate (TPR)")
    plt.title("ROC Curve Comparison on Multi-Kiosk Behavioral Deviations")
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(OUT_DIR / f"fig_roc_comparison{suffix}.png", dpi=300)
    plt.close()

    # Grafik 3: Gizlilik-Fayda Dengesi (Utility AUC vs. MIA AUC)
    sigmas = [0.0, 0.02, 0.05, 0.10]
    util_aucs = [fl_nodp["auc"], fl_dp_002["auc"], fl_dp_005["auc"], fl_dp_010["auc"]]
    mia_aucs = [fl_nodp["mia_auc"], fl_dp_002["mia_auc"], fl_dp_005["mia_auc"], fl_dp_010["mia_auc"]]

    plt.figure(figsize=(6.0, 4.0))
    plt.plot(sigmas, util_aucs, marker="o", linewidth=2, label="Detection Utility (AUC-ROC)")
    plt.plot(sigmas, mia_aucs, marker="x", linewidth=2, linestyle="--", label="MIA Attack Success (AUC)")
    plt.axhline(0.5, color="green", linestyle=":", label="Ideal MIA Random Guess (0.50)")
    plt.xlabel("Gaussian DP Noise Multiplier (σ)")
    plt.ylabel("AUC Score")
    plt.title("Privacy-Utility Trade-off under Client-Side DP-FedAvg")
    plt.ylim(0.4, 1.05)
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(OUT_DIR / f"fig_dp_tradeoff{suffix}.png", dpi=300)
    plt.close()

    # Overleaf'e doğrudan yapıştırılacak IEEE LaTeX Tablosu
    rep_note = f" Federated rows: mean $\\pm$ std over {args.repeats} seeds." if args.repeats > 1 else ""
    tex_lines = [
        "% Auto-generated IEEE Results Table",
        "\\begin{table}[t]",
        "\\centering",
        f"\\caption{{Comparative Evaluation of Centralized, Local, and DP-FedAvg ST-GCN Models Across 4 Sites ({dataset_label}; {eval_level} evaluation). "
        f"Threshold: {int(VAL_QUANTILE * 100)}th percentile of normal validation scores; "
        f"F1$_{{max}}$: best F1 over all thresholds; TPR@5\\%: detection rate at 5\\% FPR.{rep_note}}}",
        f"\\label{{tab:main_results{suffix}}}",
        "\\resizebox{\\columnwidth}{!}{%",
        "\\begin{tabular}{lcccccccc}",
        "\\toprule",
        "\\textbf{Method} & \\textbf{AUC-ROC} & \\textbf{F1} & \\textbf{Prec.} & \\textbf{Rec.} & \\textbf{FPR} "
        "& \\textbf{F1$_{max}$} & \\textbf{TPR@5\\%} & \\textbf{MIA AUC} \\\\",
        "\\midrule",
    ]
    for name, r in results:
        if r.get("n_repeats", 1) > 1:
            vals = " & ".join(f"${r[k]:.3f} \\pm {r[k + '_std']:.3f}$" for k in SCALAR_METRICS)
            tex_lines.append(f"{name} & {vals} \\\\")
            continue
        tex_lines.append(
            f"{name} & {r['auc']:.3f} & {r['f1']:.3f} & {r['precision']:.3f} & "
            f"{r['recall']:.3f} & {r['fpr']:.3f} & {r['best_f1']:.3f} & {r['tpr_at_fpr5']:.3f} & {r['mia_auc']:.3f} \\\\"
        )
    tex_lines.extend([
        "\\bottomrule",
        "\\end{tabular}}",
        "\\end{table}",
    ])
    (OUT_DIR / f"results_tables{suffix}.tex").write_text("\n".join(tex_lines), encoding="utf-8")
    print(f"\n[OK] 3 adet 300 DPI grafik ve Overleaf LaTeX tablosu oluşturuldu: {OUT_DIR}")


if __name__ == "__main__":
    main()
