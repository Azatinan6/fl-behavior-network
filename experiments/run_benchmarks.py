import copy
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score, roc_curve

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
def compute_scores(model: STGCNAutoencoder, windows_np: np.ndarray) -> np.ndarray:
    model.eval()
    data = torch.tensor(windows_np, dtype=torch.float32)
    recon = model(data[..., :5])
    return compute_combined_error(data, recon, pos_weight=0.4).cpu().numpy()


def evaluate_model(model: STGCNAutoencoder, val_norm: np.ndarray, x_test: np.ndarray, y_test: np.ndarray):
    val_scores = compute_scores(model, val_norm)
    threshold = float(np.quantile(val_scores, 0.95)) * 1.25

    test_scores = compute_scores(model, x_test)
    preds = (test_scores > threshold).astype(int)

    auc = float(roc_auc_score(y_test, test_scores))
    f1 = float(f1_score(y_test, preds, zero_division=0))
    prec = float(precision_score(y_test, preds, zero_division=0))
    rec = float(recall_score(y_test, preds, zero_division=0))
    fpr = float(np.mean(preds[y_test == 0] == 1))

    # Basit kayıp tabanlı MIA saldırısı (üye normal eğitim verisi vs üye olmayan normal test verisi)
    return {
        "auc": auc,
        "f1": f1,
        "precision": prec,
        "recall": rec,
        "fpr": fpr,
        "test_scores": test_scores,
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
):
    torch.manual_seed(42)
    global_model = STGCNAutoencoder(a_hat)

    all_val_norm = np.concatenate([d[0][-8:] for d in sites_data], axis=0)
    all_x_test = np.concatenate([d[1] for d in sites_data], axis=0)
    all_y_test = np.concatenate([d[2] for d in sites_data], axis=0)
    all_train_member = np.concatenate([d[0][:-8] for d in sites_data], axis=0)
    all_non_member = all_x_test[all_y_test == 0]

    round_aucs = []
    for _ in range(rounds):
        base_params = extract_flat_parameters(global_model)
        updates = []
        counts = []

        for train_norm, _, _ in sites_data:
            local_train = train_norm[:-8]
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

        metrics = evaluate_model(global_model, all_val_norm, all_x_test, all_y_test)
        round_aucs.append(metrics["auc"])

    final_metrics = evaluate_model(global_model, all_val_norm, all_x_test, all_y_test)
    final_metrics["mia_auc"] = evaluate_mia_auc(global_model, all_train_member, all_non_member)
    final_metrics["round_aucs"] = round_aucs
    return final_metrics, global_model


def main():
    print("[EXP] 4 heterojen sınır kontrol kiosku veri seti oluşturuluyor...")
    a_hat = build_normalized_adjacency()
    sites_data = [generate_kiosk_dataset(site_id=i) for i in range(4)]

    all_train = np.concatenate([d[0][:-8] for d in sites_data], axis=0)
    all_val = np.concatenate([d[0][-8:] for d in sites_data], axis=0)
    all_x_test = np.concatenate([d[1] for d in sites_data], axis=0)
    all_y_test = np.concatenate([d[2] for d in sites_data], axis=0)
    all_non_member = all_x_test[all_y_test == 0]

    # 1) Centralized Baseline (tüm veriler merkezde — gizlilik yok)
    torch.manual_seed(42)
    cent_model = STGCNAutoencoder(a_hat)
    train_local_epochs(cent_model, all_train, epochs=35, lr=8e-3)
    cent_res = evaluate_model(cent_model, all_val, all_x_test, all_y_test)
    cent_res["mia_auc"] = evaluate_mia_auc(cent_model, all_train, all_non_member)

    # 2) Local-Only Baseline (yalnızca tek cihazın verisiyle eğitim)
    torch.manual_seed(42)
    local_model = STGCNAutoencoder(a_hat)
    train_local_epochs(local_model, sites_data[0][0][:-8], epochs=35, lr=8e-3)
    local_res = evaluate_model(local_model, sites_data[0][0][-8:], all_x_test, all_y_test)
    local_res["mia_auc"] = evaluate_mia_auc(local_model, sites_data[0][0][:-8], all_non_member)

    # 3) FedAvg (DP yok) ve DP-FedAvg (farklı sigma seviyeleri)
    fl_nodp, _ = run_federated_experiment(sites_data, a_hat, rounds=8, apply_dp=False)
    fl_dp_002, _ = run_federated_experiment(sites_data, a_hat, rounds=8, clip_norm=1.0, noise_multiplier=0.02, apply_dp=True)
    fl_dp_005, dp_model = run_federated_experiment(sites_data, a_hat, rounds=8, clip_norm=1.0, noise_multiplier=0.05, apply_dp=True)
    fl_dp_010, _ = run_federated_experiment(sites_data, a_hat, rounds=8, clip_norm=1.0, noise_multiplier=0.10, apply_dp=True)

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
    print(f"{'Method':36s} | {'AUC':6s} | {'F1':6s} | {'Prec':6s} | {'Rec':6s} | {'FPR':6s} | {'MIA AUC':7s}")
    print("-" * 88)
    for name, r in results:
        print(
            f"{name:36s} | {r['auc']:.4f} | {r['f1']:.4f} | {r['precision']:.4f} | "
            f"{r['recall']:.4f} | {r['fpr']:.4f} | {r['mia_auc']:.4f}"
        )
    print(f"\n[SYS] Ortalama ST-GCN Çıkarım Gecikmesi: {avg_latency_ms:.3f} ms / pencere")
    print("[SYS] Bant Genişliği: Ham 960x540@15fps (~4.5 MB/s) vs. DP-FL Güncellemesi (79.9 KB/tur) -> >%99.9 tasarruf")

    # Grafik 1: FL Yakınsama Eğrisi (300 DPI)
    rounds_x = list(range(1, 9))
    plt.figure(figsize=(6.5, 4.0))
    plt.plot(rounds_x, fl_nodp["round_aucs"], marker="o", label="FedAvg (σ=0)")
    plt.plot(rounds_x, fl_dp_002["round_aucs"], marker="s", label="DP-FedAvg (σ=0.02)")
    plt.plot(rounds_x, fl_dp_005["round_aucs"], marker="^", linewidth=2.2, label="DP-FedAvg (σ=0.05, Proposed)")
    plt.plot(rounds_x, fl_dp_010["round_aucs"], marker="d", linestyle="--", label="DP-FedAvg (σ=0.10)")
    plt.axhline(cent_res["auc"], color="gray", linestyle=":", label="Centralized Upper Bound")
    plt.xlabel("Federated Communication Round")
    plt.ylabel("Anomaly Detection AUC-ROC")
    plt.title("Federated ST-GCN Convergence Across Communication Rounds")
    plt.ylim(0.5, 1.02)
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "fig_fl_convergence.png", dpi=300)
    plt.close()

    # Grafik 2: ROC Eğrisi Karşılaştırması (300 DPI)
    plt.figure(figsize=(6.0, 4.2))
    for label, r in [
        ("Centralized", cent_res),
        ("Local-Only", local_res),
        ("FedAvg (σ=0)", fl_nodp),
        ("DP-FedAvg (σ=0.05)", fl_dp_005),
    ]:
        fpr_c, tpr_c, _ = roc_curve(all_y_test, r["test_scores"])
        plt.plot(fpr_c, tpr_c, label=f"{label} (AUC={r['auc']:.3f})")
    plt.plot([0, 1], [0, 1], "k--", alpha=0.4)
    plt.xlabel("False Positive Rate (FPR)")
    plt.ylabel("True Positive Rate (TPR)")
    plt.title("ROC Curve Comparison on Multi-Kiosk Behavioral Deviations")
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "fig_roc_comparison.png", dpi=300)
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
    plt.savefig(OUT_DIR / "fig_dp_tradeoff.png", dpi=300)
    plt.close()

    # Overleaf'e doğrudan yapıştırılacak IEEE LaTeX Tablosu
    tex_lines = [
        "% Auto-generated IEEE Results Table",
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Comparative Evaluation of Centralized, Local, and DP-FedAvg ST-GCN Models Across 4 Border Kiosks}",
        "\\label{tab:main_results}",
        "\\resizebox{\\columnwidth}{!}{%",
        "\\begin{tabular}{lcccccc}",
        "\\toprule",
        "\\textbf{Method} & \\textbf{AUC-ROC} & \\textbf{F1} & \\textbf{Prec.} & \\textbf{Rec.} & \\textbf{FPR} & \\textbf{MIA AUC} \\\\",
        "\\midrule",
    ]
    for name, r in results:
        tex_lines.append(
            f"{name} & {r['auc']:.3f} & {r['f1']:.3f} & {r['precision']:.3f} & "
            f"{r['recall']:.3f} & {r['fpr']:.3f} & {r['mia_auc']:.3f} \\\\"
        )
    tex_lines.extend([
        "\\bottomrule",
        "\\end{tabular}}",
        "\\end{table}",
    ])
    (OUT_DIR / "results_tables.tex").write_text("\n".join(tex_lines), encoding="utf-8")
    print(f"\n[OK] 3 adet 300 DPI grafik ve Overleaf LaTeX tablosu oluşturuldu: {OUT_DIR}")


if __name__ == "__main__":
    main()
