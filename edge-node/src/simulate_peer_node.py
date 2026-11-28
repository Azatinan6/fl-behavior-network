"""
İkinci sınır kontrol noktasını (kiosk-gate-beta / SAW-TERM-2) simüle eder:
1) Sunucuya kayıt olur ve varsa son global modeli indirir.
2) Normal duruş/nefes mikro hareketlerinden oluşan yerel pencerelerle ST-GCN eğitir.
3) L2 norm kırpma + Gauss DP gürültüsü ekleyip Spring Boot'a gönderir (FedAvg'yi tetikler).
"""
import numpy as np
import yaml

from fl_client.api_client import CoordinatorApiClient
from fl_client.dp_privacy import privatize_model_update
from model.scorer import EdgeAnomalyDetector


def generate_synthetic_normal_windows(num_windows: int = 35, t_steps: int = 30) -> list[np.ndarray]:
    rng = np.random.default_rng(101)
    # 13 eklem için normalize edilmiş sakin üst vücut duruş şablonu
    base_pose = np.array([
        [0.0, -0.55, -0.10],   # burun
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

    windows = []
    for _ in range(num_windows):
        seq = np.zeros((t_steps, 13, 6), dtype=np.float32)
        prev_xy = base_pose[:, :2].copy()
        phase = rng.uniform(0, 2 * np.pi)
        for t in range(t_steps):
            # Doğal nefes alma salınımı + hafif ölçüm gürültüsü
            breath = 0.015 * np.sin(2 * np.pi * t / t_steps + phase)
            xyz = base_pose + rng.normal(0.0, 0.008, size=base_pose.shape).astype(np.float32)
            xyz[:, 1] += breath
            vel_xy = xyz[:, :2] - prev_xy
            prev_xy = xyz[:, :2].copy()
            vis = np.full((13, 1), 0.95, dtype=np.float32)
            seq[t] = np.concatenate([xyz, vel_xy, vis], axis=1)
        windows.append(seq)
    return windows


def main():
    with open("config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    peer_client = CoordinatorApiClient(
        coordinator_url=cfg["node"]["coordinator_url"],
        node_name="kiosk-gate-beta",
        site_code="SAW-TERM-2",
        credentials_path=".peer_beta_credentials.json",
    )
    if not peer_client.connect_or_register():
        raise SystemExit("Spring Boot merkez sunucusuna bağlanılamadı.")

    mcfg = cfg["model"]
    fl_cfg = cfg.get("federated", {"clip_norm": 1.0, "noise_multiplier": 0.05})

    detector = EdgeAnomalyDetector(
        alpha=mcfg["alpha"],
        threshold_margin=mcfg["threshold_margin"],
        min_threshold=mcfg["min_threshold"],
        pos_weight=mcfg["pos_weight"],
        calibration_epochs=mcfg["calibration_epochs"],
        model_version=mcfg["version"],
    )

    latest_global = peer_client.fetch_latest_global_model()
    if latest_global is not None:
        detector.apply_global_model(
            round_number=latest_global["roundNumber"],
            model_version=latest_global["modelVersion"],
            weights=latest_global["weights"],
        )

    for w in generate_synthetic_normal_windows(num_windows=40):
        detector.collect_baseline(w)

    detector.fit_on_baseline()

    privatized, report = privatize_model_update(
        base_params=detector.base_params_snapshot,
        local_params=detector.get_local_params(),
        clip_norm=fl_cfg["clip_norm"],
        noise_multiplier=fl_cfg["noise_multiplier"],
    )
    print(
        f"[PEER-BETA DP] Kırpma={'EVET' if report.was_clipped else 'HAYIR'} | "
        f"||dW||_2: {report.raw_delta_l2:.4f} -> {report.clipped_delta_l2:.4f} | "
        f"sigma={report.noise_multiplier}"
    )

    peer_client.submit_dp_update(
        base_round=detector.base_round,
        sample_count=detector.last_train_samples,
        clip_norm=report.clip_norm,
        noise_multiplier=report.noise_multiplier,
        privatized_weights=privatized,
    )


if __name__ == "__main__":
    main()
