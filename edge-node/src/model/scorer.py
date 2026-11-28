import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch

from fl_client.dp_privacy import extract_flat_parameters, load_flat_parameters
from model.graph import build_normalized_adjacency
from model.st_gcn_ae import STGCNAutoencoder, compute_combined_error


@dataclass
class ScoreResult:
    score: float
    threshold: float
    is_anomaly: bool
    latency_ms: float


class EdgeAnomalyDetector:
    def __init__(
        self,
        alpha: float = 0.05,
        threshold_margin: float = 1.8,
        min_threshold: float = 0.008,
        pos_weight: float = 0.4,
        calibration_epochs: int = 25,
        model_version: str = "st-gcn-ae-v1.0-local",
    ):
        # Tur 0'da tüm düğümlerin aynı W_0 başlangıcına sahip olması için sabit tohum
        torch.manual_seed(42)

        self.device = torch.device("cpu")
        self.a_hat = build_normalized_adjacency().to(self.device)
        self.model = STGCNAutoencoder(self.a_hat).to(self.device)

        self.alpha = alpha
        self.threshold_margin = threshold_margin
        self.min_threshold = min_threshold
        self.pos_weight = pos_weight
        self.calibration_epochs = calibration_epochs
        self.model_version = model_version
        self.base_round: int = 0

        self.baseline_windows: List[np.ndarray] = []
        self.is_calibrated: bool = False
        self.threshold: float = min_threshold
        self.last_train_samples: int = 0
        self.base_params_snapshot: Optional[Dict[str, np.ndarray]] = None

    def apply_global_model(self, round_number: int, model_version: str, weights: Dict[str, list]) -> None:
        """Spring Boot'tan indirilen en güncel global FL ağırlıklarını modele yükler."""
        load_flat_parameters(self.model, weights)
        self.base_round = round_number
        self.model_version = model_version
        print(f"[FL] Global model yüklendi: {model_version} (Tur {round_number})")

    def collect_baseline(self, window_tensor: np.ndarray) -> None:
        if len(self.baseline_windows) < 160:
            self.baseline_windows.append(window_tensor.copy())

    def fit_on_baseline(self) -> float:
        n = len(self.baseline_windows)
        # Yerel eğitim başlamadan önceki W_base kopyasını al (DP delta hesabı için)
        self.base_params_snapshot = extract_flat_parameters(self.model)

        if n < 6:
            print(f"[WARN] Yetersiz kalibrasyon penceresi ({n}). Varsayılan eşik kullanılıyor.")
            self.threshold = max(self.min_threshold, 0.03)
            self.last_train_samples = max(n, 1)
            self.is_calibrated = True
            return self.threshold

        t0 = time.perf_counter()
        data = torch.tensor(np.stack(self.baseline_windows, axis=0), dtype=torch.float32, device=self.device)

        split_idx = max(4, int(n * 0.8))
        train_data = data[:split_idx]
        val_data = data[split_idx:] if split_idx < n else data
        self.last_train_samples = len(train_data)

        self.model.train()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=1e-2)
        batch_size = min(16, len(train_data))

        for _ in range(self.calibration_epochs):
            perm = torch.randperm(len(train_data), device=self.device)
            for start in range(0, len(train_data), batch_size):
                batch = train_data[perm[start : start + batch_size]]
                optimizer.zero_grad()
                recon = self.model(batch[..., :5])
                loss = compute_combined_error(batch, recon, pos_weight=self.pos_weight).mean()
                loss.backward()
                optimizer.step()

        self.model.eval()
        with torch.no_grad():
            val_recon = self.model(val_data[..., :5])
            val_errors = compute_combined_error(val_data, val_recon, pos_weight=self.pos_weight).cpu().numpy()

        raw_quantile = float(np.quantile(val_errors, 1.0 - self.alpha))
        self.threshold = max(raw_quantile * self.threshold_margin, self.min_threshold)
        self.is_calibrated = True

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        print(
            f"[AI] Kalibrasyon tamamlandı ({elapsed_ms:.0f} ms) | "
            f"pencereler={n} (train={len(train_data)}, val={len(val_data)}) | "
            f"val_q95={raw_quantile:.5f} | dinamik eşik τ={self.threshold:.5f}"
        )
        return self.threshold

    def get_local_params(self) -> Dict[str, np.ndarray]:
        return extract_flat_parameters(self.model)

    def score_window(self, window_tensor: np.ndarray) -> ScoreResult:
        t0 = time.perf_counter()
        self.model.eval()

        batch = torch.tensor(window_tensor[None, ...], dtype=torch.float32, device=self.device)
        with torch.no_grad():
            recon = self.model(batch[..., :5])
            score = float(compute_combined_error(batch, recon, pos_weight=self.pos_weight).item())

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return ScoreResult(
            score=score,
            threshold=self.threshold,
            is_anomaly=(score > self.threshold),
            latency_ms=latency_ms,
        )

    def save_weights(self, path: str) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), out)
