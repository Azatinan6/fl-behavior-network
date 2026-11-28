from dataclasses import dataclass
from typing import Dict
import numpy as np
import torch


@dataclass
class DPReport:
    raw_delta_l2: float
    clipped_delta_l2: float
    was_clipped: bool
    clip_norm: float
    noise_multiplier: float
    num_parameters: int


def extract_flat_parameters(model: torch.nn.Module) -> Dict[str, np.ndarray]:
    """Modelin yalnızca eğitilebilir ağırlıklarını (buffer hariç) 1D float64 dizi olarak alır."""
    return {
        name: param.detach().cpu().numpy().astype(np.float64).ravel().copy()
        for name, param in model.named_parameters()
    }


def load_flat_parameters(model: torch.nn.Module, flat_weights: Dict[str, list]) -> None:
    """Sunucudan inen global ağırlıkları (JSON listesi) modele geri yükler."""
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name not in flat_weights:
                raise KeyError(f"Global modelde eksik katman: {name}")
            arr = np.asarray(flat_weights[name], dtype=np.float32).reshape(param.shape)
            param.copy_(torch.from_numpy(arr).to(param.device))


def privatize_model_update(
    base_params: Dict[str, np.ndarray],
    local_params: Dict[str, np.ndarray],
    clip_norm: float = 1.0,
    noise_multiplier: float = 0.05,
) -> tuple[Dict[str, list], DPReport]:
    """
    DP-FedAvg istemci adımı:
    1) Delta hesapla: dW = W_local - W_base
    2) Global L2 norm kırpma: dW_clipped = dW / max(1, ||dW||_2 / C)
    3) Gauss gürültüsü ekle: N(0, (sigma * C)^2 * I)
    4) Sunucuya gönderilecek gizlilik korumalı ağırlığı oluştur: W_priv = W_base + dW_clipped + noise
    """
    deltas = {k: local_params[k] - base_params[k] for k in base_params}

    sum_sq = sum(float(np.sum(d * d)) for d in deltas.values())
    raw_norm = float(np.sqrt(sum_sq))

    scale = min(1.0, clip_norm / (raw_norm + 1e-8))
    was_clipped = scale < 1.0
    clipped_norm = raw_norm * scale

    noise_std = noise_multiplier * clip_norm
    privatized_payload: Dict[str, list] = {}
    total_params = 0

    for name, base_arr in base_params.items():
        clipped_delta = deltas[name] * scale
        if noise_std > 0.0:
            noise = np.random.normal(loc=0.0, scale=noise_std, size=base_arr.shape)
        else:
            noise = np.zeros_like(base_arr)

        w_priv = base_arr + clipped_delta + noise
        privatized_payload[name] = np.round(w_priv, 6).tolist()
        total_params += base_arr.size

    report = DPReport(
        raw_delta_l2=raw_norm,
        clipped_delta_l2=clipped_norm,
        was_clipped=was_clipped,
        clip_norm=clip_norm,
        noise_multiplier=noise_multiplier,
        num_parameters=total_params,
    )
    return privatized_payload, report
