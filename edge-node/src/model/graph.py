import numpy as np
import torch
from perception.mediapipe_extractor import UPPER_BODY_EDGES, UPPER_BODY_INDICES

NUM_JOINTS = len(UPPER_BODY_INDICES)  # 13 eklem


def build_normalized_adjacency() -> torch.Tensor:
    """
    Makaledeki Denklem: A_hat = D_tilde^(-1/2) * (A + I) * D_tilde^(-1/2)
    Şekil: (13, 13) float32 PyTorch tensörü.
    """
    adj = np.zeros((NUM_JOINTS, NUM_JOINTS), dtype=np.float32)

    # İskelet kemik bağlantıları (yönsüz graf)
    for i, j in UPPER_BODY_EDGES:
        adj[i, j] = 1.0
        adj[j, i] = 1.0

    # Öz-döngü (self-loop): A_tilde = A + I
    a_tilde = adj + np.eye(NUM_JOINTS, dtype=np.float32)

    # Derece matrisi: D_tilde^(-1/2)
    degree = np.sum(a_tilde, axis=1)
    d_inv_sqrt = np.diag(1.0 / np.sqrt(np.maximum(degree, 1e-6)))

    a_hat = d_inv_sqrt @ a_tilde @ d_inv_sqrt
    return torch.tensor(a_hat, dtype=torch.float32)
