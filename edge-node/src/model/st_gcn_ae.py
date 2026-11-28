import torch
import torch.nn as nn


class GraphConvLayer(nn.Module):
    """Uzaysal Graf Evrişim Katmanı: H^(l+1) = A_hat * H^(l) * W^(l)"""

    def __init__(self, in_features: int, out_features: int, a_hat: torch.Tensor):
        super().__init__()
        self.register_buffer("a_hat", a_hat)
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, J, C_in)
        support = self.linear(x)
        return torch.einsum("ij,btjc->btic", self.a_hat, support)


class STGCNBlock(nn.Module):
    """Uzaysal Graf Evrişimi + Zamansal 1D Evrişim Bloğu"""

    def __init__(self, in_channels: int, out_channels: int, a_hat: torch.Tensor, kernel_size: int = 3):
        super().__init__()
        self.gcn = GraphConvLayer(in_channels, out_channels, a_hat)
        self.tcn = nn.Conv1d(
            in_channels=out_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
        )
        self.act = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 1. Uzaysal aşama: (B, T, J, C_out)
        h = self.act(self.gcn(x))

        # 2. Zamansal aşama: Her eklem için zaman ekseninde Conv1d
        b, t, j, c = h.shape
        h_t = h.permute(0, 2, 3, 1).contiguous().view(b * j, c, t)
        h_t = self.tcn(h_t)
        h = h_t.view(b, j, c, t).permute(0, 3, 1, 2).contiguous()
        return self.act(h)


class STGCNAutoencoder(nn.Module):
    """
    Hafif Denetimsiz ST-GCN Otokodlayıcı.
    Girdi: (B, T, 13, 5) -> [norm_x, norm_y, norm_z, vx, vy]
    Çıktı: (B, T, 13, 5) -> yeniden yapılandırılmış hareket penceresi
    """

    def __init__(self, a_hat: torch.Tensor, in_channels: int = 5, hidden_dim: int = 32, latent_dim: int = 12):
        super().__init__()
        # Encoder: hareketi düşük boyutlu gizli uzaya sıkıştırır
        self.enc1 = STGCNBlock(in_channels, hidden_dim, a_hat)
        self.enc2 = STGCNBlock(hidden_dim, latent_dim, a_hat)

        # Decoder: sıkıştırılmış temsilden normal hareketi geri üretir
        self.dec1 = STGCNBlock(latent_dim, hidden_dim, a_hat)
        self.dec_out = GraphConvLayer(hidden_dim, in_channels, a_hat)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.enc2(self.enc1(x))
        h = self.dec1(z)
        return self.dec_out(h)


def compute_combined_error(
    window_batch: torch.Tensor,
    recon_batch: torch.Tensor,
    pos_weight: float = 0.5,
) -> torch.Tensor:
    """
    Makaledeki birleşik skor: S(X) = lambda * E_position + (1 - lambda) * E_motion
    window_batch: (B, T, J, 6) -> ilk 5 kanal özellik, 6. kanal visibility
    recon_batch:  (B, T, J, 5)
    Döndürür: Her örnek için skaler anomali skoru -> şekil (B,)
    """
    target = window_batch[..., :5]
    vis = window_batch[..., 5:6].clamp(min=0.0, max=1.0)

    sq_err = (target - recon_batch) ** 2

    # Konum hatası (nx, ny, nz)
    vis_sum = vis.sum(dim=(1, 2, 3)).clamp(min=1e-6)
    e_pos = (sq_err[..., :3] * vis).sum(dim=(1, 2, 3)) / (vis_sum * 3.0)

    # Hareket / hız hatası (vx, vy)
    e_mot = (sq_err[..., 3:5] * vis).sum(dim=(1, 2, 3)) / (vis_sum * 2.0)

    return pos_weight * e_pos + (1.0 - pos_weight) * e_mot
