"""PyTorch architectures. Each model returns one logit per customer.

Every architecture is built from a plain dict config so it can be saved as JSON next to its
weights and rebuilt exactly (``build_model``).
"""
from __future__ import annotations

import torch
from torch import nn


class ConvBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, k: int, pool: int, pool_type: str, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(c_in, c_out, k, padding=k // 2), nn.BatchNorm1d(c_out), nn.ReLU(),
            nn.Conv1d(c_out, c_out, k, padding=k // 2), nn.BatchNorm1d(c_out), nn.ReLU(),
            (nn.MaxPool1d(pool) if pool_type == "max" else nn.AvgPool1d(pool)) if pool > 1 else nn.Identity(),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class CNNEncoder(nn.Module):
    """Stack of conv blocks; head 'global' = concat(avg, max) over time (position-free),
    head 'segments' = adaptive average pooling to ``n_segments`` positions, flattened
    (keeps coarse *when* information, e.g. early vs late level)."""

    def __init__(self, in_ch: int = 2, channels=(32, 64, 128), kernel: int = 7, pool: int = 4,
                 pool_type: str = "max", dropout: float = 0.1, head: str = "segments", n_segments: int = 8):
        super().__init__()
        blocks, c = [], in_ch
        for ch in channels:
            blocks.append(ConvBlock(c, ch, kernel, pool, pool_type, dropout))
            c = ch
        self.blocks = nn.Sequential(*blocks)
        self.head = head
        self.seg = nn.AdaptiveAvgPool1d(n_segments) if head == "segments" else None
        self.out_dim = c * (n_segments if head == "segments" else 2)

    def forward(self, x):
        h = self.blocks(x)
        if self.head == "segments":
            return self.seg(h).flatten(1)
        return torch.cat([h.mean(-1), h.amax(-1)], dim=1)


class MLP(nn.Module):
    def __init__(self, d_in: int, hidden=(128, 64), dropout: float = 0.2, d_out: int | None = 1):
        super().__init__()
        layers, d = [], d_in
        for h in hidden:
            layers += [nn.Linear(d, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(dropout)]
            d = h
        if d_out is not None:
            layers.append(nn.Linear(d, d_out))
        self.net = nn.Sequential(*layers)
        self.out_dim = d if d_out is None else d_out

    def forward(self, x):
        return self.net(x)


class CNNClassifier(nn.Module):
    def __init__(self, enc: dict, head_hidden=(64,), head_dropout: float = 0.3):
        super().__init__()
        self.encoder = CNNEncoder(**enc)
        self.head = MLP(self.encoder.out_dim, head_hidden, head_dropout)

    def forward(self, x, f=None):
        return self.head(self.encoder(x)).squeeze(-1)


class RNNClassifier(nn.Module):
    """LSTM or GRU over time steps; summary = concat(last hidden state, mean of outputs)."""

    def __init__(self, cell: str = "gru", in_ch: int = 2, hidden: int = 64, layers: int = 1,
                 dropout: float = 0.1, bidirectional: bool = False, head_hidden=(64,), head_dropout: float = 0.3):
        super().__init__()
        rnn = nn.LSTM if cell == "lstm" else nn.GRU
        self.rnn = rnn(in_ch, hidden, num_layers=layers, batch_first=True,
                       dropout=dropout if layers > 1 else 0.0, bidirectional=bidirectional)
        d = hidden * (2 if bidirectional else 1)
        self.head = MLP(2 * d, head_hidden, head_dropout)

    def forward(self, x, f=None):
        out, _ = self.rnn(x.transpose(1, 2))            # (B, T, d)
        summary = torch.cat([out[:, -1], out.mean(1)], dim=1)
        return self.head(summary).squeeze(-1)


class FeatureMLP(nn.Module):
    """The 'wide' branch alone: engineered features → MLP."""

    def __init__(self, n_features: int, hidden=(128, 64), dropout: float = 0.2):
        super().__init__()
        self.net = MLP(n_features, hidden, dropout)

    def forward(self, x, f):
        return self.net(f).squeeze(-1)


class HybridWideDeep(nn.Module):
    """CNN branch on raw sequences + dense branch on engineered features, fused before the head.

    ``use_seq`` / ``use_feat`` switch branches off for the ablation without changing anything else.
    """

    def __init__(self, enc: dict, n_features: int, feat_hidden=(128, 64), feat_dropout: float = 0.2,
                 head_hidden=(64,), head_dropout: float = 0.3, use_seq: bool = True, use_feat: bool = True):
        super().__init__()
        self.use_seq, self.use_feat = use_seq, use_feat
        d = 0
        if use_seq:
            self.encoder = CNNEncoder(**enc)
            d += self.encoder.out_dim
        if use_feat:
            self.feat = MLP(n_features, feat_hidden, feat_dropout, d_out=None)
            d += self.feat.out_dim
        self.head = MLP(d, head_hidden, head_dropout)

    def forward(self, x, f):
        parts = []
        if self.use_seq:
            parts.append(self.encoder(x))
        if self.use_feat:
            parts.append(self.feat(f))
        return self.head(torch.cat(parts, dim=1)).squeeze(-1)


class ConvAutoencoder(nn.Module):
    """1-D convolutional autoencoder over (value, mask) sequences; reconstructs the value channel."""

    def __init__(self, in_ch: int = 2, channels=(16, 32, 64), kernel: int = 7, length: int = 148):
        super().__init__()
        enc, c = [], in_ch
        for ch in channels:
            enc += [nn.Conv1d(c, ch, kernel, stride=2, padding=kernel // 2), nn.BatchNorm1d(ch), nn.ReLU()]
            c = ch
        self.encoder = nn.Sequential(*enc)
        dec = []
        for ch in list(channels[::-1][1:]) + [16]:
            dec += [nn.ConvTranspose1d(c, ch, kernel, stride=2, padding=kernel // 2, output_padding=1),
                    nn.BatchNorm1d(ch), nn.ReLU()]
            c = ch
        dec.append(nn.Conv1d(c, 1, 3, padding=1))
        self.decoder = nn.Sequential(*dec)
        self.length = length

    def forward(self, x, f=None):
        z = self.encoder(x)
        r = self.decoder(z)
        return r[:, 0, : x.shape[-1]]


ARCHS = {"cnn": CNNClassifier, "rnn": RNNClassifier, "mlp": FeatureMLP, "hybrid": HybridWideDeep,
         "ae": ConvAutoencoder}


def build_model(arch: str, cfg: dict) -> nn.Module:
    return ARCHS[arch](**cfg)


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
