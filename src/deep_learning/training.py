"""Reproducible PyTorch training and cross-validation for sequence / hybrid models.

Per outer fold:
  1. the sequence scaler (and, for hybrids, the feature transformer) is fitted on the fold's
     training customers only;
  2. a stratified 10% *inner* split of the training customers drives early stopping and
     learning-rate scheduling - the outer validation fold is never used for any decision;
  3. the best inner-validation checkpoint scores the outer validation fold.
"""
from __future__ import annotations

import copy
import json
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split
from torch import nn

from .. import data as D
from ..evaluate import log_result, metric_dict
from .datasets import FeatureTransformer, RepConfig, SequenceTransformer, _fill_neutral, aggregate
from .models import build_model, n_params

ROOT = Path(__file__).resolve().parents[2]
HIST_DIR = ROOT / "experiments" / "results" / "histories"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@dataclass
class TrainConfig:
    epochs: int = 40
    batch_size: int = 256
    lr: float = 1e-3
    weight_decay: float = 1e-4
    loss: str = "bce"                 # bce | wbce | focal
    pos_weight: float | None = None   # wbce: None -> n_neg / n_pos of the training fold
    focal_gamma: float = 2.0
    focal_alpha: float = 0.5          # weight of the positive class in focal loss (0.5 = unweighted)
    oversample: bool = False          # sample positives with replacement to a 50/50 epoch mix
    patience: int = 6
    lr_patience: int = 2
    inner_val_frac: float = 0.1
    amp: bool = True
    grad_clip: float = 1.0
    seed: int = 42

    def to_dict(self) -> dict:
        return asdict(self)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class FocalLoss(nn.Module):
    def __init__(self, gamma: float = 2.0, alpha: float = 0.5):
        super().__init__()
        self.gamma, self.alpha = gamma, alpha

    def forward(self, logits, y):
        bce = nn.functional.binary_cross_entropy_with_logits(logits, y, reduction="none")
        p = torch.sigmoid(logits)
        pt = torch.where(y > 0.5, p, 1 - p)
        at = torch.where(y > 0.5, torch.full_like(p, self.alpha), torch.full_like(p, 1 - self.alpha))
        return (2 * at * (1 - pt) ** self.gamma * bce).mean()


def make_loss(cfg: TrainConfig, y_train: np.ndarray) -> nn.Module:
    if cfg.loss == "bce":
        return nn.BCEWithLogitsLoss()
    if cfg.loss == "wbce":
        pw = cfg.pos_weight or float((y_train == 0).sum() / max((y_train == 1).sum(), 1))
        return nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pw, device=DEVICE))
    if cfg.loss == "focal":
        return FocalLoss(cfg.focal_gamma, cfg.focal_alpha)
    raise ValueError(cfg.loss)


def _to(t: np.ndarray | None):
    return None if t is None else torch.as_tensor(t, device=DEVICE)


@torch.no_grad()
def predict_logits(model: nn.Module, X: np.ndarray, F: np.ndarray | None = None, batch: int = 1024) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(X), batch):
        xb = torch.as_tensor(X[i:i + batch], device=DEVICE)
        fb = None if F is None else torch.as_tensor(F[i:i + batch], device=DEVICE)
        with torch.autocast(DEVICE.type, enabled=DEVICE.type == "cuda"):
            out.append(model(xb, fb).float().cpu().numpy())
    return np.concatenate(out)


def predict_proba(model, X, F=None, batch: int = 1024) -> np.ndarray:
    return 1 / (1 + np.exp(-predict_logits(model, X, F, batch)))


def train_classifier(model: nn.Module, Xtr, Ftr, ytr, Xin, Fin, yin, cfg: TrainConfig):
    """Train with early stopping on inner-validation AP. Returns (model, history, best_epoch)."""
    model.to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=cfg.lr_patience)
    loss_fn = make_loss(cfg, ytr)
    scaler = torch.amp.GradScaler(enabled=cfg.amp and DEVICE.type == "cuda")
    Xt, Ft, yt = _to(Xtr), _to(Ftr), torch.as_tensor(ytr, dtype=torch.float32, device=DEVICE)
    n = len(ytr)
    n_pos, n_neg = int((ytr == 1).sum()), int((ytr == 0).sum())
    w = torch.where(yt > 0.5, float(n_neg / n_pos) if n_pos and n_neg else 1.0, 1.0)
    gen = torch.Generator(device=DEVICE).manual_seed(cfg.seed)
    hist, best, best_state, best_epoch, bad = [], -1.0, None, 0, 0
    for epoch in range(cfg.epochs):
        model.train()
        idx = (torch.multinomial(w, n, replacement=True, generator=gen) if cfg.oversample
               else torch.randperm(n, device=DEVICE, generator=gen))
        tot, t0 = 0.0, time.perf_counter()
        for i in range(0, n, cfg.batch_size):
            b = idx[i:i + cfg.batch_size]
            if len(b) < 2:
                continue
            opt.zero_grad(set_to_none=True)
            with torch.autocast(DEVICE.type, enabled=cfg.amp and DEVICE.type == "cuda"):
                logits = model(Xt[b], None if Ft is None else Ft[b])
            loss = loss_fn(logits.float(), yt[b])
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            scaler.step(opt)
            scaler.update()
            tot += loss.item() * len(b)
        lin = predict_logits(model, Xin, Fin)
        with torch.no_grad():
            in_loss = float(nn.functional.binary_cross_entropy_with_logits(
                torch.as_tensor(lin), torch.as_tensor(yin, dtype=torch.float32)))
        in_ap = float(average_precision_score(yin, lin))
        hist.append({"epoch": epoch, "train_loss": tot / n, "inner_loss": in_loss, "inner_AP": in_ap,
                     "lr": opt.param_groups[0]["lr"], "sec": time.perf_counter() - t0})
        sched.step(in_ap)
        if in_ap > best + 1e-4:
            best, best_epoch, bad = in_ap, epoch, 0
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
        else:
            bad += 1
            if bad >= cfg.patience:
                break
    model.load_state_dict(best_state)
    return model, hist, best_epoch


@dataclass
class SeqCache:
    """Imputed log-scale sequences for a set of customers (row-wise, no learned parameters)."""
    V: np.ndarray
    miss: np.ndarray
    edge: np.ndarray
    rep: RepConfig = field(default_factory=RepConfig)


def prepare_sequences(X: np.ndarray, rep: RepConfig) -> SeqCache:
    from .. import preprocessing as P
    t = SequenceTransformer(rep)
    Z = t._log(X)
    miss = np.isnan(Z)
    lead, trail = P.edge_missing_mask(Z)
    V = np.where(miss, 0.0, Z) if rep.impute in ("zero", "mean") else P.IMPUTERS[rep.impute](Z)
    return SeqCache(V.astype(np.float32), miss, lead | trail, rep)


def finish_sequences(cache: SeqCache, rows: np.ndarray, mean: float, std: float, seed: int = 0) -> np.ndarray:
    """Scale + stack channels for ``rows`` of a prepared cache (mirrors SequenceTransformer.transform)."""
    rep = cache.rep
    V = cache.V[rows].astype(np.float64)
    miss, edge = cache.miss[rows], cache.edge[rows]
    if rep.scale == "global":
        V = (V - mean) / std
    else:
        Vobs = np.where(miss, np.nan, V)
        with np.errstate(all="ignore"):
            mu = np.nan_to_num(np.nanmean(Vobs, 1, keepdims=True))
            sd = np.nanstd(Vobs, 1, keepdims=True)
        V = (V - mu) / np.where(np.nan_to_num(sd) > 0, sd, 1.0)
    _fill_neutral(V, miss, edge, rep.impute)
    chans = [V] + ([miss.astype(np.float64)] if rep.use_mask else [])
    A = np.stack(chans, axis=1).astype(np.float32)
    if rep.shuffle_time:
        rng = np.random.default_rng(seed)
        for i in range(len(A)):
            A[i] = A[i][:, rng.permutation(A.shape[2])]
    if rep.resolution > 1:
        A = aggregate(A, rep.resolution)
    return A


def fit_scaler_stats(cache: SeqCache, rows: np.ndarray) -> tuple[float, float]:
    obs_vals = cache.V[rows][~cache.miss[rows]].astype(np.float64)
    return float(obs_vals.mean()), float(obs_vals.std() or 1.0)


def cv_run_nn(name: str, arch: str, model_cfg: dict, rep: RepConfig, tcfg: TrainConfig,
              X: np.ndarray, y: np.ndarray, folds: np.ndarray, Feng=None, meta: dict | None = None,
              cache: SeqCache | None = None, log: bool = True, verbose: bool = True) -> dict:
    """Cross-validate a neural classifier on the fixed folds; logs like ``train.cv_run``."""
    cache = cache or prepare_sequences(X, rep)
    oof = np.full(len(y), np.nan)
    rows, hists = [], []
    for k, (tr_idx, va_idx) in enumerate(D.iter_folds(folds)):
        set_seed(tcfg.seed + k)
        mean, std = fit_scaler_stats(cache, tr_idx)
        A_tr = finish_sequences(cache, tr_idx, mean, std, seed=k)
        A_va = finish_sequences(cache, va_idx, mean, std, seed=1000 + k)
        F_tr = F_va = None
        if Feng is not None:
            ft = FeatureTransformer().fit(Feng.iloc[tr_idx])
            F_tr, F_va = ft.transform(Feng.iloc[tr_idx]), ft.transform(Feng.iloc[va_idx])
        fit_i, in_i = train_test_split(np.arange(len(tr_idx)), test_size=tcfg.inner_val_frac,
                                       stratify=y[tr_idx], random_state=tcfg.seed + k)
        cfg = dict(model_cfg)
        model = build_model(arch, cfg)
        t0 = time.perf_counter()
        model, hist, best_epoch = train_classifier(
            model, A_tr[fit_i], None if F_tr is None else F_tr[fit_i], y[tr_idx][fit_i],
            A_tr[in_i], None if F_tr is None else F_tr[in_i], y[tr_idx][in_i], tcfg)
        fit_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        p = predict_proba(model, A_va, F_va)
        pred_s = time.perf_counter() - t0
        oof[va_idx] = p
        m = metric_dict(y[va_idx], p)
        m["train_AP"] = metric_dict(y[tr_idx][fit_i], predict_proba(
            model, A_tr[fit_i], None if F_tr is None else F_tr[fit_i]))["AP"]
        m.update(fold=k, fit_s=fit_s, pred_s=pred_s, pred_ms_per_1k=1e6 * pred_s / len(va_idx),
                 best_epoch=best_epoch, epochs_run=len(hist))
        rows.append(m)
        hists.append(hist)
        if verbose:
            print(f"  fold {k}: AP={m['AP']:.4f} train_AP={m['train_AP']:.4f} best_epoch={best_epoch} "
                  f"fit={fit_s:.0f}s", flush=True)
        del model
        torch.cuda.empty_cache()
    meta = {"model": arch, "n_params": n_params(build_model(arch, dict(model_cfg))),
            "rep": json.dumps(rep.to_dict()), "train_cfg": json.dumps(tcfg.to_dict()),
            "model_cfg": json.dumps(model_cfg), **(meta or {})}
    row = log_result(name, rows, meta, oof) if log else {"experiment": name}
    if log:
        HIST_DIR.mkdir(parents=True, exist_ok=True)
        (HIST_DIR / f"{name}.json").write_text(json.dumps(hists))
    if verbose:
        ap = np.array([r["AP"] for r in rows])
        print(f"{name}: AP {ap.mean():.4f} ± {ap.std(ddof=1):.4f}", flush=True)
    return {"row": row, "folds": rows, "oof": oof, "hist": hists}


# ----------------------------------------------------------------------------- autoencoder
def train_autoencoder(model: nn.Module, Xtr: np.ndarray, Xin: np.ndarray, cfg: TrainConfig):
    """Masked reconstruction (value channel, observed steps only) with early stopping on inner loss."""
    model.to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    Xt = _to(Xtr)
    gen = torch.Generator(device=DEVICE).manual_seed(cfg.seed)
    hist, best, best_state, bad = [], np.inf, None, 0
    for epoch in range(cfg.epochs):
        model.train()
        idx = torch.randperm(len(Xt), device=DEVICE, generator=gen)
        tot = 0.0
        for i in range(0, len(Xt), cfg.batch_size):
            xb = Xt[idx[i:i + cfg.batch_size]]
            opt.zero_grad(set_to_none=True)
            r = model(xb)
            obs = 1 - xb[:, 1] if xb.shape[1] > 1 else torch.ones_like(r)
            loss = (((r - xb[:, 0]) ** 2) * obs).sum() / obs.sum().clamp_min(1)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()
            tot += loss.item() * len(xb)
        in_err = reconstruction_error(model, Xin).mean()
        hist.append({"epoch": epoch, "train_loss": tot / len(Xt), "inner_loss": float(in_err)})
        if in_err < best - 1e-5:
            best, bad = in_err, 0
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
        else:
            bad += 1
            if bad >= cfg.patience:
                break
    model.load_state_dict(best_state)
    return model, hist


@torch.no_grad()
def reconstruction_error(model: nn.Module, X: np.ndarray, batch: int = 1024) -> np.ndarray:
    """Mean squared reconstruction error over observed steps, per customer."""
    model.eval()
    out = []
    for i in range(0, len(X), batch):
        xb = torch.as_tensor(X[i:i + batch], device=DEVICE)
        r = model(xb)
        obs = 1 - xb[:, 1] if xb.shape[1] > 1 else torch.ones_like(r)
        e = (((r - xb[:, 0]) ** 2) * obs).sum(1) / obs.sum(1).clamp_min(1)
        out.append(e.cpu().numpy())
    return np.concatenate(out)


def cv_run_ae(name: str, model_cfg: dict, rep: RepConfig, tcfg: TrainConfig, X, y, folds,
              meta: dict | None = None, cache: SeqCache | None = None, verbose: bool = True) -> dict:
    """Autoencoder trained on *normal* training-fold customers; anomaly score = reconstruction error."""
    cache = cache or prepare_sequences(X, rep)
    oof = np.full(len(y), np.nan)
    rows, hists = [], []
    for k, (tr_idx, va_idx) in enumerate(D.iter_folds(folds)):
        set_seed(tcfg.seed + k)
        mean, std = fit_scaler_stats(cache, tr_idx)
        normal = tr_idx[y[tr_idx] == 0]
        A_n = finish_sequences(cache, normal, mean, std)
        A_va = finish_sequences(cache, va_idx, mean, std)
        fit_i, in_i = train_test_split(np.arange(len(normal)), test_size=tcfg.inner_val_frac,
                                       random_state=tcfg.seed + k)
        model = build_model("ae", {**model_cfg, "in_ch": A_n.shape[1]})
        t0 = time.perf_counter()
        model, hist = train_autoencoder(model, A_n[fit_i], A_n[in_i], tcfg)
        fit_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        s = reconstruction_error(model, A_va)
        pred_s = time.perf_counter() - t0
        oof[va_idx] = s
        m = metric_dict(y[va_idx], s)
        A_tr = finish_sequences(cache, tr_idx, mean, std)
        m["train_AP"] = metric_dict(y[tr_idx], reconstruction_error(model, A_tr))["AP"]
        m.update(fold=k, fit_s=fit_s, pred_s=pred_s, pred_ms_per_1k=1e6 * pred_s / len(va_idx),
                 epochs_run=len(hist))
        rows.append(m)
        hists.append(hist)
        if verbose:
            print(f"  fold {k}: AP={m['AP']:.4f} fit={fit_s:.0f}s", flush=True)
    meta = {"model": "ae", "n_params": n_params(build_model("ae", {**model_cfg, "in_ch": 2 if rep.use_mask else 1})),
            "rep": json.dumps(rep.to_dict()), "train_cfg": json.dumps(tcfg.to_dict()),
            "model_cfg": json.dumps(model_cfg), **(meta or {})}
    row = log_result(name, rows, meta, oof)
    HIST_DIR.mkdir(parents=True, exist_ok=True)
    (HIST_DIR / f"{name}.json").write_text(json.dumps(hists))
    if verbose:
        ap = np.array([r["AP"] for r in rows])
        print(f"{name}: AP {ap.mean():.4f} ± {ap.std(ddof=1):.4f}", flush=True)
    return {"row": row, "folds": rows, "oof": oof}
