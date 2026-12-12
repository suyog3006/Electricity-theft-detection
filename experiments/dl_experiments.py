"""Stage 5 deep-learning experiments on the fixed CV folds (GPU).

Phases (each run is a 5-fold CV logged to experiments/results/cv_results.csv; existing runs skipped):
  A  representation   - mask channel, global vs per-customer scaling (H5), imputer, spike capping,
                        time-shuffled control, position-free vs segment head (H6), daily vs weekly
  B  CNN architecture  - depth, kernel size, pooling type
  C  recurrent nets    - LSTM vs GRU, size/depth, weekly vs daily steps
  D  hybrid wide&deep  - sequence branch only / feature branch only / both
  E  autoencoder       - reconstruction-error anomaly score (unsupervised w.r.t. theft labels)
  F  imbalance (DL)    - weighted BCE, focal loss, oversampling on the best supervised model

    python experiments/dl_experiments.py A B C      # run selected phases
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402

from src import data as D, evaluate as E, features as Fe  # noqa: E402
from src.deep_learning import training as TR  # noqa: E402
from src.deep_learning.datasets import RepConfig  # noqa: E402

BASE_ENC = dict(in_ch=2, channels=(32, 64, 128), kernel=7, pool=4, pool_type="max", dropout=0.1,
                head="segments", n_segments=8)
BASE_TRAIN = TR.TrainConfig()
FEATURE_SET_FILE = ROOT / "experiments" / "results" / "selected_features.json"


def done(name: str) -> bool:
    return (E.FOLD_DIR / f"{name}.json").exists()


class Runner:
    def __init__(self):
        self.tr, self.folds = D.load_train()
        self.y = self.tr.y
        self.caches: dict[str, TR.SeqCache] = {}

    def cache(self, rep: RepConfig) -> TR.SeqCache:
        key = f"{rep.impute}|{rep.cap}"
        if key not in self.caches:
            print(f"  preparing sequences ({key})", flush=True)
            self.caches[key] = TR.prepare_sequences(self.tr.X, RepConfig(impute=rep.impute, cap=rep.cap))
        c = self.caches[key]
        return TR.SeqCache(c.V, c.miss, c.edge, rep)

    def run(self, name, arch, model_cfg, rep=RepConfig(), tcfg=BASE_TRAIN, Feng=None, **meta):
        if done(name):
            print(f"[skip] {name}")
            return
        print(f"[run ] {name}", flush=True)
        TR.cv_run_nn(name, arch, model_cfg, rep, tcfg, self.tr.X, self.y, self.folds, Feng=Feng,
                     cache=self.cache(rep), meta={"stage": 5, **meta})

    def run_ae(self, name, model_cfg, rep, tcfg=BASE_TRAIN, **meta):
        if done(name):
            print(f"[skip] {name}")
            return
        print(f"[run ] {name}", flush=True)
        TR.cv_run_ae(name, model_cfg, rep, tcfg, self.tr.X, self.y, self.folds, cache=self.cache(rep),
                     meta={"stage": 5, **meta})

    def features(self):
        F = Fe.cached_features(self.tr)
        cols = json.loads(FEATURE_SET_FILE.read_text())["columns"]
        return F[cols]


def cnn(enc_over=None, **head):
    enc = {**BASE_ENC, **(enc_over or {})}
    return {"enc": enc, **head}


def phase_A(r: Runner):
    r.run("DL_A1_cnn_base", "cnn", cnn(), RepConfig(), features="daily seq: value+mask, linear, global")
    r.run("DL_A2_cnn_nomask", "cnn", cnn({"in_ch": 1}), RepConfig(use_mask=False), features="no mask")
    r.run("DL_A3_cnn_customer_scale", "cnn", cnn(), RepConfig(scale="customer"), features="per-customer scaling")
    r.run("DL_A4_cnn_localmedian", "cnn", cnn(), RepConfig(impute="local_median31"), features="local median imputation")
    r.run("DL_A5_cnn_zerofill", "cnn", cnn(), RepConfig(impute="zero"), features="zero fill (contrast)")
    r.run("DL_A6_cnn_cap_robust", "cnn", cnn(), RepConfig(cap="robust"), features="robust spike cap")
    r.run("DL_A7_cnn_time_shuffled", "cnn", cnn(), RepConfig(shuffle_time=True), features="days permuted (control)")
    r.run("DL_A8_cnn_global_head", "cnn", cnn({"head": "global"}), RepConfig(), features="position-free head")
    r.run("DL_A9_cnn_weekly", "cnn", cnn({"pool": 2}), RepConfig(resolution=7), features="weekly means")
    # added after A5 (zero fill) beat interpolation: a neutral constant fill + mask, no fabricated values
    r.run("DL_A10_cnn_meanfill", "cnn", cnn(), RepConfig(impute="mean"), features="constant (mean) fill + mask")


def phase_B(r: Runner):
    r.run("DL_B1_cnn_shallow", "cnn", cnn({"channels": (32, 64)}), features="2 blocks")
    r.run("DL_B2_cnn_deep", "cnn", cnn({"channels": (32, 64, 128, 128)}), features="4 blocks")
    r.run("DL_B3_cnn_kernel3", "cnn", cnn({"kernel": 3}), features="kernel 3")
    r.run("DL_B4_cnn_kernel15", "cnn", cnn({"kernel": 15}), features="kernel 15")
    r.run("DL_B5_cnn_avgpool", "cnn", cnn({"pool_type": "avg"}), features="average pooling")
    r.run("DL_B6_cnn_wide", "cnn", cnn({"channels": (64, 128, 256)}), features="2x channels")


def phase_C(r: Runner):
    wk = RepConfig(resolution=7)
    r.run("DL_C1_lstm_h64", "rnn", {"cell": "lstm", "hidden": 64}, wk, features="weekly, 1 layer")
    r.run("DL_C2_gru_h64", "rnn", {"cell": "gru", "hidden": 64}, wk, features="weekly, 1 layer")
    r.run("DL_C3_lstm_h128_l2", "rnn", {"cell": "lstm", "hidden": 128, "layers": 2, "dropout": 0.2}, wk,
          features="weekly, 2 layers")
    r.run("DL_C4_gru_h128_l2", "rnn", {"cell": "gru", "hidden": 128, "layers": 2, "dropout": 0.2}, wk,
          features="weekly, 2 layers")
    r.run("DL_C5_gru_h64_bidir", "rnn", {"cell": "gru", "hidden": 64, "bidirectional": True}, wk,
          features="weekly, bidirectional")
    r.run("DL_C6_gru_h64_daily", "rnn", {"cell": "gru", "hidden": 64}, RepConfig(),
          features="daily steps (1035)")
    r.run("DL_C7_lstm_h64_daily", "rnn", {"cell": "lstm", "hidden": 64}, RepConfig(),
          features="daily steps (1035)")


def phase_R(r: Runner):
    """Recurrent nets with a larger training budget (added after C1 stopped at epoch 35-39 of 40 with
    training AP = validation AP ~ 0.33, i.e. still under-fitted). Same folds, same early stopping rule."""
    wk = RepConfig(resolution=7)
    long = TR.TrainConfig(epochs=200, lr=3e-3, patience=20, lr_patience=6)
    r.run("DL_R1_lstm_h64_long", "rnn", {"cell": "lstm", "hidden": 64}, wk, long, features="weekly, long budget")
    r.run("DL_R2_gru_h64_long", "rnn", {"cell": "gru", "hidden": 64}, wk, long, features="weekly, long budget")
    r.run("DL_R3_lstm_h128_l2_long", "rnn", {"cell": "lstm", "hidden": 128, "layers": 2, "dropout": 0.2}, wk, long,
          features="weekly, 2 layers, long budget")
    r.run("DL_R4_gru_h128_l2_long", "rnn", {"cell": "gru", "hidden": 128, "layers": 2, "dropout": 0.2}, wk, long,
          features="weekly, 2 layers, long budget")
    r.run("DL_R5_gru_h64_daily_long", "rnn", {"cell": "gru", "hidden": 64}, RepConfig(), long,
          features="daily steps (1035), long budget")


def phase_D(r: Runner, best: str | None = None):
    """Hybrid ablation. With --best, the CNN branch and input representation are those of that run."""
    F = r.features()
    nf = F.shape[1]
    enc, rep = {**BASE_ENC}, RepConfig()
    if best:
        row = E.load_results().set_index("experiment").loc[best]
        enc, rep = json.loads(row["model_cfg"])["enc"], RepConfig(**json.loads(row["rep"]))
    r.run("DL_D1_hybrid_both", "hybrid", {"enc": enc, "n_features": nf}, rep, Feng=F,
          features=f"CNN + {nf} engineered", base_run=best or "base")
    r.run("DL_D2_hybrid_features_only", "hybrid", {"enc": enc, "n_features": nf, "use_seq": False}, rep, Feng=F,
          features=f"{nf} engineered only (MLP)", base_run=best or "base")
    r.run("DL_D3_hybrid_sequence_only", "hybrid", {"enc": enc, "n_features": nf, "use_feat": False}, rep, Feng=F,
          features="CNN branch only", base_run=best or "base")


def phase_G(r: Runner):
    """Combinations of the best single changes from phases A and B (added after those results)."""
    k3 = cnn({"kernel": 3})
    r.run("DL_G1_cnn_k3_zerofill", "cnn", k3, RepConfig(impute="zero"), features="kernel 3 + zero fill + mask")
    r.run("DL_G2_cnn_k3_meanfill", "cnn", k3, RepConfig(impute="mean"), features="kernel 3 + constant fill + mask")
    r.run("DL_G3_cnn_k3_localmedian", "cnn", k3, RepConfig(impute="local_median31"),
          features="kernel 3 + local-median imputation + mask")


def phase_E(r: Runner):
    r.run_ae("DL_E1_ae_weekly", {"channels": (16, 32, 64)}, RepConfig(resolution=7), features="weekly, normal-only")
    r.run_ae("DL_E2_ae_daily", {"channels": (16, 32, 64)}, RepConfig(), features="daily, normal-only")
    r.run_ae("DL_E3_ae_weekly_custscale", {"channels": (16, 32, 64)}, RepConfig(resolution=7, scale="customer"),
             features="weekly, per-customer scaling")


def phase_F(r: Runner, best: str):
    """Imbalance handling for the best supervised DL model (name of a logged run)."""
    row = E.load_results().set_index("experiment").loc[best]
    arch = row["model"]
    model_cfg = json.loads(row["model_cfg"])
    rep = RepConfig(**json.loads(row["rep"]))
    Feng = r.features() if arch in ("hybrid", "mlp") and model_cfg.get("use_feat", True) else None
    base = json.loads(row["train_cfg"])
    for tag, over in [("wbce", {"loss": "wbce"}), ("wbce_sqrt", {"loss": "wbce", "pos_weight": 3.3}),
                      ("focal", {"loss": "focal", "focal_gamma": 2.0, "focal_alpha": 0.5}),
                      ("oversample", {"oversample": True})]:
        r.run(f"DL_F_{best}_{tag}", arch, model_cfg, rep, TR.TrainConfig(**{**base, **over}), Feng=Feng,
              features=f"imbalance: {tag}", imbalance=tag)


def phase_T(r: Runner, best: str, n_iter: int = 12, seed: int = 7):
    """Random search around the best supervised CNN (architecture + optimisation), same folds.
    The kernel range stays at the short kernels that won phase B (a first search over 5/7/11 left out
    kernel 3 by mistake and was discarded)."""
    row = E.load_results().set_index("experiment").loc[best]
    if row["model"] not in ("cnn", "hybrid"):
        raise ValueError("phase T tunes CNN-based models")
    base_cfg = json.loads(row["model_cfg"])
    rep = RepConfig(**json.loads(row["rep"]))
    base_t = json.loads(row["train_cfg"])
    Feng = r.features() if row["model"] == "hybrid" and base_cfg.get("use_feat", True) else None
    rng = np.random.default_rng(seed)
    space = {"lr": [3e-4, 5e-4, 1e-3, 2e-3], "weight_decay": [1e-5, 1e-4, 1e-3, 1e-2],
             "batch_size": [128, 256, 512], "dropout": [0.0, 0.1, 0.2, 0.3], "head_dropout": [0.2, 0.3, 0.5],
             "kernel": [3, 5], "channels": [(32, 64, 128), (16, 32, 64), (48, 96, 192)],
             "n_segments": [4, 8, 16]}
    for i in range(n_iter):
        pick = {k: v[rng.integers(len(v))] for k, v in space.items()}
        enc = {**base_cfg["enc"], "dropout": pick["dropout"], "kernel": pick["kernel"],
               "channels": tuple(pick["channels"]), "n_segments": pick["n_segments"]}
        cfg = {**base_cfg, "enc": enc, "head_dropout": pick["head_dropout"]}
        tc = TR.TrainConfig(**{**base_t, "lr": pick["lr"], "weight_decay": pick["weight_decay"],
                               "batch_size": pick["batch_size"]})
        r.run(f"DL_T{i:02d}_{best}", row["model"], cfg, rep, tc, Feng=Feng, features="random search",
              tuning=json.dumps({k: (list(v) if isinstance(v, tuple) else v) for k, v in pick.items()}))


def phase_S(r: Runner, runs: list[str], seeds=(43, 44)):
    """Seed check: re-train logged runs with other initialisation/shuffling seeds (same folds), to see
    whether a selected configuration's advantage survives a new random start."""
    R = E.load_results().set_index("experiment")
    for run in runs:
        row = R.loc[run]
        cfg, rep = json.loads(row["model_cfg"]), RepConfig(**json.loads(row["rep"]))
        base_t = json.loads(row["train_cfg"])
        Feng = r.features() if row["model"] == "hybrid" and cfg.get("use_feat", True) else None
        for sd in seeds:
            r.run(f"DL_S_{run}_seed{sd}", row["model"], cfg, rep, TR.TrainConfig(**{**base_t, "seed": sd}),
                  Feng=Feng, features=f"seed check of {run}", seed_of=run)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("phases", nargs="+")
    ap.add_argument("--best", default=None, help="logged run used as the base for phases F and T")
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--runs", nargs="*", default=[], help="logged runs for phase S")
    a = ap.parse_args()
    r = Runner()
    for p in a.phases:
        if p == "F":
            phase_F(r, a.best)
        elif p == "D":
            phase_D(r, a.best)
        elif p == "T":
            phase_T(r, a.best, a.n)
        elif p == "S":
            phase_S(r, a.runs)
        else:
            globals()[f"phase_{p}"](r)
