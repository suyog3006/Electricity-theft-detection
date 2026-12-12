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


def phase_D(r: Runner):
    F = r.features()
    nf = F.shape[1]
    enc = {**BASE_ENC}
    r.run("DL_D1_hybrid_both", "hybrid", {"enc": enc, "n_features": nf}, Feng=F, features=f"CNN + {nf} engineered")
    r.run("DL_D2_hybrid_features_only", "hybrid", {"enc": enc, "n_features": nf, "use_seq": False}, Feng=F,
          features=f"{nf} engineered only (MLP)")
    r.run("DL_D3_hybrid_sequence_only", "hybrid", {"enc": enc, "n_features": nf, "use_feat": False}, Feng=F,
          features="CNN branch only")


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


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("phases", nargs="+")
    ap.add_argument("--best", default=None, help="logged run used as the base for phase F")
    a = ap.parse_args()
    r = Runner()
    for p in a.phases:
        if p == "F":
            phase_F(r, a.best)
        else:
            globals()[f"phase_{p}"](r)
