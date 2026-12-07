"""Train the FINAL A, B and C models on all available clips and save them for the demo pipeline.

This is NOT an evaluation. The 5-fold results (83% / 85% / 13-15%) came from models that never saw the test
speakers. The models saved here have seen every speaker, so they have no held-out accuracy of their own;
the 5-fold numbers are the honest estimate of how they behave on a new speaker.

  A      : mean+std pooling of frozen-encoder features -> StandardScaler -> LinearSVC (C fixed, default 0.01)
  B      : frozen-encoder features -> BiGRU head, 3 seeds (averaged at prediction time)
  C-TCN  : lip-landmark features (170-d) -> small TCN, 3 seeds (averaged)
  C-SVM  : pooled landmark mean+std -> LinearSVC (saved too, optional at demo time)

B and C-TCN need a validation speaker for early stopping (as in the cross-validation). One speaker
(--val_speaker) is therefore held out for B and C-TCN only; A and C-SVM use every clip.

Usage (Windows, from the code folder):
  python train_final.py --root "<export folder>" --feats feats\\feats_autoavsr_3291h_encoder --out models
"""
import argparse
import datetime
import json
import os

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

import ramz_common as rc
from arch_ab import BiGRUHead, pool
from arch_c import TCN, pooled


def _s(v):
    return "" if v is None or (isinstance(v, float) and np.isnan(v)) else str(v)


def load_labels(root):
    """class_id -> phrase info, from phrases.csv (P01 -> class 0, ..., P30 -> class 29, as in controls_a.py)."""
    ph = pd.read_csv(os.path.join(root, "phrases.csv"))
    out = {}
    for _, r in ph.iterrows():
        pid = _s(r.get("id"))
        if pid.startswith("P") and pid[1:].isdigit():
            out[int(pid[1:]) - 1] = dict(id=pid, roman=_s(r.get("roman")), urdu=_s(r.get("urdu")),
                                         english=_s(r.get("english")))
    return out


def train_seq(make_model, X, y, Xv, yv, seeds, device, epochs, noise, tag):
    states = []
    for s in seeds:
        m = rc.train_seq_model(make_model(), X, y, Xv, yv, s, device, max_epochs=epochs, noise=noise,
                               log=lambda t: None)
        p, _ = rc.predict_seq(m, Xv, device) if len(Xv) else (np.array([]), None)
        acc = f"{(p == yv).mean():.3f}" if len(Xv) else "n/a"
        print(f"  {tag} seed {s}: validation-speaker accuracy {acc}  (one speaker: only a sanity check)")
        states.append({k: v.cpu() for k, v in m.state_dict().items()})
    return states


def main(a):
    df = rc.load_index(a.root)
    labels = load_labels(a.root)
    y = df.class_id.values.astype(int)
    missing = sorted(set(y) - set(labels))
    assert not missing, f"classes without a phrase name in phrases.csv: {missing}"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(a.out, exist_ok=True)

    feats = [np.load(os.path.join(a.feats, f"{c}.npy")).astype(np.float32) for c in df.clip_id]
    lmks = [np.load(os.path.join(a.root, "landmarks", f"{c}.npy")).astype(np.float32) for c in df.clip_id]
    print(f"{len(df)} clips, {df.speaker_id.nunique()} speakers, {len(set(y))} phrases; device {device}")

    # validation speaker for early stopping of B and C-TCN
    spk = sorted(df.speaker_id.unique())
    assert a.val_speaker in spk, f"--val_speaker must be one of {spk}"
    is_val = ((df.speaker_id == a.val_speaker) & df.scored).values
    tr, va = np.where(~is_val)[0], np.where(is_val)[0]
    print(f"early-stopping speaker {a.val_speaker}: {len(va)} clips held out for B and C-TCN only")

    # ---------------- A (all clips)
    P = np.stack([pool(f, "meanstd") for f in feats])
    A = make_pipeline(StandardScaler(), LinearSVC(C=a.C, max_iter=50000)).fit(P, y)
    print(f"A   : trained on {len(y)} clips, C={a.C}; accuracy on its own training clips {A.score(P, y):.3f}")
    joblib.dump(A, os.path.join(a.out, "A.joblib"))

    # ---------------- B (BiGRU head, 3 seeds)
    mu, sd = rc.standardise_stats([feats[i] for i in tr])
    X = [(feats[i] - mu) / sd for i in tr]
    Xv = [(feats[i] - mu) / sd for i in va]
    in_dim = feats[0].shape[1]
    states = train_seq(lambda: BiGRUHead(in_dim), X, y[tr], Xv, y[va], a.seeds, device, a.epochs, 0.1, "B  ")
    torch.save(dict(in_dim=in_dim, mu=torch.from_numpy(mu), sd=torch.from_numpy(sd), states=states),
               os.path.join(a.out, "B.pt"))

    # ---------------- C-TCN (3 seeds)
    mu_c, sd_c = rc.standardise_stats([lmks[i] for i in tr])
    Xc = [(lmks[i] - mu_c) / sd_c for i in tr]
    Xcv = [(lmks[i] - mu_c) / sd_c for i in va]
    lm_dim = lmks[0].shape[1]
    states_c = train_seq(lambda: TCN(lm_dim), Xc, y[tr], Xcv, y[va], a.seeds, device, a.epochs, 0.05, "C-TCN")
    torch.save(dict(in_dim=lm_dim, mu=torch.from_numpy(mu_c), sd=torch.from_numpy(sd_c), states=states_c),
               os.path.join(a.out, "C_tcn.pt"))

    # ---------------- C-SVM (all clips, same recipe as arch_c.py)
    mu_a, sd_a = rc.standardise_stats(lmks)
    Pc = pooled([(l - mu_a) / sd_a for l in lmks])
    Csvm = make_pipeline(StandardScaler(), LinearSVC(C=a.c_svm_C, max_iter=50000)).fit(Pc, y)
    print(f"C-SVM: trained on {len(y)} clips; accuracy on its own training clips {Csvm.score(Pc, y):.3f}")
    joblib.dump(dict(model=Csvm, mu=mu_a, sd=sd_a), os.path.join(a.out, "C_svm.joblib"))

    json.dump({str(k): v for k, v in labels.items()}, open(os.path.join(a.out, "labels.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    json.dump(dict(created=datetime.datetime.now().isoformat(timespec="seconds"),
                   encoder_features=os.path.basename(os.path.normpath(a.feats)),
                   feature_dim=in_dim, landmark_dim=lm_dim, n_clips=int(len(df)),
                   speakers=spk, early_stopping_speaker=a.val_speaker, seeds=a.seeds,
                   A_C=a.C, c_svm_C=a.c_svm_C, n_classes=len(labels),
                   note="Trained on all speakers; no held-out accuracy. Use the 5-fold results as the estimate."),
              open(os.path.join(a.out, "meta.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(f"\nsaved to {a.out}:", ", ".join(sorted(os.listdir(a.out))))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="export folder (index.csv, phrases.csv, landmarks/)")
    ap.add_argument("--feats", required=True, help="cached encoder features folder from extract_features.py")
    ap.add_argument("--out", default="models")
    ap.add_argument("--val_speaker", default="S11", help="speaker held out for early stopping of B and C-TCN")
    ap.add_argument("--C", type=float, default=0.01, help="SVM regularisation for A")
    ap.add_argument("--c_svm_C", type=float, default=0.01)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=150)
    main(ap.parse_args())
