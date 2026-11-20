"""Sanity controls for architecture A. Run after extract_features.py. Uses the SAME speaker-disjoint folds as
arch_ab.py, but a fixed SVM setting (no validation tuning) so the numbers are directly comparable.

  1. real labels                       -> should be close to the arch_ab.py result
  2. shuffled TRAINING labels (x5)     -> must be near chance (3.3%); if not, something leaks
  3. clip duration only                -> how much of the result a "phrase length" shortcut could explain
  4. near-duplicate clips across speakers (pooled features almost identical)  -> should be 0
  5. most confused phrase pairs and weakest phrases

Usage:
  python controls_a.py --root "<export folder>" --feats feats\\feats_autoavsr_3291h_encoder
"""
import argparse
import os
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

import ramz_common as rc
from arch_ab import pool


def svm(C):
    return make_pipeline(StandardScaler(), LinearSVC(C=C, max_iter=50000))


def cv_predict(make_model, X, y, df, shuffle_seed=None):
    """Return (row indices, predictions) over all test clips of the 5 folds."""
    rows, preds = [], []
    for k in range(5):
        tr, va, te = rc.fold_indices(df, k)
        ytr = y[tr].copy()
        if shuffle_seed is not None:
            np.random.default_rng(shuffle_seed + k).shuffle(ytr)
        m = make_model().fit(X[tr], ytr)
        rows.append(te)
        preds.append(m.predict(X[te]))
    return np.concatenate(rows), np.concatenate(preds)


def main(a):
    df = rc.load_index(a.root)
    feats = [np.load(os.path.join(a.feats, f"{c}.npy")).astype(np.float32) for c in df.clip_id]
    y = df.class_id.values
    P = np.stack([pool(f, "meanstd") for f in feats])
    dur = np.array([[len(f)] for f in feats], dtype=np.float32)

    names = {}
    pp = os.path.join(a.root, "phrases.csv")
    if os.path.exists(pp):
        ph = pd.read_csv(pp)
        names = {int(i.replace("P", "")) - 1: f"{i} {r}" for i, r in zip(ph["id"], ph["roman"])
                 if isinstance(i, str) and i.startswith("P") and i[1:].isdigit()}
    nm = lambda c: names.get(int(c), f"class {int(c)}")

    print("chance = %.3f\n" % (1 / rc.N_CLASSES))
    rows, pred = cv_predict(lambda: svm(a.C), P, y, df)
    print("1. real labels, fixed C=%g: accuracy %.3f (%d clips)" % (a.C, (pred == y[rows]).mean(), len(rows)))

    sh = []
    for s in range(5):
        r, p = cv_predict(lambda: svm(a.C), P, y, df, shuffle_seed=100 * s)
        sh.append((p == y[r]).mean())
    print("2. shuffled training labels, 5 repeats: accuracy %.3f +/- %.3f   (must be near chance)" %
          (np.mean(sh), np.std(sh)))

    r, p = cv_predict(lambda: make_pipeline(StandardScaler(), KNeighborsClassifier(5)), dur, y, df)
    print("3. clip duration only (kNN on number of frames): accuracy %.3f" % (p == y[r]).mean())

    # 4. near-duplicates between clips of DIFFERENT speakers (correlation of pooled features)
    Z = (P - P.mean(0)) / (P.std(0) + 1e-6)
    Z = Z / np.linalg.norm(Z, axis=1, keepdims=True)
    S = Z @ Z.T
    spk = df.speaker_id.to_numpy(dtype=object)
    S[spk[:, None] == spk[None, :]] = -1
    iu = np.triu_indices(len(df), 1)
    print("4. cross-speaker clip pairs with feature correlation > 0.99: %d   (max %.3f)" %
          ((S[iu] > 0.99).sum(), S[iu].max()))

    # 5. confusions and weak classes
    conf = Counter((int(y[i]), int(p_)) for i, p_ in zip(rows, pred) if y[i] != p_)
    print("\n5a. most frequent confusions (true -> predicted, count):")
    for (t, q), n in conf.most_common(8):
        print(f"    {nm(t)}  ->  {nm(q)}   x{n}")
    acc = pd.DataFrame({"y": y[rows], "ok": (pred == y[rows])}).groupby("y").ok.agg(["mean", "size"])
    print("5b. weakest phrases (accuracy, number of test clips):")
    for c, r_ in acc.sort_values("mean").head(6).iterrows():
        print(f"    {nm(c)}: {r_['mean']:.2f}  ({int(r_['size'])})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--feats", required=True)
    ap.add_argument("--C", type=float, default=0.01)
    main(ap.parse_args())
