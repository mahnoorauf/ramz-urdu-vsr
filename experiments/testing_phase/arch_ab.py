"""Architectures A and B on CACHED frozen-encoder features (output of extract_features.py).

  A : time-pooled features -> StandardScaler -> SVM (linear by default)
  B : features -> BiGRU (1 layer, 64 units / direction) -> attention pooling -> Linear(30)

Usage:
  python arch_ab.py --root /path/to/export --feats feats/feats_autoavsr_lrs3 --out runs/AB --arch A
  python arch_ab.py --root /path/to/export --feats feats/feats_autoavsr_lrs3 --out runs/AB --arch B --seeds 0 1 2
"""
import argparse
import os

import numpy as np
import torch
import torch.nn as nn

import ramz_common as rc


# --------------------------------------------------------------------------- A: pooling + SVM
def pool(seq, mode):
    if mode == "meanstd":
        return np.concatenate([seq.mean(0), seq.std(0)])
    if mode == "seg3":      # beginning / middle / end pooled separately (keeps coarse temporal order)
        return np.concatenate([np.concatenate([c.mean(0), c.std(0)]) for c in np.array_split(seq, 3)])
    raise ValueError(mode)


def run_A(df, feats, y, args, res):
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC, LinearSVC

    def make(C):
        clf = LinearSVC(C=C, max_iter=50000) if args.kernel == "linear" else SVC(C=C, kernel="rbf")
        return make_pipeline(StandardScaler(), clf)

    for k in range(5):
        tr, va, te = rc.fold_indices(df, k)
        best = (-1, None, None)                                # (val acc, mode, C); ties -> simpler / smaller C
        for mode in ["meanstd", "seg3"]:
            P = np.stack([pool(f, mode) for f in feats])
            for C in [0.001, 0.01, 0.1, 1.0, 10.0]:
                m = make(C).fit(P[tr], y[tr])                  # scaler is fitted on this fold's train clips only
                acc = (m.predict(P[va]) == y[va]).mean() if len(va) else 0.0
                if acc > best[0] + 1e-9:
                    best = (acc, mode, C)
        _, mode, C = best
        P = np.stack([pool(f, mode) for f in feats])
        m = make(C).fit(P[tr], y[tr])
        print(f"fold {k}: pooling={mode} C={C} (val acc {best[0]:.3f})  train {len(tr)} test {len(te)}")
        res.add(k, 0, df.iloc[te], y[te], m.predict(P[te]))


# --------------------------------------------------------------------------- B: BiGRU head
class BiGRUHead(nn.Module):
    def __init__(self, in_dim, n_classes=rc.N_CLASSES, proj=128, hidden=64, p=0.3):
        super().__init__()
        self.drop_in = nn.Dropout(p)
        self.proj = nn.Linear(in_dim, proj)
        self.gru = nn.GRU(proj, hidden, num_layers=1, batch_first=True, bidirectional=True)
        self.att = nn.Linear(2 * hidden, 1)
        self.drop = nn.Dropout(p)
        self.out = nn.Linear(2 * hidden, n_classes)

    def forward(self, x, mask):                                # x: (B, T, D), mask: (B, T)
        lengths = mask.sum(1).cpu()
        h = torch.relu(self.proj(self.drop_in(x)))
        packed = nn.utils.rnn.pack_padded_sequence(h, lengths, batch_first=True, enforce_sorted=False)
        h, _ = self.gru(packed)
        h, _ = nn.utils.rnn.pad_packed_sequence(h, batch_first=True, total_length=x.shape[1])
        score = self.att(h).squeeze(-1).masked_fill(~mask, float("-inf"))
        w = torch.softmax(score, dim=1).unsqueeze(-1)          # attention over valid frames only
        return self.out(self.drop((w * h).sum(1)))


def run_B(df, feats, y, args, res):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for k in range(5):
        tr, va, te = rc.fold_indices(df, k)
        print(f"fold {k}: train {len(tr)}  val {len(va)}  test {len(te)}")
        mu, sd = rc.standardise_stats([feats[i] for i in tr])  # TRAIN clips of this fold only
        norm = lambda ids: [(feats[i] - mu) / sd for i in ids]
        Xtr, Xva, Xte = norm(tr), norm(va), norm(te)
        for seed in args.seeds:
            model = BiGRUHead(in_dim=Xtr[0].shape[1])
            model = rc.train_seq_model(model, Xtr, y[tr], Xva, y[va], seed, device,
                                       max_epochs=args.epochs, noise=0.1, log=print)
            pred, _ = rc.predict_seq(model, Xte, device)
            print(f"  seed {seed}: fold test acc {(pred == y[te]).mean():.3f}")
            res.add(k, seed, df.iloc[te], y[te], pred)


# --------------------------------------------------------------------------- main
def main(a):
    df = rc.load_index(a.root)
    feats = [np.load(os.path.join(a.feats, f"{c}.npy")).astype(np.float32) for c in df.clip_id]
    assert all(np.isfinite(f).all() for f in feats), "non-finite features"
    print(f"loaded {len(feats)} feature sequences, dim {feats[0].shape[1]}, "
          f"T range {min(len(f) for f in feats)}-{max(len(f) for f in feats)}")
    y = df.class_id.values
    res = rc.Results()
    (run_A if a.arch == "A" else run_B)(df, feats, y, a, res)
    os.makedirs(a.out, exist_ok=True)
    res.save(os.path.join(a.out, f"predictions_{a.arch}.csv"))
    print(f"\n=== Architecture {a.arch} ===")
    res.summary()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--feats", required=True)
    ap.add_argument("--out", default="runs/AB")
    ap.add_argument("--arch", choices=["A", "B"], required=True)
    ap.add_argument("--kernel", choices=["linear", "rbf"], default="linear")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=150)
    main(ap.parse_args())
