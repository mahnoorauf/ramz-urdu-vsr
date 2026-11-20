"""Architecture C: lip-landmark features (T x 170) -> classifier over 30 phrases.

Two variants:
  --model svm : time-pooled (mean + std) features -> StandardScaler -> LinearSVC   (quick baseline)
  --model tcn : small non-causal temporal CNN over the whole sequence, masked mean+max pooling

Usage:
  python arch_c.py --root /path/to/export --out runs/C --model tcn --seeds 0 1 2
"""
import argparse
import os

import numpy as np
import torch
import torch.nn as nn

import ramz_common as rc


# --------------------------------------------------------------------------- model
class TCN(nn.Module):
    def __init__(self, in_dim, n_classes=rc.N_CLASSES, ch=64, n_blocks=3, k=3, p=0.3):
        super().__init__()
        self.convs, self.res = nn.ModuleList(), nn.ModuleList()
        c = in_dim
        for i in range(n_blocks):
            d = 2 ** i
            self.convs.append(nn.Conv1d(c, ch, k, padding=d * (k - 1) // 2, dilation=d))
            self.res.append(nn.Conv1d(c, ch, 1) if c != ch else nn.Identity())
            c = ch
        self.drop = nn.Dropout(p)
        self.head = nn.Linear(2 * ch, n_classes)

    def forward(self, x, mask):                      # x: (B, T, F), mask: (B, T)
        m = mask.unsqueeze(1).to(x.dtype)            # (B, 1, T)
        h = x.transpose(1, 2) * m
        for conv, res in zip(self.convs, self.res):
            h = (torch.relu(conv(h)) + res(h)) * m   # padded positions stay zero
            h = self.drop(h)
        h = h.transpose(1, 2)                        # (B, T, C)
        mean = rc.masked_mean(h, mask)
        mx = h.masked_fill(~mask.unsqueeze(-1), -1e4).max(1).values
        return self.head(torch.cat([mean, mx], -1))


# --------------------------------------------------------------------------- data
def load_landmarks(root, df):
    return [np.load(os.path.join(root, "landmarks", f"{c}.npy")).astype(np.float32) for c in df.clip_id]


def pooled(seqs):
    return np.stack([np.concatenate([s.mean(0), s.std(0)]) for s in seqs])


# --------------------------------------------------------------------------- main
def run(args):
    df = rc.load_index(args.root)
    seqs = load_landmarks(args.root, df)
    y = df.class_id.values
    device = "cuda" if torch.cuda.is_available() else "cpu"
    res = rc.Results()

    for k in range(5):
        tr, va, te = rc.fold_indices(df, k)
        print(f"fold {k}: train {len(tr)}  val {len(va)}  test {len(te)}")
        mu, sd = rc.standardise_stats([seqs[i] for i in tr])        # TRAIN clips of this fold only
        norm = lambda ids: [(seqs[i] - mu) / sd for i in ids]
        Xtr, Xva, Xte = norm(tr), norm(va), norm(te)

        if args.model == "svm":
            from sklearn.pipeline import make_pipeline
            from sklearn.preprocessing import StandardScaler
            from sklearn.svm import LinearSVC
            Ptr, Pva, Pte = pooled(Xtr), pooled(Xva), pooled(Xte)
            best_c, best_acc = None, -1
            for C in [0.001, 0.01, 0.1, 1.0]:                        # smallest C wins ties
                m = make_pipeline(StandardScaler(), LinearSVC(C=C, max_iter=50000)).fit(Ptr, y[tr])
                acc = (m.predict(Pva) == y[va]).mean() if len(va) else 0.0
                if acc > best_acc + 1e-9:
                    best_c, best_acc = C, acc
            m = make_pipeline(StandardScaler(), LinearSVC(C=best_c, max_iter=50000)).fit(Ptr, y[tr])
            print(f"  chosen C={best_c} (val acc {best_acc:.3f})")
            res.add(k, 0, df.iloc[te], y[te], m.predict(Pte))
        else:
            for seed in args.seeds:
                model = TCN(in_dim=Xtr[0].shape[1])
                model = rc.train_seq_model(model, Xtr, y[tr], Xva, y[va], seed, device,
                                           max_epochs=args.epochs, log=print)
                pred, _ = rc.predict_seq(model, Xte, device)
                print(f"  seed {seed}: fold test acc {(pred == y[te]).mean():.3f}")
                res.add(k, seed, df.iloc[te], y[te], pred)

    os.makedirs(args.out, exist_ok=True)
    res.save(os.path.join(args.out, f"predictions_C_{args.model}.csv"))
    print("\n=== Architecture C (%s) ===" % args.model)
    res.summary()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default="runs/C")
    ap.add_argument("--model", choices=["svm", "tcn"], default="tcn")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=150)
    run(ap.parse_args())
