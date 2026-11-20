"""Shared utilities for the Ramz demo experiments (architectures A, B, C).

Data layout expected under --root (same as the export packages):
    index.csv                 one row per clip, columns include clip_id, speaker_id, class_id,
                              scored, fold0..fold4 ('train' / 'val' / 'test')
    roi/<clip_id>.npy         (T, 96, 96) uint8     [A, B input]
    landmarks/<clip_id>.npy   (T, 170) float32      [C input]

Rules enforced here (from the export README):
  * speaker-disjoint folds are taken exactly as given in index.csv (fold0..fold4);
  * scored == False clips are used for training only, never for validation or test;
  * the test speakers are only used to produce the final predictions of a fold.
"""
import os
import random

import numpy as np
import pandas as pd

N_CLASSES = 30


# --------------------------------------------------------------------------- basics
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def load_index(root: str) -> pd.DataFrame:
    df = pd.read_csv(os.path.join(root, "index.csv"), dtype={"clip_id": str, "speaker_id": str})  # ids stay text
    df["scored"] = df["scored"].astype(str).str.lower().isin(["true", "1"])
    return df


def fold_indices(df: pd.DataFrame, k: int):
    """Row positions of the train / val / test clips of fold k (val and test: scored only)."""
    col = df[f"fold{k}"]
    tr = np.where(col == "train")[0]
    va = np.where((col == "val") & df["scored"])[0]
    te = np.where((col == "test") & df["scored"])[0]
    # sanity: a speaker must never appear in two roles of the same fold
    spk = {r: set(df.speaker_id[col == r]) for r in ["train", "val", "test"]}
    assert not (spk["train"] & spk["val"] or spk["train"] & spk["test"] or spk["val"] & spk["test"]), \
        f"fold{k}: speaker appears in more than one role"
    return tr, va, te


# --------------------------------------------------------------------------- results
class Results:
    """Collects clip-level predictions across folds / seeds and summarises them."""

    def __init__(self):
        self.rows = []

    def add(self, fold, seed, df_rows: pd.DataFrame, y_true, y_pred):
        for cid, spk, gender, yt, yp in zip(df_rows.clip_id, df_rows.speaker_id, df_rows.gender,
                                             y_true, y_pred):
            self.rows.append(dict(fold=fold, seed=seed, clip_id=cid, speaker=spk, gender=gender,
                                  y=int(yt), pred=int(yp)))

    def frame(self):
        r = pd.DataFrame(self.rows)
        r["correct"] = (r.y == r.pred).astype(float)
        return r

    def summary(self, n_boot=2000, rng_seed=0, verbose=True):
        r = self.frame()
        out = {}
        # pooled accuracy per seed -> mean +/- std over seeds
        pooled_by_seed = r.groupby("seed").correct.mean()
        out["pooled_mean"] = float(pooled_by_seed.mean())
        out["pooled_std_over_seeds"] = float(pooled_by_seed.std(ddof=0))
        # per-fold accuracy (mean over seeds), then mean +/- std over the folds
        per_fold = r.groupby(["fold", "seed"]).correct.mean().groupby("fold").mean()
        out["per_fold"] = per_fold.round(4).to_dict()
        out["fold_mean"] = float(per_fold.mean())
        out["fold_std"] = float(per_fold.std(ddof=0))
        # per-speaker table
        per_spk = (r.groupby(["speaker", "seed"]).correct.mean().groupby("speaker").mean())
        n_spk = r.groupby("speaker").clip_id.nunique()
        out["per_speaker"] = pd.DataFrame({"acc": per_spk.round(3), "n_clips": n_spk})
        # 95% CI by resampling SPEAKERS (clips of one speaker are not independent)
        clip_acc = r.groupby(["clip_id", "speaker"]).correct.mean().reset_index()
        spk_groups = {s: g.correct.values for s, g in clip_acc.groupby("speaker")}
        names = list(spk_groups)
        rng = np.random.default_rng(rng_seed)
        boots = []
        for _ in range(n_boot):
            pick = rng.choice(len(names), size=len(names), replace=True)
            vals = np.concatenate([spk_groups[names[i]] for i in pick])
            boots.append(vals.mean())
        out["pooled_ci95_speaker_bootstrap"] = (float(np.percentile(boots, 2.5)),
                                                float(np.percentile(boots, 97.5)))
        out["n_test_clips"] = int(clip_acc.shape[0])
        out["chance"] = 1.0 / N_CLASSES
        if verbose:
            print(f"pooled accuracy      : {out['pooled_mean']:.3f} (+/- {out['pooled_std_over_seeds']:.3f} over seeds)"
                  f"   chance = {out['chance']:.3f}   n_test_clips = {out['n_test_clips']}")
            print(f"95% CI (speaker boot): [{out['pooled_ci95_speaker_bootstrap'][0]:.3f}, "
                  f"{out['pooled_ci95_speaker_bootstrap'][1]:.3f}]")
            print(f"per fold             : {out['per_fold']}   mean {out['fold_mean']:.3f} +/- {out['fold_std']:.3f}")
            print("per speaker:\n" + out["per_speaker"].to_string())
        return out

    def save(self, path):
        self.frame().to_csv(path, index=False)


# --------------------------------------------------------------------------- sequence training
def _torch():
    import torch
    return torch


def standardise_stats(seqs):
    """Per-feature mean/std over all frames of the given list of (T, F) arrays (train clips only)."""
    allf = np.concatenate(seqs, axis=0)
    return allf.mean(0), allf.std(0) + 1e-6


def pad_batch(seqs, labels=None):
    torch = _torch()
    lengths = torch.tensor([len(s) for s in seqs])
    T, F = int(lengths.max()), seqs[0].shape[1]
    x = torch.zeros(len(seqs), T, F)
    mask = torch.zeros(len(seqs), T, dtype=torch.bool)
    for i, s in enumerate(seqs):
        x[i, :len(s)] = torch.from_numpy(np.asarray(s, dtype=np.float32))
        mask[i, :len(s)] = True
    y = None if labels is None else torch.as_tensor(np.asarray(labels), dtype=torch.long)
    return x, mask, lengths, y


def augment_batch(x, mask, noise=0.05, n_masks=2, max_mask_len=3):
    """Train-time augmentation on standardised sequences: gaussian noise + short time masks.
    No temporal cropping (it could cut away part of the phrase)."""
    torch = _torch()
    x = x + noise * torch.randn_like(x)
    B = x.shape[0]
    for b in range(B):
        L = int(mask[b].sum())
        for _ in range(n_masks):
            w = random.randint(0, max_mask_len)
            if w and L > w + 2:
                s = random.randint(0, L - w)
                x[b, s:s + w] = 0.0  # 0 == the training mean after standardisation
    return x * mask.unsqueeze(-1)


def train_seq_model(model, Xtr, ytr, Xva, yva, seed, device, max_epochs=150, batch_size=16, lr=1e-3,
                    weight_decay=1e-2, patience=20, label_smoothing=0.1, noise=0.05, log=None):
    """Generic trainer. Model forward: model(x, mask) -> logits. X* are lists of standardised (T, F)
    arrays. Early stopping / checkpoint choice use ONLY the validation speaker(s)."""
    torch = _torch()
    import copy
    set_seed(seed)
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs)
    lossf = torch.nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    ytr = np.asarray(ytr)
    best, best_state, bad = float("inf"), None, 0
    for ep in range(max_epochs):
        model.train()
        order = np.random.permutation(len(Xtr))
        for i in range(0, len(order), batch_size):
            idx = order[i:i + batch_size]
            if len(idx) < 2:
                continue
            x, m, _, y = pad_batch([Xtr[j] for j in idx], ytr[idx])
            x = augment_batch(x, m, noise=noise)
            x, m, y = x.to(device), m.to(device), y.to(device)
            opt.zero_grad()
            loss = lossf(model(x, m), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        if len(Xva):
            vl = eval_loss(model, Xva, yva, device)
            if vl < best - 1e-4:
                best, best_state, bad = vl, copy.deepcopy(model.state_dict()), 0
            else:
                bad += 1
            if log and ep % 10 == 0:
                log(f"  epoch {ep:3d}  val loss {vl:.3f}")
            if bad >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model


def eval_loss(model, X, y, device):
    torch = _torch()
    model.eval()
    with torch.no_grad():
        x, m, _, yy = pad_batch(X, y)
        out = model(x.to(device), m.to(device))
        return float(torch.nn.functional.cross_entropy(out, yy.to(device)))


def predict_seq(model, X, device, batch_size=32):
    torch = _torch()
    model.eval()
    preds, probs = [], []
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            x, m, _, _ = pad_batch(X[i:i + batch_size])
            p = torch.softmax(model(x.to(device), m.to(device)), -1).cpu().numpy()
            probs.append(p)
            preds.append(p.argmax(1))
    return np.concatenate(preds), np.concatenate(probs)


def masked_mean(h, mask):
    """h: (B, T, C), mask: (B, T) bool."""
    m = mask.unsqueeze(-1).to(h.dtype)
    return (h * m).sum(1) / m.sum(1).clamp(min=1.0)
