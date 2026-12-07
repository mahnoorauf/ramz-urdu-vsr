"""Inference for the saved A, B and C models (see train_final.py).

    p = Predictor("models", repo=r"...\\auto_avsr", ckpt=r"...\\vsr_trlrs2lrs3vox2avsp_base.pth")
    feats = p.features(roi)                       # (T, 768), only needed for A and B
    p.predict("A", feats=feats)                   # -> list of the top-3 phrases with scores
    p.predict("C", lmk=lmk)                       # C needs the (T, 170) landmark features

roi: (T, 96, 96) uint8 grayscale mouth sequence;  lmk: (T, 170) float32 lip features. Both come from the
preprocessing stage and have the same format as the training export.
"""
import json
import os

import joblib
import numpy as np
import torch

import ramz_common as rc
from arch_ab import BiGRUHead, pool
from arch_c import TCN, pooled

ARCH_NAMES = {
    "A": "Frozen Auto-AVSR encoder + pooled SVM",
    "B": "Frozen Auto-AVSR encoder + BiGRU head",
    "C": "Lip landmarks + temporal conv net (TCN)",
    "C-SVM": "Lip landmarks + pooled SVM",
}


def _softmax(z):
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


class Predictor:
    def __init__(self, models_dir, repo=None, ckpt=None, device=None, encode_fn=None):
        self.dir = models_dir
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.meta = json.load(open(os.path.join(models_dir, "meta.json"), encoding="utf-8"))
        self.labels = {int(k): v for k, v in json.load(open(os.path.join(models_dir, "labels.json"),
                                                             encoding="utf8")).items()}
        self.repo, self.ckpt, self._encode = repo, ckpt, encode_fn
        self.A = joblib.load(os.path.join(models_dir, "A.joblib"))
        self.B = self._load_seq("B.pt", lambda d: BiGRUHead(d))
        self.C = self._load_seq("C_tcn.pt", lambda d: TCN(d))
        p = os.path.join(models_dir, "C_svm.joblib")
        self.Csvm = joblib.load(p) if os.path.exists(p) else None

    def _load_seq(self, name, make):
        d = torch.load(os.path.join(self.dir, name), map_location="cpu")
        models = []
        for st in d["states"]:
            m = make(d["in_dim"])
            m.load_state_dict(st)
            models.append(m.to(self.device).eval())
        return dict(models=models, mu=d["mu"].numpy(), sd=d["sd"].numpy())

    # ---------------------------------------------------------------- encoder (frozen, loaded on first use)
    def features(self, roi):
        if self._encode is None:
            import extract_features as ef
            self._encode = ef.build_encoder(self.repo, self.ckpt, self.device, "encoder")
        import extract_features as ef
        x = ef.preprocess(roi).to(self.device)
        return self._encode(x).float().cpu().numpy()

    # ---------------------------------------------------------------- prediction
    def _scores(self, arch, feats, lmk):
        if arch == "A":
            assert feats is not None, "A needs encoder features"
            d = self.A.decision_function(pool(feats, "meanstd")[None])[0]
            return d, "margin"                                    # SVM margins, not probabilities
        if arch in ("B", "C"):
            src = self.B if arch == "B" else self.C
            x = feats if arch == "B" else lmk
            assert x is not None, f"{arch} needs {'encoder features' if arch == 'B' else 'landmark features'}"
            xn = [(x - src["mu"]) / src["sd"]]
            probs = np.mean([rc.predict_seq(m, xn, self.device)[1][0] for m in src["models"]], axis=0)
            return probs, "confidence"
        if arch == "C-SVM":
            assert self.Csvm is not None and lmk is not None
            P = pooled([(lmk - self.Csvm["mu"]) / self.Csvm["sd"]])
            return self.Csvm["model"].decision_function(P)[0], "margin"
        raise ValueError(arch)

    def predict(self, arch, feats=None, lmk=None, topk=3):
        scores, kind = self._scores(arch, feats, lmk)
        classes = self.A.classes_ if arch == "A" else (self.Csvm["model"].classes_ if arch == "C-SVM"
                                                       else np.arange(len(scores)))
        order = np.argsort(-scores)[:topk]
        out = []                                  # score = confidence (B, C) or SVM margin (A, C-SVM)
        for r, i in enumerate(order, 1):
            lab = self.labels[int(classes[i])]
            out.append(dict(rank=r, class_id=int(classes[i]), score=float(scores[i]), score_kind=kind, **lab))
        return out
