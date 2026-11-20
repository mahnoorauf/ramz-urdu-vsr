"""Stage 7: speaker-disjoint splits (D036-D038; plan docs/STAGE7_PLAN.md).

Schemes (data/manifests/splits/<scheme>.csv, long format: one row per clip and fold, with its role):
  kfold5        5 folds grouped by speaker; folds chosen by a seeded balanced search over DATA FACTS only (clips,
                phrases, women, QC warns; never model results). StratifiedGroupKFold is computed as the reported baseline.
  loso          leave one speaker out.
  novel_phrase  kfold5 folds, but the withheld phrases (split=withheld in phrases.csv) are never in train / val and are
                scored separately on the test speakers (word / character / phoneme models).
  debug         2 speakers x 5 phrases (smoke tests).
In every fold one TRAINING speaker is held out for validation (early stopping, tuning); the test fold is never used for
tuning. A speaker is in exactly one role per fold. WhatsApp clips train but are never scored in val / test
(splits.whatsapp_in_eval); QC `fail` clips never train (splits.qc_fail_in_train).

Sticky folds: when a frozen version exists in data/metadata/splits/, its speakers keep their folds and validation
speakers; new speakers are placed where they keep the folds balanced. `--rebalance` (a deliberate, recorded decision at
a major dataset version) re-runs the full search. Every file records the dataset hash."""
from __future__ import annotations

import csv
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np

from .config import resolve_path

SCHEMES = ("kfold5", "loso", "novel_phrase", "debug")
COLUMNS = ["scheme", "fold", "clip_id", "speaker_id", "phrase_id", "source_type", "qc_status", "role", "scored", "note", "dataset_hash"]


# ----------------------------------------------------------------------------- dataset
def load_dataset(cfg: dict):
    """Approved, non-excluded clips with speaker attributes, source and QC status."""
    import pandas as pd
    lab = pd.read_csv(resolve_path(cfg, "labels_csv"), dtype=str).fillna("")
    lab = lab[(lab.approved_by != "") & (lab.excluded != "1") & (lab.phrase_id != "")]
    spk = {r["speaker_id"]: r for r in csv.DictReader(resolve_path(cfg, "speakers_csv").open(encoding="utf-8"))}
    clips = pd.read_parquet(resolve_path(cfg, "clips_table"))
    clips = clips[clips.use].set_index("clip_id")                      # duplicate files share a clip_id and are not in use
    qc = pd.read_parquet(resolve_path(cfg, "qc_status")).set_index("clip_id")
    d = lab[["clip_id", "speaker_id", "phrase_id", "take"]].copy()
    d["source_type"] = d.clip_id.map(clips.source_type).fillna("")
    d["qc_status"] = d.clip_id.map(qc.status).fillna("unknown")
    d["sex"] = d.speaker_id.map(lambda s: spk.get(s, {}).get("gender", ""))
    d["beard"] = d.speaker_id.map(lambda s: spk.get(s, {}).get("beard", ""))
    return d.sort_values(["speaker_id", "clip_id"]).reset_index(drop=True)


def withheld_phrases(cfg: dict) -> list[str]:
    return sorted(r["id"] for r in csv.DictReader(resolve_path(cfg, "phrases_csv").open(encoding="utf-8")) if r.get("split") == "withheld")


def dataset_hash(d, cfg: dict) -> str:
    """Hash of everything a split depends on: the clips (id, speaker, phrase, take, source, QC status), the approved
    Urdu text and the withheld phrase set."""
    from .urdu import urdu_hash
    rows = sorted("|".join(str(r[k]) for k in ("clip_id", "speaker_id", "phrase_id", "take", "source_type", "qc_status"))
                  for r in d.to_dict("records"))
    blob = chr(10).join(rows + ["urdu:" + urdu_hash(resolve_path(cfg, "phrases_csv")), "withheld:" + ",".join(withheld_phrases(cfg))])
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


# ----------------------------------------------------------------------------- the balance objective (data facts only)
class Facts:
    """Per-speaker counts the objective may use: clips per phrase, clips, women, QC warns. Nothing else (no model
    results can enter the fold choice)."""

    def __init__(self, d, k: int, min_reps: int):
        self.spk = sorted(d.speaker_id.unique())
        self.ph = sorted(d.phrase_id.unique())
        self.k, self.min_reps = k, min_reps
        cnt = d.groupby(["speaker_id", "phrase_id"]).size().unstack(fill_value=0)
        self.cnt = cnt.reindex(index=self.spk, columns=self.ph, fill_value=0).to_numpy()
        self.ncl = self.cnt.sum(1)
        self.fem = np.array([(d[d.speaker_id == s].sex.iloc[0] == "female") for s in self.spk], int)
        self.warn = d[d.qc_status == "warn"].groupby("speaker_id").size().reindex(self.spk, fill_value=0).to_numpy()
        self.tot = self.cnt.sum(0)

    def stats(self, folds: dict) -> dict[str, Any]:
        oh = np.eye(self.k, dtype=int)[[folds[s] for s in self.spk]]
        test_ph = oh.T @ self.cnt
        train_ph = self.tot[None, :] - test_ph
        return {"clips": oh.T @ self.ncl, "women": oh.T @ self.fem, "warns": oh.T @ self.warn, "coverage": (test_ph > 0).sum(1),
                "shortfall": int(np.clip(self.min_reps - train_ph, 0, None).sum()), "zero_train": int((train_ph == 0).sum())}

    def cost(self, folds: dict, w: dict) -> float:
        s = self.stats(folds)
        n = s["clips"].astype(float)
        return float(w["clip_balance"] * n.std() / n.mean() + w["women_per_fold"] * max(0, int(s["women"].max()) - 1)
                     + w["warn_spread"] * s["warns"].std() + w["phrase_coverage"] * (len(self.ph) - int(s["coverage"].min()))
                     + w["train_shortfall"] * s["shortfall"] + w["zero_train"] * s["zero_train"])


def canonical(folds: dict, spk: list[str], k: int) -> dict:
    """Number folds by their smallest speaker id (so equal partitions get equal numbers)."""
    order = sorted(range(k), key=lambda f: min([s for s in spk if folds[s] == f] or ["~"]))
    return {s: order.index(folds[s]) for s in spk}


def balanced_search(fx: Facts, w: dict, restarts: int, seed: int) -> tuple[float, dict]:
    """Seeded local search (move one speaker / swap two) from `restarts` random starts; the best partition wins."""
    rng = np.random.default_rng(seed)
    best: Optional[tuple[float, dict]] = None
    for _ in range(restarts):
        folds = {s: int(rng.integers(fx.k)) for s in fx.spk}
        c = fx.cost(folds, w)
        improved = True
        while improved:
            improved = False
            for s in fx.spk:
                for f in range(fx.k):
                    if f != folds[s]:
                        old, folds[s] = folds[s], f
                        c2 = fx.cost(folds, w)
                        if c2 < c - 1e-12:
                            c, improved = c2, True
                        else:
                            folds[s] = old
            for i, a in enumerate(fx.spk):
                for b in fx.spk[i + 1:]:
                    if folds[a] != folds[b]:
                        folds[a], folds[b] = folds[b], folds[a]
                        c2 = fx.cost(folds, w)
                        if c2 < c - 1e-12:
                            c, improved = c2, True
                        else:
                            folds[a], folds[b] = folds[b], folds[a]
        folds = canonical(folds, fx.spk, fx.k)
        if best is None or c < best[0] - 1e-12:
            best = (c, dict(folds))
    return best


def sgkf_baseline(d, fx: Facts, w: dict, states: int, seed: int) -> tuple[float, dict, int]:
    """scikit-learn StratifiedGroupKFold (groups = speakers, strata = phrases): best of `states` seeded random states
    under the same objective. Reported as the baseline."""
    import warnings
    from sklearn.model_selection import StratifiedGroupKFold
    best = None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for i in range(states):
            folds = {}
            for f, (_, te) in enumerate(StratifiedGroupKFold(n_splits=fx.k, shuffle=True, random_state=seed + i).split(d, d.phrase_id, d.speaker_id)):
                for s in d.iloc[te].speaker_id.unique():
                    folds[s] = f
            folds = canonical(folds, fx.spk, fx.k)
            c = fx.cost(folds, w)
            if best is None or c < best[0]:
                best = (c, folds, seed + i)
    return best


def place_new_speakers(fx: Facts, frozen: dict, w: dict) -> dict:
    """Sticky folds: frozen speakers keep their fold; new speakers (largest first) go where the objective is lowest."""
    folds = {s: f for s, f in frozen.items() if s in fx.spk}
    new = sorted([s for s in fx.spk if s not in folds], key=lambda s: (-int(fx.ncl[fx.spk.index(s)]), s))
    for s in new:
        best = None
        for f in range(fx.k):
            trial = {**folds, s: f}
            rest = {x: 0 for x in fx.spk if x not in trial}            # not yet placed: counted in fold 0 temporarily
            c = fx.cost({**trial, **rest}, w)
            if best is None or c < best[0]:
                best = (c, f)
        folds[s] = best[1]
    return folds


# ----------------------------------------------------------------------------- validation speaker
def validation_speaker(d, train_spk: list[str], used: set, cfg: dict, keep: Optional[str] = None) -> str:
    """The training speaker held out for validation. Sticky: `keep` (the frozen choice) if still a training speaker.
    Otherwise among training speakers with >= min_val_clips SCORED clips: the one whose removal leaves the fewest
    phrases below min_train_reps; then not used as validation before; then most phrases; then ~15 clips; then id."""
    if keep and keep in train_spk:
        return keep
    sc = cfg["splits"]
    t = d[d.speaker_id.isin(train_spk)]
    ph = sorted(d.phrase_id.unique())
    cands = []
    for s in train_spk:
        mine = t[t.speaker_id == s]
        scored = int((mine.source_type != "whatsapp").sum()) if not sc["whatsapp_in_eval"] else len(mine)
        if scored < sc["min_val_clips"]:
            continue
        rest = t[t.speaker_id != s].groupby("phrase_id").size().reindex(ph, fill_value=0)
        cands.append((-int((rest < sc["min_train_reps"]).sum()), s not in used, mine.phrase_id.nunique(), -abs(len(mine) - 15), s))
    if not cands:
        raise ValueError("no training speaker has enough clips for validation")
    return max(cands)[-1]


# ----------------------------------------------------------------------------- rows
def fold_rows(d, scheme: str, fold: int, test: list[str], val: str, cfg: dict, h: str, withheld: tuple = ()) -> list[dict]:
    sc = cfg["splits"]
    out = []
    for r in d.to_dict("records"):
        s, note, scored = r["speaker_id"], "", False
        if s in test:
            role = "test"
        elif s == val:
            role = "val"
        else:
            role = "train"
        if role in ("val", "test"):
            scored = True
            if r["source_type"] == "whatsapp" and not sc["whatsapp_in_eval"]:
                scored, note = False, "whatsapp: not scored"
            if withheld and r["phrase_id"] in withheld:
                note = (note + "; " if note else "") + "withheld phrase: scored separately" if role == "test" else "withheld phrase: not used"
                scored = scored and role == "test"
        else:
            if r["qc_status"] == "fail" and not sc["qc_fail_in_train"]:
                role, note = "excluded", "QC fail: not trained"
            elif withheld and r["phrase_id"] in withheld:
                role, note = "excluded", "withheld phrase: never trained"
        out.append({"scheme": scheme, "fold": fold, "clip_id": r["clip_id"], "speaker_id": s, "phrase_id": r["phrase_id"],
                    "source_type": r["source_type"], "qc_status": r["qc_status"], "role": role, "scored": scored, "note": note,
                    "dataset_hash": h})
    return out


def debug_rows(d, cfg: dict, h: str) -> list[dict]:
    """2 speakers x 5 phrases: the two speakers sharing the most phrases (ties: more clips, then id); their first 5
    shared phrases. Speaker A trains, speaker B tests (still speaker-disjoint)."""
    n_s, n_p = cfg["splits"]["debug"]["speakers"], cfg["splits"]["debug"]["phrases"]
    sets = {s: set(g.phrase_id) for s, g in d.groupby("speaker_id")}
    spk = sorted(sets)
    pairs = sorted(((len(sets[a] & sets[b]), len(d[d.speaker_id.isin([a, b])]), a, b) for i, a in enumerate(spk) for b in spk[i + 1:]),
                   key=lambda x: (-x[0], -x[1], x[2], x[3]))
    a, b = pairs[0][2], pairs[0][3]
    ph = sorted(sets[a] & sets[b])[:n_p]
    sub = d[d.speaker_id.isin([a, b][:n_s]) & d.phrase_id.isin(ph)]
    return [{"scheme": "debug", "fold": 0, "clip_id": r["clip_id"], "speaker_id": r["speaker_id"], "phrase_id": r["phrase_id"],
             "source_type": r["source_type"], "qc_status": r["qc_status"], "role": "train" if r["speaker_id"] == a else "test",
             "scored": r["speaker_id"] == b, "note": "", "dataset_hash": h} for r in sub.to_dict("records")]


# ----------------------------------------------------------------------------- frozen versions
def latest_frozen(cfg: dict, scheme: str) -> Optional[tuple[int, Path]]:
    fd = resolve_path(cfg, "splits_frozen_dir")
    vs = sorted((int(p.stem.rsplit("_v", 1)[1]), p) for p in fd.glob(f"{scheme}_v*.csv")) if fd.is_dir() else []
    return vs[-1] if vs else None


def frozen_assignment(cfg: dict) -> tuple[dict, dict]:
    """(speaker -> fold, fold -> validation speaker) of the latest frozen kfold5, or empty."""
    import pandas as pd
    lf = latest_frozen(cfg, "kfold5")
    if not lf:
        return {}, {}
    f = pd.read_csv(lf[1], dtype=str)
    folds = {r.speaker_id: int(r.fold) for r in f[f.role == "test"].itertuples()}
    vals = {int(r.fold): r.speaker_id for r in f[f.role == "val"].drop_duplicates("fold").itertuples()}
    return folds, vals


# ----------------------------------------------------------------------------- run
def build(cfg: dict, rebalance: bool = False) -> dict[str, Any]:
    import pandas as pd
    sc = cfg["splits"]
    d = load_dataset(cfg)
    h = dataset_hash(d, cfg)
    k, w = sc["k"], sc["cost"]
    fx = Facts(d, k, sc["min_train_reps"])
    frozen_folds, frozen_vals = ({}, {}) if rebalance else frozen_assignment(cfg)
    if frozen_folds:
        folds, method = place_new_speakers(fx, frozen_folds, w), "sticky (frozen folds kept; new speakers placed by the objective)"
        cost = fx.cost(folds, w)
    else:
        cost, folds = balanced_search(fx, w, sc["search_restarts"], sc["seed"])
        method = "balanced seeded search" + (" (deliberate full re-balance)" if rebalance else "")
    base_cost, base_folds, base_state = sgkf_baseline(d, fx, w, sc["sgkf_states"], sc["seed"])
    withheld = tuple(withheld_phrases(cfg))
    rows: dict[str, list] = {s: [] for s in SCHEMES}
    vals, used = {}, set()
    for f in range(k):
        test = sorted(s for s in fx.spk if folds[s] == f)
        train = [s for s in fx.spk if s not in test]
        vals[f] = validation_speaker(d, train, used, cfg, frozen_vals.get(f))
        used.add(vals[f])
        rows["kfold5"] += fold_rows(d, "kfold5", f, test, vals[f], cfg, h)
        rows["novel_phrase"] += fold_rows(d, "novel_phrase", f, test, vals[f], cfg, h, withheld)
    loso_vals, used = {}, set()
    for i, s in enumerate(fx.spk):
        train = [x for x in fx.spk if x != s]
        loso_vals[s] = validation_speaker(d, train, used, cfg)
        used.add(loso_vals[s])
        rows["loso"] += fold_rows(d, "loso", i, [s], loso_vals[s], cfg, h)
    rows["debug"] = debug_rows(d, cfg, h)
    meta = {"dataset_hash": h, "seed": sc["seed"], "method": method, "cost": round(cost, 4), "folds": folds, "validation": vals,
            "loso_validation": loso_vals, "withheld": list(withheld), "baseline": {"method": "StratifiedGroupKFold (scikit-learn)",
            "best_random_state": base_state, "cost": round(base_cost, 4), "folds": base_folds},
            "stats": {kk: (v.tolist() if hasattr(v, "tolist") else v) for kk, v in fx.stats(folds).items()},
            "baseline_stats": {kk: (v.tolist() if hasattr(v, "tolist") else v) for kk, v in fx.stats(base_folds).items()},
            "created": datetime.now(timezone.utc).isoformat(timespec="seconds"), "config_splits": sc}
    return {"rows": {s: pd.DataFrame(r, columns=COLUMNS) for s, r in rows.items()}, "meta": meta, "data": d}


def write_generated(cfg: dict, res: dict) -> Path:
    out = resolve_path(cfg, "splits_dir")
    out.mkdir(parents=True, exist_ok=True)
    for s, df in res["rows"].items():
        df.to_csv(out / f"{s}.csv", index=False, encoding="utf-8", lineterminator=chr(10))
    (out / "splits.json").write_text(json.dumps(res["meta"], indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def freeze(cfg: dict, res: dict, approved_by: str) -> list[Path]:
    """Copy each generated scheme to data/metadata/splits/<scheme>_v<n>.csv (+ .json) as a NEW version when it differs
    from the latest frozen one. Frozen files are never overwritten."""
    import pandas as pd
    fd = resolve_path(cfg, "splits_frozen_dir")
    fd.mkdir(parents=True, exist_ok=True)
    written = []
    for s, df in res["rows"].items():
        lf = latest_frozen(cfg, s)
        if lf and pd.read_csv(lf[1], dtype=str).fillna("").equals(df.astype(str).replace("nan", "")):
            continue
        n = (lf[0] + 1) if lf else 1
        p = fd / f"{s}_v{n}.csv"
        df.to_csv(p, index=False, encoding="utf-8", lineterminator=chr(10))
        p.with_suffix(".json").write_text(json.dumps({**res["meta"], "scheme": s, "version": n, "approved_by": approved_by,
                                                      "frozen_on": datetime.now(timezone.utc).date().isoformat()}, indent=2, ensure_ascii=False),
                                          encoding="utf-8")
        written.append(p)
    return written


def run(cfg: dict, args) -> int:
    from .splits_report import write_report
    res = build(cfg, rebalance=getattr(args, "rebalance", False))
    out = write_generated(cfg, res)
    m = res["meta"]
    print(f"[splits] dataset hash {m['dataset_hash']}; {m['method']}; cost {m['cost']} (StratifiedGroupKFold baseline {m['baseline']['cost']})")
    print(f"[splits] generated -> {out}")
    if getattr(args, "freeze", False):
        if not args.by:
            print("splits: --freeze needs --by NAME (who approved)")
            return 1
        for p in freeze(cfg, res, args.by):
            print(f"[splits] frozen -> {p}")
    rep = write_report(cfg, res)
    print(f"[splits] report -> {rep}")
    return 0
