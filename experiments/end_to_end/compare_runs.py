"""Paired comparison of two runs on the SAME test clips (e.g. A vs B).

Both runs are scored on exactly the same 182 clips, so we can compare them clip by clip. We resample whole
speakers (not clips) to get a 95% interval for the difference in accuracy.  If a run used several seeds, each
clip's correctness is averaged over the seeds first.

Usage:
  python compare_runs.py --a runs\\AB\\predictions_A.csv --b runs\\AB\\predictions_B.csv --names A B
"""
import argparse

import numpy as np
import pandas as pd


def clip_correct(path):
    r = pd.read_csv(path, dtype={"clip_id": str, "speaker": str})
    r["correct"] = (r["y"] == r["pred"]).astype(float)
    return r.groupby(["clip_id", "speaker"], as_index=False).correct.mean()


def main(a):
    A, B = clip_correct(a.a), clip_correct(a.b)
    m = A.merge(B, on=["clip_id", "speaker"], suffixes=("_a", "_b"))
    assert len(m) == len(A) == len(B), "the two runs do not cover the same test clips"
    m["d"] = m.correct_b - m.correct_a
    na, nb = a.names
    print(f"clips compared: {len(m)}   speakers: {m.speaker.nunique()}")
    print(f"{na}: {m.correct_a.mean():.3f}    {nb}: {m.correct_b.mean():.3f}    "
          f"difference ({nb} - {na}): {100 * m.d.mean():+.1f} points")
    groups = [g.d.values for _, g in m.groupby("speaker")]
    rng = np.random.default_rng(0)
    boots = np.array([np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))]).mean()
                      for _ in range(a.n_boot)])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    print(f"95% interval of the difference (paired, resampling speakers): [{100 * lo:+.1f}, {100 * hi:+.1f}] points")
    print(f"share of resamples where {nb} is not better than {na}: {(boots <= 0).mean():.3f}")
    only_a = int(((m.correct_a >= .5) & (m.correct_b < .5)).sum())
    only_b = int(((m.correct_b >= .5) & (m.correct_a < .5)).sum())
    print(f"clips right only in {na}: {only_a}    right only in {nb}: {only_b}   (seed-averaged correctness >= 0.5)")
    if lo > 0 or hi < 0:
        print("-> the interval excludes 0: a real difference on these speakers.")
    else:
        print("-> the interval includes 0: these data cannot separate the two.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--names", nargs=2, default=["A", "B"])
    ap.add_argument("--n_boot", type=int, default=5000)
    main(ap.parse_args())
