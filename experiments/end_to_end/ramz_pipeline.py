"""Ramz end-to-end: raw clip -> preprocessing -> choose A, B or C -> predicted phrase.

  python ramz_pipeline.py --clip my_clip.mp4 --models models --repo <auto_avsr folder> --ckpt <.pth file>

Self-test of the model side on a clip that is ALREADY preprocessed in the export folder (no raw video needed):
  python ramz_pipeline.py --root "<export folder>" --clip-id 0123 --models models --repo ... --ckpt ...

Add --arch A|B|C|all to skip the question (useful for scripts and tests).
"""
import argparse
import os
import sys
import time

import numpy as np

from ramz_infer import ARCH_NAMES, Predictor

MENU = [("A", ARCH_NAMES["A"]), ("B", ARCH_NAMES["B"]), ("C", ARCH_NAMES["C"])]


def load_input(a):
    """Return (description, roi, lmk). Either a raw clip or an already-preprocessed clip of the export."""
    if a.clip_id:
        assert a.root, "--clip-id needs --root"
        roi = np.load(os.path.join(a.root, "roi", f"{a.clip_id}.npy"))
        lmk = np.load(os.path.join(a.root, "landmarks", f"{a.clip_id}.npy")).astype(np.float32)
        return f"export clip {a.clip_id} (already preprocessed)", roi, lmk
    assert a.clip, "give --clip <video file> or --root with --clip-id"
    from preprocess_adapter import preprocess_raw_clip
    t0 = time.time()
    r = preprocess_raw_clip(a.clip, repo_root=a.repo_root, config_path=a.config)
    print(f"Preprocessing done in {time.time() - t0:.1f} s: {r.n_frames_in} frames in, trim {r.trim[0]}-{r.trim[1]}, "
          f"{len(r.roi)} frames kept, quality: {r.quality}")
    for n in r.notes:
        print("  note:", n)
    if r.quality.startswith("fail"):
        sys.exit(f"The clip failed the quality check ({r.quality}), so it is not read. Record it again: one person, face and mouth clearly visible, one phrase.")
    return os.path.basename(a.clip), r.roi, r.lmk


def show(res, arch):
    print(f"\nArchitecture {arch} ({ARCH_NAMES[arch]}) reads this clip as:")
    for r in res:
        eng = f"  ({r['english']})" if r["english"] else ""
        sc = f"{r['score']:.2f}" if r["score_kind"] == "confidence" else f"margin {r['score']:+.2f}"
        print(f"  {r['rank']}. {r['id']}  {r['roman']}{eng}   {sc}")
    print("  Note: Ramz picks one of its 30 trained phrases even if the person said something else.")


def run_arch(p, arch, feats_cache, roi, lmk):
    if arch in ("A", "B") and "f" not in feats_cache:
        t0 = time.time()
        print("Running the pretrained visual encoder ...")
        feats_cache["f"] = p.features(roi)
        print(f"  done in {time.time() - t0:.1f} s")
    res = p.predict(arch, feats=feats_cache.get("f"), lmk=lmk)
    show(res, arch)
    return res


def main(a):
    desc, roi, lmk = load_input(a)
    print(f"Clip: {desc}   ({len(roi)} frames of the mouth region)")
    p = Predictor(a.models, repo=a.repo, ckpt=a.ckpt, device=a.device)
    cache = {}
    if a.arch:
        for arch in (["A", "B", "C"] if a.arch == "all" else [a.arch]):
            run_arch(p, arch, cache, roi, lmk)
        return
    while True:
        print("\nThrough which model would you like this clip read?")
        for k, name in MENU:
            print(f"  [{k}] {name}")
        print("  [Q] Quit")
        ans = input("> ").strip().upper()
        if ans in ("Q", "QUIT", ""):
            return
        if ans in ("A", "B", "C"):
            run_arch(p, ans, cache, roi, lmk)
        else:
            print("Please type A, B, C or Q.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", help="raw video of one person facing the camera")
    ap.add_argument("--root", help="export folder (only for --clip-id)")
    ap.add_argument("--clip-id", help="test with a clip that is already preprocessed in the export")
    ap.add_argument("--repo-root", help="ramz-urdu-vsr folder (the team's preprocessing code), for raw clips")
    ap.add_argument("--config", help="preprocessing config yaml (default: configs/pipeline.yaml of the repo)")
    ap.add_argument("--models", default="models")
    ap.add_argument("--repo", help="auto_avsr folder")
    ap.add_argument("--ckpt", help="vsr_*.pth checkpoint")
    ap.add_argument("--arch", choices=["A", "B", "C", "all"])
    ap.add_argument("--device", default=None)
    main(ap.parse_args())
