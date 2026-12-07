"""Run this on EACH machine. It only looks (it changes and downloads nothing) and prints what is present.

  python check_setup.py --repo-root <ramz-urdu-vsr folder> --export <export folder> --auto-avsr <auto_avsr folder> ^
         --ckpt <vsr_*.pth> --feats <feats folder> --models <models folder>

Every path is optional: leave out what you do not have on this machine; it will be reported as "not given".
"""
import argparse
import hashlib
import importlib
import os
import shutil
import sys

rows = []


def add(group, name, ok, detail=""):
    rows.append((group, name, ok, detail))


def have_path(group, name, p, must=()):
    if not p:
        add(group, name, None, "not given")
        return False
    if not os.path.exists(p):
        add(group, name, False, f"not found: {p}")
        return False
    miss = [m for m in must if not os.path.exists(os.path.join(p, m))]
    add(group, name, not miss, p if not miss else f"{p}  (missing inside: {', '.join(miss)})")
    return not miss


def pkg(name, mod=None):
    try:
        m = importlib.import_module(mod or name)
        add("python packages", name, True, getattr(m, "__version__", ""))
        return m
    except Exception as e:                       # noqa: BLE001
        add("python packages", name, False, f"{type(e).__name__}: {str(e)[:70]}")
        return None


def main(a):
    add("python", "version", True, sys.version.split()[0] + "  " + sys.executable)

    # ---- packages for the models
    t = pkg("torch")
    if t is not None:
        add("python packages", "torch CUDA", bool(t.cuda.is_available()),
            t.cuda.get_device_name(0) if t.cuda.is_available() else "no GPU visible (CPU only)")
    for n in ("numpy", "pandas", "sklearn", "joblib"):
        pkg(n)
    # ---- packages for the team's preprocessing
    for n in ("mediapipe", "cv2", "yaml", "pyarrow"):
        pkg(n)
    try:                                          # the repo's views.py uses this older MediaPipe interface
        from mediapipe.python.solutions import face_mesh_connections  # noqa: F401
        add("python packages", "mediapipe lips API", True, "face_mesh_connections found")
    except Exception as e:                        # noqa: BLE001
        add("python packages", "mediapipe lips API", False,
            f"{type(e).__name__}: {str(e)[:60]}  (the repo needs a mediapipe version that still has it)")
    for tool in ("ffmpeg", "ffprobe"):
        p = shutil.which(tool)
        add("tools on PATH", tool, bool(p), p or "not found")

    # ---- repository (raw clip -> mouth crop + lip features)
    repo_ok = have_path("repository", "ramz-urdu-vsr folder", a.repo_root,
                        must=("src/preprocessing/preprocess.py", "src/preprocessing/export.py",
                              "src/preprocessing/inventory.py", "src/preprocessing/segments.py",
                              "src/preprocessing/align.py", "src/preprocessing/landmarks.py",
                              "configs/pipeline.yaml"))
    if repo_ok:
        try:
            import yaml
            cfg = yaml.safe_load(open(os.path.join(a.repo_root, "configs", "pipeline.yaml"), encoding="utf-8"))
            pc = cfg["views"]["mouth_pretrained"]
            ref = pc["reference"]
            ref = ref if os.path.isabs(ref) else os.path.join(a.repo_root, ref)
            if not os.path.isfile(ref):
                add("repository", "auto-AVSR mean-face file", False, f"missing: {ref}  (download: {pc.get('reference_url')})")
            else:
                ok = hashlib.sha256(open(ref, "rb").read()).hexdigest() == pc["reference_sha256"]
                add("repository", "auto-AVSR mean-face file", ok, ref if ok else f"sha256 differs: {ref}")
        except Exception as e:                    # noqa: BLE001
            add("repository", "config readable", False, f"{type(e).__name__}: {str(e)[:80]}")
        # do the team's modules import in THIS Python environment?
        sys.path.insert(0, os.path.join(a.repo_root, "src"))
        for m in ("preprocessing.config", "preprocessing.preprocess", "preprocessing.export",
                  "preprocessing.inventory", "preprocessing.segments", "preprocessing.landmarks"):
            try:
                importlib.import_module(m)
                add("repository imports", m, True)
            except Exception as e:                # noqa: BLE001
                add("repository imports", m, False, f"{type(e).__name__}: {str(e)[:80]}")

    # ---- models and data
    have_path("pretrained encoder", "auto_avsr folder", a.auto_avsr, must=("espnet", "spm/unigram/unigram5000_units.txt"))
    if a.ckpt:
        add("pretrained encoder", "checkpoint .pth", os.path.isfile(a.ckpt),
            f"{os.path.getsize(a.ckpt) / 1e6:.0f} MB  {a.ckpt}" if os.path.isfile(a.ckpt) else f"not found: {a.ckpt}")
    else:
        add("pretrained encoder", "checkpoint .pth", None, "not given")
    have_path("data", "export folder (index.csv, roi, landmarks)", a.export,
              must=("index.csv", "phrases.csv", "roi", "landmarks"))
    if a.feats:
        n = len([f for f in os.listdir(a.feats) if f.endswith(".npy")]) if os.path.isdir(a.feats) else 0
        add("data", "cached encoder features", n > 0, f"{n} files in {a.feats}" if n else f"empty or missing: {a.feats}")
    else:
        add("data", "cached encoder features", None, "not given")
    have_path("trained models", "models folder", a.models,
              must=("A.joblib", "B.pt", "C_tcn.pt", "labels.json", "meta.json"))

    # ---- print
    w = max(len(r[1]) for r in rows)
    last = None
    for g, n, ok, d in rows:
        if g != last:
            print(f"\n[{g}]")
            last = g
        mark = "OK     " if ok else ("-      " if ok is None else "MISSING")
        print(f"  {mark} {n:<{w}}  {d}")

    # ---- verdict
    def good(group, name):
        return any(r[0] == group and r[1] == name and r[2] for r in rows)
    torch_ok = good("python packages", "torch")
    can_train = torch_ok and good("data", "export folder (index.csv, roi, landmarks)") and good("data", "cached encoder features")
    can_encode = torch_ok and good("pretrained encoder", "auto_avsr folder") and good("pretrained encoder", "checkpoint .pth")
    can_pre = repo_ok and all(r[2] for r in rows if r[0] in ("repository imports", "tools on PATH")) and \
        good("repository", "auto-AVSR mean-face file")
    can_models = good("trained models", "models folder")
    print("\nThis machine can:")
    print(f"  train the final models (train_final.py) ......... {'YES' if can_train else 'no'}")
    print(f"  run the pretrained encoder (A and B) ............ {'YES' if can_encode else 'no'}")
    print(f"  preprocess a raw clip (repo code) ............... {'YES' if can_pre else 'no'}")
    print(f"  load the saved models ........................... {'YES' if can_models else 'no'}")
    print(f"  => full end-to-end (raw clip to phrase) ......... "
          f"{'YES' if (can_models and can_encode and can_pre) else 'no (see the MISSING lines above)'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-root")
    ap.add_argument("--export")
    ap.add_argument("--auto-avsr")
    ap.add_argument("--ckpt")
    ap.add_argument("--feats")
    ap.add_argument("--models")
    main(ap.parse_args())
