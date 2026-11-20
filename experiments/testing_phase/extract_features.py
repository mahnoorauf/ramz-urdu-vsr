"""Stage 1 for architectures A and B: run a FROZEN pretrained visual-speech encoder once per clip and
cache the per-frame features.  Output: <out>/feats_<name>/<clip_id>.npy   (T, D) float32.

Model-time preprocessing of the stored 96x96 grayscale ROI (from the export README; confirm against the
encoder repo's own transforms before trusting a result):
    x = roi / 255 ; centre-crop rows/cols 4:92 (88x88) ; x = (x - 0.421) / 0.165
    tensor shape for Auto-AVSR's front end: (B, T, 1, 88, 88)
No random crop and no augmentation here: the encoder is frozen, features are extracted once.

THE ONLY PART YOU MUST COMPLETE is `build_encoder` (below). It has to return a function
    encode(x: torch.FloatTensor (1, T, 1, 88, 88)) -> torch.FloatTensor (T', D)
that runs the pretrained encoder (front-end + encoder blocks, NOT the decoder / CTC head / language
model) in eval mode under no_grad. Check that T' == T (temporal stride 1); the script warns otherwise.

Usage:
  python extract_features.py --root /path/to/export --out feats --name autoavsr_lrs3 \
         --repo /path/to/auto_avsr --ckpt /path/to/vsr_checkpoint
"""
import argparse
import os

import numpy as np
import torch

import ramz_common as rc

MEAN, STD, CROP = 0.421, 0.165, 88


def preprocess(roi_u8: np.ndarray) -> torch.Tensor:
    """(T, 96, 96) uint8 -> (1, T, 1, 88, 88) float32, normalised as the pretrained encoder expects."""
    assert roi_u8.ndim == 3 and roi_u8.shape[1:] == (96, 96) and roi_u8.dtype == np.uint8, roi_u8.shape
    lo = (96 - CROP) // 2
    x = roi_u8[:, lo:lo + CROP, lo:lo + CROP].astype(np.float32) / 255.0
    x = (x - MEAN) / STD
    return torch.from_numpy(x)[None, :, None]


def build_encoder(repo_dir: str, ckpt: str, device: str):
    """TODO (needs the encoder repo). Sketch for Auto-AVSR; adapt to the repo's real class names:

        sys.path.insert(0, repo_dir)
        # import the repo's model class and its config exactly as its own infer script does,
        # build the visual-only model, load `ckpt` (map_location=device), model.eval()
        # then wrap just the visual front-end + encoder:
        def encode(x):
            with torch.no_grad():
                feats = <front-end>(x)          # e.g. the 3D-conv + ResNet front-end
                feats = <encoder>(feats)        # e.g. Conformer encoder, (1, T', D)
            return feats[0]
        return encode
    """
    raise NotImplementedError("Fill in build_encoder() once the encoder repo and checkpoint are available.")


def main(a):
    df = rc.load_index(a.root)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    encode = build_encoder(a.repo, a.ckpt, device)
    out_dir = os.path.join(a.out, f"feats_{a.name}")
    os.makedirs(out_dir, exist_ok=True)
    warned = 0
    for i, cid in enumerate(df.clip_id):
        roi = np.load(os.path.join(a.root, "roi", f"{cid}.npy"))
        x = preprocess(roi).to(device)
        f = encode(x).float().cpu().numpy()
        assert np.isfinite(f).all(), f"non-finite features in {cid}"
        if len(f) != len(roi):
            warned += 1
            if warned <= 3:
                print(f"WARNING {cid}: {len(roi)} frames in, {len(f)} feature steps out")
        np.save(os.path.join(out_dir, f"{cid}.npy"), f)
        if i % 25 == 0:
            print(f"{i + 1}/{len(df)}  feat shape {f.shape}")
    print(f"done. {len(df)} clips -> {out_dir}  (length mismatches: {warned})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default="feats")
    ap.add_argument("--name", required=True, help="short encoder name used in the output folder")
    ap.add_argument("--repo", required=True)
    ap.add_argument("--ckpt", required=True)
    main(ap.parse_args())
