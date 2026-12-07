"""Stage 1 for architectures A and B: run a FROZEN pretrained Auto-AVSR visual-only model once per clip and
cache per-frame features.   Output: <out>/feats_<name>_<layer>/<clip_id>.npy   (T, D) float32

--layer encoder  : output of the 12-block Conformer encoder, D = 768   (default; the usual choice)
--layer frontend : output of the 3D-conv + ResNet-18 front-end,  D = 512 (lower-level, less tied to English
                   subword targets; worth comparing)

Preprocessing of the stored 96x96 grayscale ROI, taken from auto_avsr/datamodule/transforms.py
(VideoTransform "val"/"test"):  x / 255 -> CenterCrop(88) -> Grayscale -> Normalize(0.421, 0.165).
The model path is taken from auto_avsr/lightning.py:
    x = model.frontend(sample.unsqueeze(0))     # (1, T, 1, 88, 88) -> (1, T, 512)   temporal stride 1
    x = model.proj_encoder(x)                   # -> (1, T, 768)
    enc_feat, _ = model.encoder(x, None)        # -> (1, T, 768)

Usage (Windows, from the folder holding this file):
  python extract_features.py --root "D:\\...\\ramz_export_v1_6b20306" --out feats --name autoavsr_3291h ^
         --repo "D:\\GPU_Projects\\ramz\\auto_avsr" ^
         --ckpt "D:\\GPU_Projects\\ramz\\checkpoints\\vsr_trlrs2lrs3vox2avsp_base.pth" --layer encoder
"""
import argparse
import os
import sys

import numpy as np
import torch

import ramz_common as rc

MEAN, STD, CROP = 0.421, 0.165, 88


def preprocess(roi_u8: np.ndarray) -> torch.Tensor:
    """(T, 96, 96) uint8 -> (1, T, 1, 88, 88) float32, normalised as the pretrained model expects."""
    assert roi_u8.ndim == 3 and roi_u8.shape[1:] == (96, 96) and roi_u8.dtype == np.uint8, roi_u8.shape
    lo = (96 - CROP) // 2                       # CenterCrop(88) of a 96x96 frame -> rows/cols 4:92
    x = roi_u8[:, lo:lo + CROP, lo:lo + CROP].astype(np.float32) / 255.0
    x = (x - MEAN) / STD
    return torch.from_numpy(x)[None, :, None]


def n_output_units(repo_dir: str) -> int:
    """Output dimension of the pretrained model = len(TextTransform().token_list), computed from the
    repo's unit file exactly as TextTransform does ('<blank>' + units + '<eos>')."""
    path = os.path.join(repo_dir, "spm", "unigram", "unigram5000_units.txt")
    units = open(path, encoding="utf8").read().splitlines()
    return 1 + len({u.split()[0] for u in units}) + 1


def build_encoder(repo_dir: str, ckpt_path: str, device: str, layer: str = "encoder"):
    """Return encode(x: (1, T, 1, 88, 88)) -> (T, D) tensor, frozen, eval mode, no grad."""
    assert layer in ("encoder", "frontend"), layer
    sys.path.insert(0, repo_dir)                # the repo uses top-level imports (espnet.*)
    from espnet.nets.pytorch_backend.e2e_asr_conformer import E2E

    odim = n_output_units(repo_dir)
    model = E2E(odim, "video")
    # weights_only=True (the default in recent PyTorch) loads tensors only: safer for a downloaded file
    ckpt = torch.load(ckpt_path, map_location="cpu")
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        ckpt = ckpt["model_state_dict"]
    model.load_state_dict(ckpt, strict=True)    # raises on any key or shape mismatch
    model.eval().to(device)
    for p in model.parameters():
        p.requires_grad_(False)

    @torch.no_grad()
    def encode(x):
        f = model.frontend(x)                   # (1, T, 512)
        if layer == "frontend":
            return f[0]
        f = model.proj_encoder(f)               # (1, T, 768)
        f, _ = model.encoder(f, None)           # (1, T, 768)
        return f[0]

    return encode


def main(a):
    df = rc.load_index(a.root)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)
    encode = build_encoder(a.repo, a.ckpt, device, a.layer)
    out_dir = os.path.join(a.out, f"feats_{a.name}_{a.layer}")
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
            print(f"{i + 1}/{len(df)}  feature shape {f.shape}")
    print(f"done. {len(df)} clips -> {out_dir}  (length mismatches: {warned})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="folder containing index.csv, roi/, landmarks/")
    ap.add_argument("--out", default="feats")
    ap.add_argument("--name", required=True, help="short checkpoint name used in the output folder")
    ap.add_argument("--repo", required=True, help="path to the cloned auto_avsr folder")
    ap.add_argument("--ckpt", required=True, help="path to the downloaded vsr_*.pth file")
    ap.add_argument("--layer", choices=["encoder", "frontend"], default="encoder")
    main(ap.parse_args())
