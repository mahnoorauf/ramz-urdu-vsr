#!/usr/bin/env python3
"""Turn mouth-crop arrays (crops.npy) into playable videos, so you can SEE what the model sees.

Usage
  python src/preprocessing/play_crops.py data/processed/S01/S01_P01_T1/crops.npy   # one clip
  python src/preprocessing/play_crops.py data/processed                            # every clip under a folder
Options: --scale 4 (zoom, default 4)  --fps 25  --out data/processed/crop_videos  --open (play the result)

Writes <out>/<clip_id>.mp4 (96x96 gray crops enlarged, with the clip id and frame number burned in).
Also writes <out>/contact_sheet.png when given a folder: the middle frame of every clip, for a quick scan.
"""
import argparse, os, sys
from pathlib import Path

import cv2
import numpy as np


def write_video(npy, out_dir, scale, fps):
    a = np.load(npy)  # T x 96 x 96, uint8
    clip = npy.parent.name
    size = a.shape[1] * scale
    path = out_dir / f"{clip}.mp4"
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (size, size))
    for i, f in enumerate(a):
        big = cv2.resize(f, (size, size), interpolation=cv2.INTER_CUBIC)
        big = cv2.cvtColor(big, cv2.COLOR_GRAY2BGR)
        cv2.putText(big, f"{clip}  {i + 1}/{len(a)}", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        vw.write(big)
    vw.release()
    return path, a[len(a) // 2], clip


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path", help="a crops.npy file or a folder containing them")
    ap.add_argument("--scale", type=int, default=4)
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--out", default="data/processed/crop_videos")
    ap.add_argument("--open", action="store_true", help="open the video (or the contact sheet) when done")
    a = ap.parse_args()

    p = Path(a.path)
    files = [p] if p.is_file() else sorted(p.rglob("crops.npy"))
    if not files:
        sys.exit("no crops.npy found")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    mids, last = [], None
    for f in files:
        last, mid, clip = write_video(f, out, a.scale, a.fps)
        mids.append((clip, mid))
        print("wrote", last)
    target = last
    if len(files) > 1:
        cols = min(6, len(mids))
        rows = -(-len(mids) // cols)
        cell = 96 * 2
        sheet = np.zeros((rows * (cell + 20), cols * cell), np.uint8)
        for i, (clip, m) in enumerate(mids):
            r, c = divmod(i, cols)
            y, x = r * (cell + 20), c * cell
            sheet[y + 20: y + 20 + cell, x: x + cell] = cv2.resize(m, (cell, cell), interpolation=cv2.INTER_CUBIC)
            cv2.putText(sheet, clip, (x + 4, y + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, 255, 1)
        target = out / "contact_sheet.png"
        cv2.imwrite(str(target), sheet)
        print("wrote", target)
    if a.open and hasattr(os, "startfile"):
        os.startfile(str(target))


if __name__ == "__main__":
    main()
