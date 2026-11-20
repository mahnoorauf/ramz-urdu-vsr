"""`ramz export`: a model-ready package for training the phrase classifiers (D039).

data/exports/ramz_export_<version>_<short commit>.zip (git-ignored) contains, per clip in use, TRIMMED to the speaker's
own lip window (Stage 5):
  roi/<clip_id>.npy        uint8 (T, 96, 96) grayscale mouth ROI, 25 fps, auto-AVSR alignment, BEFORE the model-time
                           88 x 88 centre crop and normalisation (constants in README.md)
  landmarks/<clip_id>.npy  float32 (T, F) per-frame lip features (names in landmarks/feature_names.txt); per-frame geometric
                           normalisation only, no dataset-level standardisation
plus index.csv (labels, metadata, one column per kfold5 fold), classes.json, phrases.csv + its Urdu lock, the frozen split
files, LOSO assignments, README.md and SHA256SUMS.txt. NEVER: the face view, raw video, audio, full faces. Speaker IDs are
metadata only, never model features."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import shutil
import subprocess
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .config import REPO_ROOT, config_hash, resolve_path

BASE_FEATURES = ["mouth_width", "mouth_height_outer", "mouth_height_inner", "opening_ratio_inner", "opening_ratio_outer"]


# ----------------------------------------------------------------------------- per-frame features
def to_gray(rgb: np.ndarray, weights) -> np.ndarray:
    """uint8 RGB (T, H, W, 3) -> uint8 (T, H, W) with torchvision's rgb_to_grayscale weights (auto-AVSR's Grayscale)."""
    w = np.asarray(weights, np.float64)
    g = rgb[..., 0] * w[0] + rgb[..., 1] * w[1] + rgb[..., 2] * w[2]
    return np.clip(np.rint(g), 0, 255).astype(np.uint8)


def lip_features(view: np.ndarray, view_names: list[str]) -> tuple[np.ndarray, list[str]]:
    """Per-frame lip features from the Stage 5 `landmarks` view: the 40 lip-contour points in template coordinates (the
    head's similarity transform removes position, rotation and scale per frame; unit = outer eye-corner distance, origin
    = the mouth-crop centre), mouth width / outer and inner height, opening ratios, and the first difference of each
    (frame t minus frame t-1; 0 for the first frame). No dataset-level standardisation."""
    v = np.asarray(view, np.float64)
    ix = {n: i for i, n in enumerate(view_names)}
    lip = [n for n in view_names if n.startswith("lip")]
    width = v[:, ix["mouth_width"]]
    base = np.column_stack([v[:, [ix[n] for n in lip]], width, v[:, ix["aperture_outer"]] * width, v[:, ix["aperture_inner"]] * width,
                            v[:, ix["aperture_inner"]], v[:, ix["aperture_outer"]]])
    names = lip + BASE_FEATURES
    delta = np.vstack([np.zeros((1, base.shape[1])), np.diff(base, axis=0)]) if len(base) else base
    return np.hstack([base, delta]).astype(np.float32), names + [f"d_{n}" for n in names]


# ----------------------------------------------------------------------------- package
def _git_short() -> tuple[str, bool]:
    def git(*a):
        return subprocess.run(["git", *a], cwd=REPO_ROOT, capture_output=True, text=True).stdout.strip()
    return git("rev-parse", "--short=7", "HEAD"), bool(git("status", "--porcelain", "--untracked-files=no"))


def valid_mask(cfg: dict, clip_id: str, vw) -> np.ndarray:
    """True for frames whose landmarks a detector found (Stage 4 detector codes 1 crop / 2 downscaled; 3 interpolated
    and 0 missing are not valid), over the exported (trimmed) frames. Pre-roll frames (D033) were detected fresh."""
    from .landmarks import DET_CROP, DET_FULL
    det = np.load(resolve_path(cfg, "landmarks_dir") / f"{clip_id}.npz")["detector"]
    pre = int(vw.get("preroll_frames", 0) or 0)
    out = []
    for f in range(int(vw.start_frame), int(vw.end_frame)):
        k = f - pre
        out.append(True if k < 0 else bool(k < len(det) and det[k] in (DET_CROP, DET_FULL)))
    return np.array(out, bool)


def build_index(cfg: dict, d, views, qc, folds: dict[int, Any], classes: dict) -> list[dict]:
    """One row per exported clip (metadata only; speaker_id is NEVER a model feature)."""
    import pandas as pd
    from .urdu import official_urdu
    urdu = official_urdu(resolve_path(cfg, "phrases_csv"))
    roman = {r["id"]: r["roman"] for r in csv.DictReader(resolve_path(cfg, "phrases_csv").open(encoding="utf-8"))}
    lab = pd.read_csv(resolve_path(cfg, "labels_csv"), dtype=str).set_index("clip_id")
    rows = []
    for r in d.to_dict("records"):
        cid = r["clip_id"]
        vw = views.loc[cid]
        device = "pixel" if r["source_type"] == "pilot" else r["source_type"]
        q = qc.loc[cid]
        warn = ";".join(x.split(":", 1)[1] for x in str(q.quality_reasons or "").split(";") if x.startswith("warn:"))
        row = {"clip_id": cid, "speaker_id": r["speaker_id"], "gender": r["sex"], "phrase_id": r["phrase_id"],
               "class_id": classes[r["phrase_id"]], "urdu": urdu[r["phrase_id"]], "roman": roman[r["phrase_id"]],
               "take": lab.loc[cid, "take"], "n_frames": int(vw.end_frame - vw.start_frame), "fps": cfg["decode"]["target_fps"],
               "source": "segment" if vw.kind == "segment" else device, "device": device, "qc_status": q.status,
               "qc_warn_reasons": warn, "scored": not (device == "whatsapp" and not cfg["splits"]["whatsapp_in_eval"]),
               "interpolated_frames": int((~valid_mask(cfg, cid, vw)).sum())}
        for f, fd in folds.items():
            row[f"fold{f}"] = fd.get(cid, "")
        rows.append(row)
    return rows


def readme(cfg: dict, meta: dict, n_feat: int, idx: list[dict]) -> str:
    lc = cfg["views"]["mouth_pretrained"]["load"]
    crop = lc["crop"]
    off = int(round((cfg["views"]["mouth_pretrained"]["size"] - crop) / 2))
    spk = sorted({r["speaker_id"] for r in idx})
    fem = sorted({r["speaker_id"] for r in idx if r["gender"] == "female"})
    L = chr(10)
    return L.join([
        f"# Ramz export {meta['version']} ({meta['date']})", "",
        "Model-ready data for the 30-class Urdu phrase classifiers (A: frozen pretrained VSR encoder + SVM, B: the same "
        "encoder + BiGRU, C: lip landmarks + TCN). Made by `ramz export` in the private repo ramz-urdu-vsr.", "",
        "**Privacy.** The ROI images show the mouth area of real people who consented to this project. Keep this package "
        "inside the project team: never upload it to an online service, a public repository or a cloud notebook that is "
        "shared. It contains no full faces, no audio and no raw video. Speaker IDs are anonymous (S01...).", "",
        "## Provenance", "",
        f"- git commit: `{meta['commit']}`" + (" (working tree had uncommitted changes)" if meta["dirty"] else ""),
        f"- preprocessing config hash (Stage 5 views): `{meta['views_config_hash']}`; export config hash: `{meta['export_config_hash']}`",
        f"- dataset manifest hash: `{meta['dataset_hash']}` (clips, speakers, phrases, takes, sources, QC statuses, the "
        "approved Urdu text and the withheld set; the frozen split files carry the same hash)",
        f"- split files: frozen version v{meta['splits_version']}; created {meta['date']}", "",
        "## Contents", "",
        "| path | what | shape / dtype |", "|---|---|---|",
        f"| `roi/<clip_id>.npy` | grayscale mouth ROI, 25 fps, trimmed to the speaker's own lip window | (T, 96, 96) uint8 |",
        f"| `landmarks/<clip_id>.npy` | per-frame lip features (below) | (T, {n_feat}) float32 |",
        "| `landmarks/feature_names.txt` | the feature names, one per line, in column order | text |",
        "| `index.csv` | one row per clip: labels, metadata, `fold0`..`fold4` roles | csv |",
        "| `classes.json` | phrase_id -> class_id (P01..P30 -> 0..29) | json |",
        "| `phrases.csv`, `phrases_urdu.lock.json` | the approved phrase list (Urdu text locked by hash) | csv / json |",
        "| `splits/*_v1.csv` (+ `.json`) | frozen split files: kfold5, loso, novel_phrase, debug (one row per clip and fold, `role`, `scored`) | csv |",
        "| `splits/loso_assignments.csv` | LOSO: fold, test speaker, validation speaker | csv |",
        "| `SHA256SUMS.txt` | checksum of every file | text |", "",
        "T is the same for a clip's ROI and its landmarks (`n_frames` in index.csv).", "",
        "## The ROI (architectures A and B)", "",
        "- Aligned and cropped like auto-AVSR (Ma et al., ICASSP 2023): landmarks mapped to their 68-point mean face "
        "(similarity transform, +/-6 frame smoothing), 96 x 96 patch around the mouth, 25 fps. Converted to grayscale with "
        f"torchvision's weights {cfg['export']['gray_weights']} (R, G, B), rounded to uint8.",
        f"- **Do at model time, exactly:** divide by 255; centre crop {crop} x {crop} (rows/cols {off}:{off + crop}); "
        f"normalise with mean {lc['mean']} and std {lc['std']}. Training: random {crop} x {crop} crop instead of the centre "
        "crop (auto-AVSR also adds time masking; no horizontal flip in their recipe). AV-HuBERT uses the same 88 crop and "
        f"the same mean / std ({lc['mean']} / {lc['std']}).",
        "- The model sees 1 channel: shape (B, T, 1, 88, 88) for auto-AVSR's front end.", "",
        "## The landmark features (architecture C)", "",
        "- Per frame: the 40 lip-contour points (x, y) of MediaPipe's face mesh in TEMPLATE coordinates: a per-frame "
        "similarity transform from the eye corners and nose removes the head's position, rotation and scale (unit = the "
        "distance between the outer eye corners; origin = the mouth-crop centre), so jaw drop and lip shape remain. Then "
        "mouth width, outer and inner mouth height (same unit), the inner and outer opening ratios (height / width), and "
        "the first difference of every one of these (`d_*`: frame t minus frame t-1; 0 at the first frame).",
        f"- {n_feat} features: names in `landmarks/feature_names.txt`.",
        "- **No dataset-level standardisation is applied.** Compute means / stds on the TRAINING clips of each fold only.",
        (f"- Validity: no frame in any exported clip was interpolated or missing (`interpolated_frames` = 0 for every row), "
         "so no mask file is needed." if not any(r["interpolated_frames"] for r in idx) else
         "- Validity: clips with `interpolated_frames` > 0 have `landmarks/<clip_id>_valid.npy` (bool (T,), False = "
         "interpolated or missing landmarks); mask those frames out or weight them down."), "",
        "## Load one clip", "", "```python",
        "import numpy as np, pandas as pd",
        "idx = pd.read_csv('index.csv'); r = idx.iloc[0]",
        f"roi = np.load(f'roi/{{r.clip_id}}.npy')                                  # (T, 96, 96) uint8",
        f"x = (roi[:, {off}:{off + crop}, {off}:{off + crop}] / 255.0 - {lc['mean']}) / {lc['std']}   # model-time crop + normalisation",
        "lm = np.load(f'landmarks/{r.clip_id}.npy'); y = int(r.class_id)        # (T, F) float32; label 0..29",
        "```", "",
        "## index.csv columns", "",
        "`clip_id`, `speaker_id` (metadata only, never a feature), `gender`, `phrase_id`, `class_id`, `urdu` (official text "
        "from phrases.csv), `roman`, `take`, `n_frames`, `fps`, `source` (pixel / other_phone / whatsapp / segment = a "
        "phrase cut from a long other-phone recording), `device` (pixel / other_phone / whatsapp), `qc_status` (pass / warn; "
        "no fail), `qc_warn_reasons`, `scored` (false = never scored in validation or test: the WhatsApp clips), "
        "`interpolated_frames`, `fold0`..`fold4` (train / val / test in the kfold5 split).", "",
        "## Split rules (please follow them)", "",
        "- Speaker-disjoint, always: a speaker is in exactly one role per fold; no speaker crosses train / val / test.",
        "- Main protocol: `kfold5`, 5 folds by speaker. In each fold the `val` speaker is the only data for early stopping, "
        "model selection and hyper-parameter tuning. The `test` speakers are used ONCE, for the final number.",
        "- Clips with `scored = false` (S13's 6 WhatsApp clips) are used for training when S13 trains, but never counted in "
        "validation or test (report them separately as a degraded test set if you like).",
        "- Report **mean +/- std over the 5 folds**, plus the clip-weighted (pooled) accuracy over all scored test clips and "
        "a per-speaker table. For LOSO (13 folds; `splits/loso_v1.csv`) the folds of S04 (1 clip) and S10 (3 clips) are "
        "tiny, so never quote a plain LOSO mean alone.",
        "- `novel_phrase` is for word / character / phoneme models (not the 30-class classifiers); `debug` is a 2-speaker "
        "smoke test.",
        "- Normalisation statistics, PCA, feature scaling (SVM) etc. must be fitted on the training clips of each fold only.", "",
        "## Known limitations", "",
        f"- {len(idx)} clips from {len(spk)} speakers ({len(fem)} female, {len(spk) - len(fem)} male). Small: expect large "
        "fold-to-fold variance.",
        "- **Gender = device:** all women were recorded on the other phone and all men on the Pixel, so a gender effect "
        "cannot be separated from a device effect in this data.",
        "- P10 has only 2 clips and P27 only 3 in the whole dataset, so they have fewer than 3 training clips in several folds.",
        "- The 540-clip 12 / 2 / 4 speaker split in our architecture document cannot be used until more data is recorded; "
        "use the speaker k-fold above.",
        "- 10 clips have QC warnings (8 low lip motion, 2 blur); they stay in training (see `qc_warn_reasons`).",
        "- Labels: approved by Mahnoor; 112 Whisper-assisted labels are still to be re-checked with Whisper large-v3 on "
        "the lab PC.", ""]) + L


def build_export(cfg: dict) -> Path:
    import pandas as pd
    from .splits import dataset_hash, load_dataset
    from .views import HASH_SECTIONS as VIEW_SECTIONS, hash_cfg, views_dir
    ec = cfg["export"]
    d = load_dataset(cfg)
    h = dataset_hash(d, cfg)
    fz = resolve_path(cfg, "splits_frozen_dir")
    sv = ec["splits_version"]
    kf_meta = json.loads((fz / f"kfold5_v{sv}.json").read_text(encoding="utf-8"))
    if kf_meta["dataset_hash"] != h:
        raise ValueError(f"the data changed since splits v{sv} (hash {kf_meta['dataset_hash']} -> {h}): regenerate and approve new splits first")
    views = pd.read_parquet(resolve_path(cfg, "manifest_views")).set_index("clip_id")
    qc = pd.read_parquet(resolve_path(cfg, "qc_status")).set_index("clip_id")
    classes = json.loads((resolve_path(cfg, "encodings_dir") / "classes.json").read_text(encoding="utf-8"))
    kf = pd.read_csv(fz / f"kfold5_v{sv}.csv", dtype=str)
    folds = {int(f): dict(zip(g.clip_id, g.role)) for f, g in kf.groupby("fold")}
    commit, dirty = _git_short()
    stamp = datetime.now(timezone.utc)
    name = f"{ec['name']}_{ec['version']}_{commit}"
    out_dir = resolve_path(cfg, "exports_dir")
    stage = out_dir / f".{name}.tmp"
    if stage.exists():
        shutil.rmtree(stage)
    (stage / "roi").mkdir(parents=True)
    (stage / "landmarks").mkdir()
    (stage / "splits").mkdir()
    vdir = views_dir(cfg)
    feat_names = None
    for r in d.itertuples():
        vw = views.loc[r.clip_id]
        s0, s1 = int(vw.start_frame), int(vw.end_frame)
        roi = np.load(vdir / ec["roi_view"] / f"{r.clip_id}.npy", mmap_mode="r")[s0:s1]
        np.save(stage / "roi" / f"{r.clip_id}.npy", to_gray(np.asarray(roi), ec["gray_weights"]))
        meta = json.loads((vdir / "_meta" / f"{r.clip_id}.json").read_text(encoding="utf-8"))
        lv = np.load(vdir / "landmarks" / f"{r.clip_id}.npy")[s0:s1]
        feats, names = lip_features(lv, meta["landmark_features"])
        if feat_names is None:
            feat_names = names
        assert names == feat_names
        np.save(stage / "landmarks" / f"{r.clip_id}.npy", feats)
        vm = valid_mask(cfg, r.clip_id, vw)
        if not vm.all():
            np.save(stage / "landmarks" / f"{r.clip_id}_valid.npy", vm)
    (stage / "landmarks" / "feature_names.txt").write_text(chr(10).join(feat_names) + chr(10), encoding="utf-8")
    idx = build_index(cfg, d, views, qc, folds, classes)
    pd.DataFrame(idx).to_csv(stage / "index.csv", index=False, encoding="utf-8", lineterminator=chr(10))
    (stage / "classes.json").write_text(json.dumps(classes, indent=2), encoding="utf-8")
    shutil.copy2(resolve_path(cfg, "phrases_csv"), stage / "phrases.csv")
    shutil.copy2(resolve_path(cfg, "phrases_lock"), stage / "phrases_urdu.lock.json")
    for p in sorted(fz.glob(f"*_v{sv}.*")):
        shutil.copy2(p, stage / "splits" / p.name)
    lm = json.loads((fz / f"loso_v{sv}.json").read_text(encoding="utf-8"))
    loso = pd.read_csv(fz / f"loso_v{sv}.csv", dtype=str)
    rows = [{"fold": int(f), "test_speaker": g[g.role == "test"].speaker_id.iloc[0], "val_speaker": g[g.role == "val"].speaker_id.iloc[0]}
            for f, g in loso.groupby(loso.fold.astype(int))]
    pd.DataFrame(rows).to_csv(stage / "splits" / "loso_assignments.csv", index=False, lineterminator=chr(10))
    meta = {"version": ec["version"], "date": stamp.strftime("%Y-%m-%d"), "commit": commit, "dirty": dirty,
            "views_config_hash": config_hash(hash_cfg(cfg), VIEW_SECTIONS), "export_config_hash": config_hash(cfg, ("export",)),
            "dataset_hash": h, "splits_version": sv}
    (stage / "README.md").write_text(readme(cfg, meta, len(feat_names), idx), encoding="utf-8")
    (stage / "export_meta.json").write_text(json.dumps({**meta, "clips": len(idx), "features": len(feat_names),
                                                        "created": stamp.isoformat(timespec="seconds")}, indent=2), encoding="utf-8")
    files = sorted(p for p in stage.rglob("*") if p.is_file())
    sums = [f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(stage).as_posix()}" for p in files]
    (stage / "SHA256SUMS.txt").write_text(chr(10).join(sums) + chr(10), encoding="utf-8")
    zpath = out_dir / f"{name}.zip"
    with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for p in sorted(q for q in stage.rglob("*") if q.is_file()):
            z.write(p, f"{name}/{p.relative_to(stage).as_posix()}")
    shutil.rmtree(stage)
    return zpath


FORBIDDEN = (".mp4", ".mov", ".avi", ".mkv", ".wav", ".mp3", ".m4a", ".png", ".jpg", ".jpeg")


def check_export(zpath: Path, k: int) -> dict[str, Any]:
    """Load the package back and verify it (used by `ramz export` and tests/test_export.py)."""
    import pandas as pd
    out: dict[str, Any] = {}
    with zipfile.ZipFile(zpath) as z:
        names = z.namelist()
        root = names[0].split("/")[0]
        assert not [n for n in names if n.lower().endswith(FORBIDDEN) or "/face/" in n or "/audio/" in n], "forbidden content"
        idx = pd.read_csv(io.BytesIO(z.read(f"{root}/index.csv")), dtype={"take": str})
        feat = z.read(f"{root}/landmarks/feature_names.txt").decode("utf-8").split()
        classes = json.loads(z.read(f"{root}/classes.json"))
        for r in idx.itertuples():
            roi = np.load(io.BytesIO(z.read(f"{root}/roi/{r.clip_id}.npy")))
            lm = np.load(io.BytesIO(z.read(f"{root}/landmarks/{r.clip_id}.npy")))
            assert roi.dtype == np.uint8 and roi.shape == (r.n_frames, 96, 96), (r.clip_id, roi.shape)
            assert lm.dtype == np.float32 and lm.shape == (r.n_frames, len(feat)) and np.isfinite(lm).all(), r.clip_id
            assert classes[r.phrase_id] == r.class_id
        for f in range(k):
            col = idx[f"fold{f}"]
            roles = idx.assign(role=col.replace({"excluded": "train"})).groupby("speaker_id").role.nunique()
            assert (roles == 1).all(), f"fold {f}: a speaker crosses train / val / test"
            assert set(col) <= {"train", "val", "test", "excluded"} and (col == "val").any() and (col == "test").any()
        assert not idx[idx.device == "whatsapp"].scored.any()
        assert sorted(idx.class_id.unique()) == list(range(len(classes)))
        out.update(clips=len(idx), speakers=idx.speaker_id.nunique(), features=len(feat), files=len(names),
                   frames=int(idx.n_frames.sum()), size_mb=round(zpath.stat().st_size / 2**20, 1), root=root)
    return out


# ----------------------------------------------------------------------------- lossless mp4 variant
MP4_VIEWS = {   # folder -> (Stage 5 view, ffmpeg input pix_fmt, encoder, encoder pix_fmt, decode format, frame shape)
    "mouth_pretrained": ("mouth_pretrained", "gray", "libx264", "gray", "gray", (96, 96)),
    "mouth": ("mouth", "rgb24", "libx264rgb", "rgb24", "rgb24", (112, 112, 3)),
}


def mp4_name(clip_id: str, speaker_id: str, phrase_id: str) -> str:
    return f"{clip_id}_{speaker_id}_{phrase_id}.mp4"


def encode_lossless(frames: np.ndarray, folder: str, path: Path, fps: int) -> None:
    """Mathematically lossless H.264 (qp 0, High 4:4:4 Predictive): gray -> libx264 4:0:0 tagged full range;
    RGB -> libx264rgb (no RGB->YUV conversion, which would round). Raw frames are piped in; nothing else is written."""
    from .tools import find_tool
    _, pin, codec, pout, _, _ = MP4_VIEWS[folder]
    H, W = frames.shape[1:3]
    cmd = [find_tool("ffmpeg"), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", pin, "-s", f"{W}x{H}", "-framerate", str(fps),
           "-i", "-", "-c:v", codec, "-qp", "0", "-preset", "veryslow", "-pix_fmt", pout]
    if pout == "gray":
        cmd += ["-color_range", "pc", "-x264-params", "fullrange=on"]
    cmd += ["-movflags", "+faststart", str(path)]
    subprocess.run(cmd, input=np.ascontiguousarray(frames).tobytes(), check=True)


def decode_mp4(path: Path, folder: str) -> tuple[np.ndarray, np.ndarray]:
    """(frames decoded by ffmpeg, frames decoded by PyAV): both must equal the stored array."""
    import av
    from .tools import find_tool
    fmt, shape = MP4_VIEWS[folder][4], MP4_VIEWS[folder][5]
    out = subprocess.run([find_tool("ffmpeg"), "-v", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", fmt,
                          "-fps_mode", "passthrough", "-"], capture_output=True, check=True).stdout
    a = np.frombuffer(out, np.uint8).reshape((-1,) + shape)
    with av.open(str(path)) as c:
        b = np.stack([f.to_ndarray(format=fmt) for f in c.decode(video=0)])
    return a, b


def readme_mp4(cfg: dict, meta: dict, idx: list[dict]) -> str:
    lc = cfg["views"]["mouth_pretrained"]["load"]
    crop = lc["crop"]
    off = int(round((cfg["views"]["mouth_pretrained"]["size"] - crop) / 2))
    spk = sorted({r["speaker_id"] for r in idx})
    fem = sorted({r["speaker_id"] for r in idx if r["gender"] == "female"})
    L = chr(10)
    return L.join([
        f"# Ramz export {meta['version']}, lossless mp4 ({meta['date']})", "",
        "The same trimmed clips as the npy package (roi/*.npy), stored as LOSSLESS H.264 mp4 for the private Drive. "
        "Decoding a file gives back exactly the stored pixels: checked for every file with ffmpeg and PyAV before zipping.", "",
        "**Privacy.** The videos show the mouth area of real people who consented to this project. Keep them inside the project "
        "team (private Drive only): never upload them to an online service, a public repository or a shared notebook. No full "
        "faces, no audio. Speaker IDs are anonymous and are metadata only, never a model feature.", "",
        "## Provenance", "",
        f"- git commit: `{meta['commit']}`" + (" (working tree had uncommitted changes)" if meta["dirty"] else ""),
        f"- preprocessing config hash (Stage 5 views): `{meta['views_config_hash']}`; export config hash: `{meta['export_config_hash']}`",
        f"- dataset manifest hash: `{meta['dataset_hash']}`; split files: frozen v{meta['splits_version']}", "",
        "## Contents", "",
        "| path | what | decoded shape / dtype |", "|---|---|---|",
        "| `mouth_pretrained/<clip_id>_<speaker_id>_<phrase_id>.mp4` | gray mouth ROI, auto-AVSR alignment, 96 x 96, 25 fps; "
        "identical to `roi/<clip_id>.npy` of the npy package | (T, 96, 96) uint8 |",
        "| `mouth/<clip_id>_<speaker_id>_<phrase_id>.mp4` | our 112 x 112 RGB mouth view (template alignment), 25 fps | (T, 112, 112, 3) uint8 |",
        "| `index.csv` | one row per clip: labels, metadata, `fold0`..`fold4` roles, `mp4_mouth_pretrained`, `mp4_mouth` | csv |",
        "| `classes.json`, `phrases.csv`, `phrases_urdu.lock.json` | class ids (P01..P30 -> 0..29) and the approved phrases | json / csv |",
        "| `splits/` | frozen split files (kfold5, loso, novel_phrase, debug) and `loso_assignments.csv` | csv |",
        "| `SHA256SUMS.txt`, `export_meta.json` | checksums, provenance | text / json |", "",
        "No face view, no audio, no raw video.", "",
        "## Codec (why it is lossless)", "",
        "- `mouth_pretrained`: H.264 High 4:4:4 Predictive, `libx264 -qp 0`, monochrome (4:0:0), tagged full range (0-255).",
        "- `mouth`: H.264 High 4:4:4 Predictive, `libx264rgb -qp 0`: RGB is coded directly, because converting RGB to YUV "
        "would round the pixels.",
        "- qp 0 is the mathematically lossless mode of H.264. The files need a decoder that supports the 4:4:4 profile "
        "(ffmpeg, PyAV, VLC; not every phone or browser).", "",
        "## Load one clip into a uint8 array", "", "```python",
        "import av, numpy as np",
        "def load(path, fmt):   # fmt='gray' -> (T, 96, 96); fmt='rgb24' -> (T, 112, 112, 3)",
        "    with av.open(path) as c:",
        "        return np.stack([f.to_ndarray(format=fmt) for f in c.decode(video=0)])",
        "roi = load('mouth_pretrained/<clip_id>_<speaker_id>_<phrase_id>.mp4', 'gray')   # uint8, equal to roi/<clip_id>.npy",
        "```", "",
        "Without PyAV: `ffmpeg -i FILE -f rawvideo -pix_fmt gray -` (or `rgb24`), then `np.frombuffer(...).reshape(-1, 96, 96)`. "
        "Never judge pixel values from a video player's screenshot: players rescale and colour-convert for display.", "",
        "## Model-time steps (architectures A and B, mouth_pretrained)", "",
        f"Divide by 255; centre crop {crop} x {crop} (rows/cols {off}:{off + crop}); normalise with mean {lc['mean']} and std "
        f"{lc['std']} (auto-AVSR and AV-HuBERT use the same constants). Training: random {crop} crop instead of the centre crop.", "",
        "## Split rules", "",
        "Speaker-disjoint in every fold; tune only on the `val` speaker; use the `test` speakers once; clips with `scored = false` "
        "(S13's WhatsApp clips) train but are never scored; report mean +/- std over the 5 folds plus the clip-weighted accuracy "
        "and a per-speaker table (the LOSO folds of S04 and S10 are tiny). Fit any normalisation or scaling on training clips only.", "",
        "## Known limitations", "",
        f"- {len(idx)} clips from {len(spk)} speakers ({len(fem)} female, {len(spk) - len(fem)} male).",
        "- Gender = device: all women were recorded on the other phone and all men on the Pixel.",
        "- P10 has only 2 clips and P27 only 3 in the whole dataset.",
        "- The 540-clip 12 / 2 / 4 split in our architecture document cannot be used until more data is recorded.", ""]) + L


def build_mp4_export(cfg: dict) -> Path:
    """Lossless mp4 package. Every file is decoded back (ffmpeg and PyAV) and compared with the stored array BEFORE the
    zip is written; any mismatch stops the export and no zip is written."""
    import pandas as pd
    from .splits import dataset_hash, load_dataset
    from .views import HASH_SECTIONS as VIEW_SECTIONS, hash_cfg, views_dir
    ec = cfg["export"]
    fps = cfg["decode"]["target_fps"]
    d = load_dataset(cfg)
    h = dataset_hash(d, cfg)
    fz = resolve_path(cfg, "splits_frozen_dir")
    sv = ec["splits_version"]
    if json.loads((fz / f"kfold5_v{sv}.json").read_text(encoding="utf-8"))["dataset_hash"] != h:
        raise ValueError("the data changed since the frozen splits: regenerate and approve new splits first")
    views = pd.read_parquet(resolve_path(cfg, "manifest_views")).set_index("clip_id")
    qc = pd.read_parquet(resolve_path(cfg, "qc_status")).set_index("clip_id")
    classes = json.loads((resolve_path(cfg, "encodings_dir") / "classes.json").read_text(encoding="utf-8"))
    kf = pd.read_csv(fz / f"kfold5_v{sv}.csv", dtype=str)
    folds = {int(f): dict(zip(g.clip_id, g.role)) for f, g in kf.groupby("fold")}
    commit, dirty = _git_short()
    stamp = datetime.now(timezone.utc)
    name = f"{ec['name']}_{ec['version']}_{commit}_mp4"
    out_dir = resolve_path(cfg, "exports_dir")
    stage = out_dir / f".{name}.tmp"
    if stage.exists():
        shutil.rmtree(stage)
    for f in list(MP4_VIEWS) + ["splits"]:
        (stage / f).mkdir(parents=True)
    vdir = views_dir(cfg)
    idx = build_index(cfg, d, views, qc, folds, classes)
    problems = []
    for row in idx:
        vw = views.loc[row["clip_id"]]
        s0, s1 = int(vw.start_frame), int(vw.end_frame)
        fn = mp4_name(row["clip_id"], row["speaker_id"], row["phrase_id"])
        for folder, spec in MP4_VIEWS.items():
            arr = np.load(vdir / spec[0] / f"{row['clip_id']}.npy")[s0:s1]
            if folder == "mouth_pretrained":
                arr = to_gray(arr, ec["gray_weights"])
            p = stage / folder / fn
            encode_lossless(arr, folder, p, fps)
            a, b = decode_mp4(p, folder)
            ok_a = a.shape == arr.shape and np.array_equal(a, arr)
            ok_b = b.shape == arr.shape and np.array_equal(b, arr)
            if not (ok_a and ok_b):
                problems.append(f"{folder}/{fn}: decoded {a.shape} / {b.shape} vs stored {arr.shape}, identical {ok_a} / {ok_b}")
            row[f"mp4_{folder}"] = f"{folder}/{fn}"
    if problems:
        shutil.rmtree(stage)
        raise ValueError("NOT lossless, no zip written: " + "; ".join(problems[:5]) + (f" (+{len(problems) - 5} more)" if len(problems) > 5 else ""))
    pd.DataFrame(idx).to_csv(stage / "index.csv", index=False, encoding="utf-8", lineterminator=chr(10))
    (stage / "classes.json").write_text(json.dumps(classes, indent=2), encoding="utf-8")
    shutil.copy2(resolve_path(cfg, "phrases_csv"), stage / "phrases.csv")
    shutil.copy2(resolve_path(cfg, "phrases_lock"), stage / "phrases_urdu.lock.json")
    for p in sorted(fz.glob(f"*_v{sv}.*")):
        shutil.copy2(p, stage / "splits" / p.name)
    loso = pd.read_csv(fz / f"loso_v{sv}.csv", dtype=str)
    pd.DataFrame([{"fold": int(f), "test_speaker": g[g.role == "test"].speaker_id.iloc[0], "val_speaker": g[g.role == "val"].speaker_id.iloc[0]}
                  for f, g in loso.groupby(loso.fold.astype(int))]).to_csv(stage / "splits" / "loso_assignments.csv", index=False, lineterminator=chr(10))
    meta = {"version": ec["version"], "date": stamp.strftime("%Y-%m-%d"), "commit": commit, "dirty": dirty,
            "views_config_hash": config_hash(hash_cfg(cfg), VIEW_SECTIONS), "export_config_hash": config_hash(cfg, ("export",)),
            "dataset_hash": h, "splits_version": sv}
    (stage / "README.md").write_text(readme_mp4(cfg, meta, idx), encoding="utf-8")
    (stage / "export_meta.json").write_text(json.dumps({**meta, "clips": len(idx), "format": "lossless mp4 (H.264 qp 0)",
                                                        "verified_identical": "every file, ffmpeg and PyAV",
                                                        "created": stamp.isoformat(timespec="seconds")}, indent=2), encoding="utf-8")
    files = sorted(p for p in stage.rglob("*") if p.is_file())
    (stage / "SHA256SUMS.txt").write_text(chr(10).join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(stage).as_posix()}"
                                                       for p in files) + chr(10), encoding="utf-8")
    zpath = out_dir / f"{name}.zip"
    with zipfile.ZipFile(zpath, "w") as z:
        for p in sorted(q for q in stage.rglob("*") if q.is_file()):
            z.write(p, f"{name}/{p.relative_to(stage).as_posix()}",
                    compress_type=zipfile.ZIP_STORED if p.suffix == ".mp4" else zipfile.ZIP_DEFLATED)
    shutil.rmtree(stage)
    return zpath


def check_mp4_export(zpath: Path, k: int) -> dict[str, Any]:
    """Re-open the zip: every listed mp4 present and decoding to the frame count in index.csv, folds speaker-disjoint,
    nothing forbidden (no face view, audio, raw video)."""
    import tempfile
    import pandas as pd
    with zipfile.ZipFile(zpath) as z:
        names = z.namelist()
        root = names[0].split("/")[0]
        assert not [n for n in names if "/face/" in n or n.lower().endswith((".wav", ".mp3", ".m4a", ".png", ".jpg"))]
        assert not [n for n in names if n.endswith(".mp4") and n.split("/")[1] not in MP4_VIEWS]
        idx = pd.read_csv(io.BytesIO(z.read(f"{root}/index.csv")))
        with tempfile.TemporaryDirectory() as td:
            for r in idx.itertuples():
                for folder in MP4_VIEWS:
                    rel = getattr(r, f"mp4_{folder}")
                    assert rel == f"{folder}/{mp4_name(r.clip_id, r.speaker_id, r.phrase_id)}"
                    p = Path(td) / "x.mp4"
                    p.write_bytes(z.read(f"{root}/{rel}"))
                    a, _ = decode_mp4(p, folder)
                    assert len(a) == r.n_frames and a.shape[1:] == MP4_VIEWS[folder][5], (rel, a.shape)
        for f in range(k):
            roles = idx.assign(role=idx[f"fold{f}"].replace({"excluded": "train"})).groupby("speaker_id").role.nunique()
            assert (roles == 1).all()
        n_mp4 = sum(n.endswith(".mp4") for n in names)
    return {"clips": len(idx), "mp4": n_mp4, "files": len(names), "size_mb": round(zpath.stat().st_size / 2**20, 1), "root": root}


def run(cfg: dict, args) -> int:
    if getattr(args, "mp4", False):
        zpath = build_mp4_export(cfg)
        s = check_mp4_export(zpath, cfg["splits"]["k"])
        print(f"[export] {zpath} ({s['size_mb']} MB): {s['clips']} clips, {s['mp4']} lossless mp4 (every one decoded back "
              f"byte-identical with ffmpeg and PyAV), {s['files']} files; checks passed")
        return 0
    zpath = build_export(cfg)
    s = check_export(zpath, cfg["splits"]["k"])
    print(f"[export] {zpath} ({s['size_mb']} MB): {s['clips']} clips, {s['speakers']} speakers, {s['frames']} frames, "
          f"{s['features']} landmark features, {s['files']} files; checks passed")
    return 0
