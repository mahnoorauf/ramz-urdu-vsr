"""`ramz export`: grayscale conversion, lip features, and the package itself (shapes, dtypes, labels, no speaker crossing
train / val / test in any fold, nothing forbidden, ROI equal to auto-AVSR's own load transform)."""
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from preprocessing.config import load_config, resolve_path  # noqa: E402
from preprocessing.export import BASE_FEATURES, FORBIDDEN, check_export, lip_features, to_gray  # noqa: E402

CFG = load_config()


def latest_zip():
    z = sorted((p for p in resolve_path(CFG, "exports_dir").glob(f"{CFG['export']['name']}_{CFG['export']['version']}_*.zip")
                if not p.stem.endswith("_mp4")), key=lambda p: p.stat().st_mtime)    # the npy package, never the mp4 one
    if not z:
        pytest.skip("no export package yet (run `ramz export`)")
    return z[-1]


def test_gray_uses_torchvision_weights():
    rgb = np.zeros((1, 2, 2, 3), np.uint8)
    rgb[0, 0, 0] = (255, 0, 0)
    rgb[0, 0, 1] = (0, 255, 0)
    rgb[0, 1, 0] = (0, 0, 255)
    rgb[0, 1, 1] = (100, 150, 200)
    g = to_gray(rgb, CFG["export"]["gray_weights"])
    assert g.dtype == np.uint8 and g[0].tolist() == [[76, 150], [29, 141]]   # 0.2989*255, 0.587*255, 0.114*255, mix


def test_lip_features_are_per_frame_with_first_differences():
    names = [f"lip{i}_{a}" for i in range(3) for a in "xy"] + ["aperture_inner", "aperture_outer", "mouth_width", "yaw"]
    v = np.zeros((4, len(names)), np.float32)
    v[:, names.index("mouth_width")] = [0.5, 0.5, 0.6, 0.6]
    v[:, names.index("aperture_inner")] = [0.0, 0.2, 0.3, 0.1]
    v[:, names.index("aperture_outer")] = 0.4
    f, fn = lip_features(v, names)
    nb = 6 + len(BASE_FEATURES)
    assert f.shape == (4, 2 * nb) and f.dtype == np.float32 and len(fn) == f.shape[1] and "yaw" not in fn
    assert np.allclose(f[:, fn.index("mouth_height_inner")], [0.0, 0.1, 0.18, 0.06])
    assert np.allclose(f[:, fn.index("d_opening_ratio_inner")], [0.0, 0.2, 0.1, -0.2])
    assert all(n.startswith("d_") for n in fn[nb:])


def test_the_package_loads_and_passes_every_check():
    s = check_export(latest_zip(), CFG["splits"]["k"])
    assert s["clips"] > 0 and s["speakers"] > 1


def test_no_forbidden_content_and_speaker_ids_are_not_features():
    with zipfile.ZipFile(latest_zip()) as z:
        names = z.namelist()
        root = names[0].split("/")[0]
        assert not [n for n in names if n.lower().endswith(FORBIDDEN) or "face" in n.split("/")[-2:-1]]
        feats = z.read(f"{root}/landmarks/feature_names.txt").decode("utf-8").split()
        assert not [f for f in feats if "speaker" in f.lower() or f in ("yaw", "pitch", "roll")]
        assert {f"{root}/README.md", f"{root}/index.csv", f"{root}/phrases.csv", f"{root}/classes.json",
                f"{root}/splits/loso_assignments.csv", f"{root}/SHA256SUMS.txt"} <= set(names)


def test_roi_equals_auto_avsr_load_transform_of_the_stored_crop():
    """The README's model-time recipe on the exported gray ROI == auto-AVSR's transform on the Stage 5 RGB crop (up to
    the uint8 rounding of the gray value)."""
    import pandas as pd
    from preprocessing.align import avsr_load_transform
    lc = CFG["views"]["mouth_pretrained"]["load"]
    views = pd.read_parquet(resolve_path(CFG, "manifest_views")).set_index("clip_id")
    vdir = resolve_path(CFG, "processed_dir") / CFG["views"]["dataset_version"] / "views" / "mouth_pretrained"
    with zipfile.ZipFile(latest_zip()) as z:
        root = z.namelist()[0].split("/")[0]
        idx = pd.read_csv(io.BytesIO(z.read(f"{root}/index.csv")))
        for cid in idx.clip_id.head(5):
            roi = np.load(io.BytesIO(z.read(f"{root}/roi/{cid}.npy")))
            vw = views.loc[cid]
            rgb = np.load(vdir / f"{cid}.npy")[int(vw.start_frame):int(vw.end_frame)]
            theirs = avsr_load_transform(rgb, lc)[:, 0]
            off = (96 - lc["crop"]) // 2
            ours = (roi[:, off:off + lc["crop"], off:off + lc["crop"]] / 255.0 - lc["mean"]) / lc["std"]
            assert np.abs(ours - theirs).max() <= 0.5 / 255 / lc["std"] + 1e-6


def test_folds_in_the_index_match_the_frozen_split_files():
    import pandas as pd
    with zipfile.ZipFile(latest_zip()) as z:
        root = z.namelist()[0].split("/")[0]
        idx = pd.read_csv(io.BytesIO(z.read(f"{root}/index.csv"))).set_index("clip_id")
        meta = json.loads(z.read(f"{root}/export_meta.json"))
        kf = pd.read_csv(io.BytesIO(z.read(f"{root}/splits/kfold5_v{meta['splits_version']}.csv")), dtype=str)
        for r in kf.itertuples():
            assert idx.loc[r.clip_id, f"fold{r.fold}"] == r.role
        assert set(kf.dataset_hash) == {meta["dataset_hash"]}


# ----------------------------------------------------------------------------- lossless mp4 package
def test_lossless_mp4_round_trip_on_random_frames(tmp_path):
    """Random noise is the hardest case for a codec: qp 0 must still give back every byte (gray and RGB)."""
    from preprocessing.export import decode_mp4, encode_lossless
    from preprocessing.tools import ToolNotFound, find_tool
    try:
        find_tool("ffmpeg")
    except ToolNotFound:
        pytest.skip("ffmpeg not installed")
    rng = np.random.default_rng(0)
    for folder, shape in (("mouth_pretrained", (9, 96, 96)), ("mouth", (9, 112, 112, 3))):
        arr = rng.integers(0, 256, shape, dtype=np.uint8)
        p = tmp_path / f"{folder}.mp4"
        encode_lossless(arr, folder, p, 25)
        a, b = decode_mp4(p, folder)
        assert np.array_equal(a, arr) and np.array_equal(b, arr), folder


def latest_mp4_zip():
    z = sorted(resolve_path(CFG, "exports_dir").glob(f"{CFG['export']['name']}_{CFG['export']['version']}_*_mp4.zip"),
               key=lambda p: p.stat().st_mtime)
    if not z:
        pytest.skip("no mp4 package yet (run `ramz export --mp4`)")
    return z[-1]


def test_the_mp4_package_loads_and_passes_every_check():
    from preprocessing.export import check_mp4_export
    s = check_mp4_export(latest_mp4_zip(), CFG["splits"]["k"])
    assert s["mp4"] == 2 * s["clips"]


def test_mp4_roi_equals_the_npy_roi():
    """The gray mp4 decodes to exactly the array in roi/<clip_id>.npy of the npy package (for a sample of clips)."""
    import pandas as pd
    from preprocessing.export import decode_mp4
    zn, zm = latest_zip(), latest_mp4_zip()
    with zipfile.ZipFile(zn) as a, zipfile.ZipFile(zm) as b:
        ra, rb = a.namelist()[0].split("/")[0], b.namelist()[0].split("/")[0]
        idx = pd.read_csv(io.BytesIO(b.read(f"{rb}/index.csv")))
        for r in idx.head(8).itertuples():
            p = resolve_path(CFG, "exports_dir") / "_test_tmp.mp4"
            p.write_bytes(b.read(f"{rb}/{r.mp4_mouth_pretrained}"))
            dec, dec_av = decode_mp4(p, "mouth_pretrained")
            p.unlink()
            npy = np.load(io.BytesIO(a.read(f"{ra}/roi/{r.clip_id}.npy")))
            assert np.array_equal(dec, npy) and np.array_equal(dec_av, npy), r.clip_id
