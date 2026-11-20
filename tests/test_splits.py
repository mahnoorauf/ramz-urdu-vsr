"""Stage 7: no leakage between partitions (S13 and his WhatsApp clips included), every clip tested once, withheld phrases
never trained, sticky folds, deterministic search, data-facts-only objective, dataset hash recorded."""
import copy
import csv
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from preprocessing.config import load_config, resolve_path  # noqa: E402
from preprocessing.splits import (SCHEMES, Facts, balanced_search, dataset_hash, latest_frozen, load_dataset,  # noqa: E402
                                  place_new_speakers, withheld_phrases)

CFG = load_config()


def splits(scheme: str) -> pd.DataFrame:
    """The latest frozen version (committed), else the generated file."""
    lf = latest_frozen(CFG, scheme)
    p = lf[1] if lf else resolve_path(CFG, "splits_dir") / f"{scheme}.csv"
    if not p.is_file():
        pytest.skip(f"no {scheme} split yet (run `ramz splits`)")
    df = pd.read_csv(p, dtype=str).fillna("")
    df["scored"] = df.scored == "True"
    return df


@pytest.mark.parametrize("scheme", SCHEMES)
def test_a_speaker_has_exactly_one_role_per_fold(scheme):
    df = splits(scheme)
    roles = df.assign(r=df.role.replace({"excluded": "train"})).groupby(["fold", "speaker_id"]).r.nunique()
    assert (roles == 1).all(), roles[roles > 1]
    assert df.groupby(["fold", "clip_id"]).size().max() == 1                    # a clip appears once per fold


def test_s13_never_trains_in_a_fold_where_he_is_test_or_validation():
    for scheme in ("kfold5", "loso", "novel_phrase"):
        df = splits(scheme)
        for f, g in df.groupby("fold"):
            s13 = g[g.speaker_id == "S13"]
            if (s13.role.isin(["test", "val"])).any():
                assert not (s13.role == "train").any(), (scheme, f)            # none of his clips, WhatsApp included
                wa = s13[s13.source_type == "whatsapp"]
                assert len(wa) == 6 and not wa.scored.any() and set(wa.role) <= {"test", "val"}


def test_whatsapp_is_never_scored_and_qc_fail_never_trains():
    for scheme in ("kfold5", "loso", "novel_phrase"):
        df = splits(scheme)
        assert not df[(df.source_type == "whatsapp") & df.scored].shape[0]
        assert not df[(df.qc_status == "fail") & (df.role == "train")].shape[0]


def test_kfold5_tests_every_clip_and_every_speaker_exactly_once():
    df = splits("kfold5")
    te = df[df.role == "test"]
    assert te.clip_id.is_unique and set(te.clip_id) == set(df.clip_id)
    assert te.groupby("speaker_id").fold.nunique().max() == 1 and df.fold.nunique() == CFG["splits"]["k"]
    assert df[df.role == "val"].groupby("fold").speaker_id.nunique().eq(1).all()          # one validation speaker per fold


def test_no_phrase_is_missing_from_training():
    for scheme in ("kfold5", "loso"):
        df = splits(scheme)
        for f, g in df.groupby("fold"):
            assert set(g[g.role == "train"].phrase_id) == set(df.phrase_id), (scheme, f)


def test_withheld_phrases_never_train_and_their_words_occur_in_training():
    df = splits("novel_phrase")
    held = set(withheld_phrases(CFG))
    assert held == {"P02", "P04", "P30"}
    assert not df[df.phrase_id.isin(held) & df.role.isin(["train", "val"])].scored.any()
    assert df[df.phrase_id.isin(held) & (df.role == "train")].empty
    ph = {r["id"]: r for r in csv.DictReader(resolve_path(CFG, "phrases_csv").open(encoding="utf-8"))}
    assert all(not ph[p]["minimal_pair_group"] for p in held)                   # P17 / P18 stays in normal training
    for f, g in df.groupby("fold"):
        words = {w for p in g[g.role == "train"].phrase_id.unique() for w in ph[p]["roman"].lower().split()}
        for p in held:
            assert set(ph[p]["roman"].lower().split()) <= words, (f, p)


def test_every_row_records_the_current_dataset_hash():
    h = dataset_hash(load_dataset(CFG), CFG)
    for scheme in SCHEMES:
        assert set(splits(scheme).dataset_hash) == {h}, scheme


def test_the_objective_sees_data_facts_only_and_the_search_is_deterministic():
    d = load_dataset(CFG)
    fx = Facts(d, CFG["splits"]["k"], CFG["splits"]["min_train_reps"])
    assert set(vars(fx)) == {"spk", "ph", "k", "min_reps", "cnt", "ncl", "fem", "warn", "tot"}   # no model results
    w = CFG["splits"]["cost"]
    a, b = balanced_search(fx, w, 5, 1337), balanced_search(fx, w, 5, 1337)
    assert a == b


def test_sticky_folds_keep_existing_speakers_and_place_a_new_one():
    d = load_dataset(CFG)
    new = d[d.speaker_id == "S03"].assign(speaker_id="S99", clip_id=lambda x: "n" + x.clip_id.str[1:])
    d2 = pd.concat([d, new], ignore_index=True)
    fx = Facts(d2, CFG["splits"]["k"], CFG["splits"]["min_train_reps"])
    frozen = {s: i % CFG["splits"]["k"] for i, s in enumerate(sorted(d.speaker_id.unique()))}
    folds = place_new_speakers(fx, frozen, CFG["splits"]["cost"])
    assert all(folds[s] == f for s, f in frozen.items()) and "S99" in folds
