"""Materials for the MANUAL baseline: "can general AI chat apps lip-read Urdu?", done by hand in the free
ChatGPT, Claude and Gemini chat apps (no API, no cost).

    python Models_Comparison/prepare_manual.py            # select 30 clips and write Models_Comparison/manual/
    python Models_Comparison/prepare_manual.py --pairs "P01:S05,P02:S05,..."   # use a given phrase -> speaker list
    python Models_Comparison/prepare_manual.py --force    # rebuild (NEW codes: only before any testing started)

What leaves this computer (approved one-time exception to CLAUDE.md hard rule 4, docs/DECISIONS.md D041):
ONLY the mouth crop (data/processed/v1/views/mouth, 112 px, upscaled to 384 px) of 30 clips, trimmed to the speaker's
own lip window. No audio, no face crop, no full frame, no name, no clip id in any file name or file metadata.

Output (git-ignored, Models_Comparison/manual/):
  selection_30.csv             which clip per phrase (no codes: it does not reveal the answer per code)
  clips/Cxx/frames.png         8 mouth frames in a 4x2 grid, numbered 1-8 in time order
  clips/Cxx/video.mp4          the same trimmed mouth crop, silent, 25 fps (for Gemini)
  clips/Cxx/prompt_K2.txt      2 options, true phrase + look-alike partner (only clips whose phrase is in K2_PAIRS)
  prompt_K30.txt               all 30 phrases, letters A..AD in one fixed shuffled order
  noimage_prompt.txt           the same list without any image (guessing control)
  k30_letters.csv              letter -> phrase of prompt_K30.txt (not secret: the prompt shows it)
  answers.csv                  one row per (code, app, condition) to fill in by hand
  key.csv                      THE ANSWERS. Do not open it while testing.
Urdu text comes only from data/metadata/phrases.csv via preprocessing.urdu.official_urdu (hard rule 15).
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
from datetime import date
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / "src"))

from preprocessing.config import load_config, resolve_path  # noqa: E402
from preprocessing.urdu import official_urdu  # noqa: E402

# ----------------------------------------------------------------------------- settings (all in one place)
OUT_DIR = HERE / "manual"
SOURCES = ("pixel", "other_phone", "pilot")   # pilot = the original Pixel pilot clips; WhatsApp is excluded
QC_STATUS = "pass"
N_FRAMES = 8
GRID = (2, 4)                                  # rows, columns of frames.png
SIDE = 384                                     # bicubic upscale of the 112 px mouth view
VIEW = "mouth"
CRF = 18                                       # visually lossless H.264 for video.mp4
APPS = ("chatgpt", "claude", "gemini")
OPTIONAL_APPS = ("gemini_frames",)             # optional: Gemini with frames.png instead of video.mp4 (K30 + K2)
N_NOIMAGE = 5                                  # no-image control repeats per app
# The K2 test uses ONLY these real look-alike pairs (Mahnoor, 2026-11-21). Each phrase -> its partner.
K2_PAIRS = [("P19", "P20"), ("P17", "P18"), ("P13", "P24"), ("P07", "P08"), ("P14", "P18")]
K2_PARTNER = {}
for _a, _b in K2_PAIRS:                        # a phrase in two pairs (P18) keeps its first partner (P17)
    K2_PARTNER.setdefault(_a, _b)
    K2_PARTNER.setdefault(_b, _a)
ANSWER_FIELDS = ["code", "app", "condition", "answer_letter", "confidence", "date", "model_name_shown_in_app", "notes"]
KEY_FIELDS = ["code", "clip_id", "speaker_id", "phrase_id", "roman", "k30_letter",
              "k2_partner_phrase_id", "k2_true_letter", "k2_A_phrase_id", "k2_B_phrase_id"]
# The reply example is a format hint, not a real letter, so no model can copy a valid answer from it.
INTRO = ("These are frames in time order (or a video) of a person's mouth silently saying one of these phrases. "
         "Reply ONLY with the letter and a confidence from 0 to 1, like: <letter>, <confidence>")
NOIMAGE_INTRO = ("There is no image or video. Guess which of these phrases someone is most likely saying. "
                 "Reply ONLY with the letter and a confidence from 0 to 1, like: <letter>, <confidence>")
EXTRA = "The phrases are Urdu. If you are unsure, still pick the single most likely one."


def rng(seed: int, purpose: int) -> np.random.Generator:
    """One independent generator per purpose, so changing one step never reshuffles another."""
    return np.random.default_rng([seed, purpose])


def letters(n: int) -> list[str]:
    out = [chr(65 + i) for i in range(min(n, 26))]
    out += ["A" + chr(65 + i) for i in range(max(0, n - 26))]
    return out


# ----------------------------------------------------------------------------- step 1: selection
def eligible_clips(cfg: dict, script_ids: list[str]) -> pd.DataFrame:
    lab = pd.read_csv(resolve_path(cfg, "labels_csv"))
    qc = pd.read_parquet(resolve_path(cfg, "qc_status"))[["clip_id", "status"]]
    mv = pd.read_parquet(resolve_path(cfg, "manifest_views"))[["clip_id", "source_type", "kind", "start_frame", "end_frame"]]
    d = lab.merge(qc, on="clip_id", how="inner").merge(mv, on="clip_id", how="inner")
    d = d[(d["status"] == QC_STATUS) & d["source_type"].isin(SOURCES) & (d["excluded"] == 0)
          & d["phrase_id"].isin(script_ids)]
    return d.sort_values(["phrase_id", "speaker_id", "take", "clip_id"]).reset_index(drop=True)


def assign_speakers(el: pd.DataFrame, script_ids: list[str], seed: int) -> dict[str, str]:
    """phrase -> speaker, speakers spread as evenly as possible.
    Hungarian assignment of phrases to speaker 'slots' whose cost grows convexly (1, 4, 9, ...): the minimum
    total cost is the most even count per speaker. Equally even solutions are separated by tiny seeded noise."""
    speakers = sorted(el["speaker_id"].unique())
    slots = [(s, k) for s in speakers for k in range(len(script_ids))]
    noise = rng(seed, 1).random((len(script_ids), len(speakers))) * 1e-3
    have = {(p, s) for p, s in zip(el["phrase_id"], el["speaker_id"])}
    big = 1e9
    cost = np.full((len(script_ids), len(slots)), big)
    for i, p in enumerate(script_ids):
        for j, (s, k) in enumerate(slots):
            if (p, s) in have:
                cost[i, j] = (k + 1) ** 2 + noise[i, speakers.index(s)]
    ri, ci = linear_sum_assignment(cost)
    if (cost[ri, ci] >= big).any():
        missing = [script_ids[i] for i, j in zip(ri, ci) if cost[i, j] >= big]
        sys.exit(f"No eligible clip for phrase(s): {', '.join(missing)}")
    return {script_ids[i]: slots[j][0] for i, j in zip(ri, ci)}


def parse_pairs(text: str) -> dict[str, str]:
    out = {}
    for item in text.replace(";", ",").split(","):
        item = item.strip().replace(" ", ":")
        if item:
            p, s = [x.strip().upper() for x in item.split(":") if x.strip()]
            out[p] = s
    return out


def select(el: pd.DataFrame, script_ids: list[str], seed: int, pairs: dict[str, str] | None) -> pd.DataFrame:
    chosen = pairs or assign_speakers(el, script_ids, seed)
    if sorted(chosen) != sorted(script_ids):
        sys.exit(f"--pairs must name exactly one speaker for each of {script_ids[0]}..{script_ids[-1]}")
    g = rng(seed, 2)
    rows = []
    for p in script_ids:
        opts = el[(el["phrase_id"] == p) & (el["speaker_id"] == chosen[p])]
        if opts.empty:
            sys.exit(f"{p} {chosen[p]}: no eligible clip (needs QC {QC_STATUS}, source in {SOURCES})")
        rows.append(opts.iloc[int(g.integers(len(opts)))])  # several takes: one, seeded
    return pd.DataFrame(rows).reset_index(drop=True)


# ----------------------------------------------------------------------------- materials
def load_trimmed(vdir: Path, clip_id: str, s0: int, s1: int) -> np.ndarray:
    arr = np.load(vdir / f"{clip_id}.npy", mmap_mode="r")
    if arr.ndim != 4 or arr.shape[-1] != 3:
        raise ValueError(f"{clip_id}: expected [T,H,W,3] RGB, got {arr.shape}")
    clip = np.asarray(arr[s0:s1])
    if len(clip) < N_FRAMES:
        raise ValueError(f"{clip_id}: lip window has {len(clip)} frames, fewer than {N_FRAMES}")
    return clip


def upscale(frame_rgb: np.ndarray) -> np.ndarray:
    return cv2.resize(frame_rgb, (SIDE, SIDE), interpolation=cv2.INTER_CUBIC)


def frames_png(clip: np.ndarray, path: Path) -> list[int]:
    idx = np.linspace(0, len(clip) - 1, N_FRAMES).round().astype(int).tolist()
    tiles = []
    for n, i in enumerate(idx, 1):
        t = cv2.cvtColor(upscale(clip[i]), cv2.COLOR_RGB2BGR)
        cv2.rectangle(t, (0, 0), (58, 50), (0, 0, 0), -1)
        cv2.putText(t, str(n), (12, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.rectangle(t, (0, 0), (SIDE - 1, SIDE - 1), (255, 255, 255), 2)
        tiles.append(t)
    rows, cols = GRID
    grid = np.concatenate([np.concatenate(tiles[r * cols:(r + 1) * cols], axis=1) for r in range(rows)], axis=0)
    if not cv2.imwrite(str(path), grid):
        raise OSError(f"could not write {path}")
    return idx


def video_mp4(clip: np.ndarray, path: Path, fps: int) -> None:
    """Silent H.264 from raw frames piped to ffmpeg (no audio input exists at all), no metadata copied."""
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{SIDE}x{SIDE}",
           "-r", str(fps), "-i", "-", "-an", "-map_metadata", "-1", "-fflags", "+bitexact",
           "-c:v", "libx264", "-crf", str(CRF), "-preset", "slow", "-pix_fmt", "yuv420p",
           "-movflags", "+faststart", str(path)]
    data = b"".join(np.ascontiguousarray(upscale(f)).tobytes() for f in clip)
    subprocess.run(cmd, input=data, check=True, capture_output=True)


def probe(path: Path) -> dict:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)],
                         capture_output=True, text=True, check=True).stdout
    return json.loads(out)


def check_video(path: Path, n_frames: int, fps: int, secrets: tuple[str, ...]) -> None:
    info = probe(path)
    kinds = [s["codec_type"] for s in info["streams"]]
    if kinds != ["video"]:
        raise RuntimeError(f"{path}: streams {kinds}; expected exactly one video stream and NO audio")
    s = info["streams"][0]
    num, den = (int(x) for x in s["r_frame_rate"].split("/"))
    if abs(num / den - fps) > 1e-6 or int(s.get("nb_frames", n_frames)) != n_frames:
        raise RuntimeError(f"{path}: {s['r_frame_rate']} fps, {s.get('nb_frames')} frames; expected {fps} fps, {n_frames}")
    tags = {**info["format"].get("tags", {}), **s.get("tags", {})}
    leaked = [f"{k}={v}" for k, v in tags.items() if any(x in str(v) for x in secrets)]
    if leaked:
        raise RuntimeError(f"{path}: metadata may reveal the answer: {leaked}")


def option_lines(ids: list[str], labs: list[str], phrases: pd.DataFrame, urdu: dict[str, str]) -> list[str]:
    # Roman first, Urdu last: keeps each line left-to-right when pasted into a chat box
    return [f"{l}. {phrases.loc[p, 'roman']} | {phrases.loc[p, 'english']} | {urdu[p]}" for l, p in zip(labs, ids)]


def write_text(path: Path, lines: list[str]) -> None:
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


HOWTO = """# How to run the chat-app lip-reading test (by hand, free)

Everything you need is in this folder (`Models_Comparison/manual/`). Nothing here is ever committed to git.

## Before you start

1. **Do NOT open `key.csv`** until every answer is written down. It holds the right answers.
2. Open `answers.csv` in Excel. Each row already says `code`, `app` and `condition`. You fill in:
   - `answer_letter`: the letter the app gave (for example `K` or `AB`). If the app refuses or gives no letter, write `REFUSED`.
   - `confidence`: the number the app gave (for example `0.4`). Leave it empty if it gave none.
   - `date`: today, like `2026-11-21`.
   - `model_name_shown_in_app`: the model name the app shows (for example in the model menu at the top).
   - `notes`: anything odd (the app said something instead of a letter, an error, a second try ...).
   Save as **CSV UTF-8** when Excel asks.
3. **One NEW chat for every clip.** Never put two clips in the same chat. The app must not see earlier clips or answers.
4. **Do all K30 rows first** (Parts A to C), then K2 (Part D), then the no-image control (Part E).
5. Upload only the files named below. Do not type anything else about the person or the phrase.
6. Privacy settings (one time per app): turn model training / "improve the model" OFF in the app's settings, and use the
   temporary / incognito chat in every step. If an app has no such option, write that in `notes`.

## Part A: ChatGPT (30 clips, condition K30)

1. Open ChatGPT and switch on **Temporary Chat**.
2. Upload `clips/C01/frames.png`.
3. Open `prompt_K30.txt`, copy ALL of it, paste it into the chat, send.
4. In `answers.csv`, row `C01, chatgpt, K30`: write the letter and the confidence (and date, model name).
5. Start a **new** Temporary Chat. Repeat steps 2-4 for C02, C03 ... C30.

## Part B: Claude (30 clips, condition K30)

1. Open Claude and start an **incognito chat**.
2. Same steps as Part A: upload `clips/Cxx/frames.png`, paste `prompt_K30.txt`, write the answer in row `Cxx, claude, K30`.
3. A **new** incognito chat for every clip.

## Part C: Gemini (30 clips, condition K30)

1. Open Gemini and start a **new chat** (a temporary chat if your Gemini offers one).
2. Upload `clips/Cxx/video.mp4` (the video, NOT frames.png). Paste `prompt_K30.txt`. Send.
3. Write the answer in row `Cxx, gemini, K30`.
4. A **new** chat for every clip.

## Part D: look-alike test (condition K2, only these {n_k2} clips)

Clips: {k2_codes}

For each of these clips and each app (ChatGPT, Claude, Gemini), in a **new** chat:
1. Upload the same file as before (frames.png for ChatGPT and Claude, video.mp4 for Gemini).
2. Paste `clips/Cxx/prompt_K2.txt` (NOT prompt_K30.txt). It has only two options, A and B.
3. Write the answer in row `Cxx, <app>, K2`.

## Part E: no-image control (5 times per app, condition noimage)

This shows what each app guesses when it sees nothing at all.
1. In a **new** chat, upload nothing. Paste `noimage_prompt.txt`. Send.
2. Write the answer in row `N1, <app>, noimage`.
3. Repeat in a new chat each time for N2 ... N5, for ChatGPT, Claude and Gemini.

## Part F (OPTIONAL): Gemini with the frames image (app gemini_frames)

Gemini may look at a video at only about one frame per second, so on these short clips it can see fewer frames than the
other apps. This optional run gives Gemini the same 8-frame image as ChatGPT and Claude.
1. In a **new** Gemini chat, upload `clips/Cxx/frames.png` and paste `prompt_K30.txt`. Write the answer in row `Cxx, gemini_frames, K30`.
2. Optionally also the K2 clips of Part D with frames.png: rows `Cxx, gemini_frames, K2`.
Rows you leave empty are simply not scored.

## When you are done

1. Save `answers.csv`.
2. Run:  `.venv\\Scripts\\python.exe Models_Comparison\\score_manual.py`
3. Read `results/score_report.md`. Now you may open `key.csv`.
"""


def write_howto(out: Path, k2_codes: list[str]) -> None:
    (out / "HOW_TO.md").write_text(HOWTO.format(n_k2=len(k2_codes), k2_codes=", ".join(k2_codes)), encoding="utf-8")


# ----------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--pairs", default="", help='use this phrase->speaker list instead of the even assignment, e.g. "P01:S05,P02:S05,..."')
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    ap.add_argument("--force", action="store_true", help="rebuild although key.csv exists (new codes: old answers become useless)")
    ap.add_argument("--dry-run", action="store_true", help="only print the selection")
    args = ap.parse_args()

    cfg = load_config(args.config)
    seed = int(cfg["seed"])
    fps = int(cfg["decode"]["target_fps"])
    phrases_csv = resolve_path(cfg, "phrases_csv")
    phrases = pd.read_csv(phrases_csv, dtype=str).set_index("id")
    script_ids = sorted(phrases.index[phrases["in_30_phrase_script"] == "1"])
    urdu = official_urdu(phrases_csv)

    el = eligible_clips(cfg, script_ids)
    sel = select(el, script_ids, seed, parse_pairs(args.pairs) if args.pairs else None)
    counts = sel["speaker_id"].value_counts().sort_index()
    print(f"{len(el)} eligible clips; selected {len(sel)}; clips per speaker: "
          + ", ".join(f"{s} {n}" for s, n in counts.items()))
    print("selection:", ", ".join(f"{r.phrase_id} {r.speaker_id}" for r in sel.itertuples()))
    if args.dry_run:
        return

    out = args.out
    if (out / "key.csv").exists() and not args.force:
        sys.exit(f"{out / 'key.csv'} exists: materials are already made (and maybe in use). "
                 "Re-run with --force only if no answers were collected yet.")
    answers_path = out / "answers.csv"
    if answers_path.exists() and args.force:
        filled = [r for r in csv.DictReader(answers_path.open(encoding="utf-8-sig")) if (r.get("answer_letter") or "").strip()]
        if filled:
            sys.exit(f"{answers_path} already has {len(filled)} answers: refusing to rebuild (codes would change). "
                     "Move it away first if you really want new materials.")
    if (out / "clips").exists():
        shutil.rmtree(out / "clips")
    (out / "clips").mkdir(parents=True, exist_ok=True)

    # neutral codes in random order, one fixed shuffled K30 list
    sel = sel.iloc[rng(seed, 3).permutation(len(sel))].reset_index(drop=True)
    sel["code"] = [f"C{i + 1:02d}" for i in range(len(sel))]
    k30_ids = [script_ids[i] for i in rng(seed, 4).permutation(len(script_ids))]
    k30_labs = letters(len(k30_ids))
    k30_letter = dict(zip(k30_ids, k30_labs))
    vdir = resolve_path(cfg, "processed_dir") / cfg["views"]["dataset_version"] / "views" / VIEW

    write_text(out / "prompt_K30.txt", [INTRO, EXTRA, ""] + option_lines(k30_ids, k30_labs, phrases, urdu))
    write_text(out / "noimage_prompt.txt", [NOIMAGE_INTRO, EXTRA, ""] + option_lines(k30_ids, k30_labs, phrases, urdu))
    with (out / "k30_letters.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["letter", "phrase_id"])
        w.writerows(zip(k30_labs, k30_ids))

    g2 = rng(seed, 5)
    key_rows, sel_rows = [], []
    for r in sel.itertuples():
        d = out / "clips" / r.code
        d.mkdir()
        s0, s1 = int(r.start_frame), int(r.end_frame)
        clip = load_trimmed(vdir, r.clip_id, s0, s1)
        idx = frames_png(clip, d / "frames.png")
        video_mp4(clip, d / "video.mp4", fps)
        check_video(d / "video.mp4", len(clip), fps, (r.clip_id, r.phrase_id, r.speaker_id))
        partner = K2_PARTNER.get(r.phrase_id)
        k2 = {}
        if partner:
            pair = [r.phrase_id, partner] if g2.random() < 0.5 else [partner, r.phrase_id]
            write_text(d / "prompt_K2.txt", [INTRO, EXTRA, ""] + option_lines(pair, ["A", "B"], phrases, urdu))
            k2 = {"k2_partner_phrase_id": partner, "k2_true_letter": "AB"[pair.index(r.phrase_id)],
                  "k2_A_phrase_id": pair[0], "k2_B_phrase_id": pair[1]}
        key_rows.append({"code": r.code, "clip_id": r.clip_id, "speaker_id": r.speaker_id, "phrase_id": r.phrase_id,
                         "roman": phrases.loc[r.phrase_id, "roman"], "k30_letter": k30_letter[r.phrase_id], **k2})
        sel_rows.append({"phrase_id": r.phrase_id, "speaker_id": r.speaker_id, "clip_id": r.clip_id, "take": r.take,
                         "source_type": r.source_type, "kind": r.kind, "qc_status": r.status,
                         "start_frame": s0, "end_frame": s1, "n_frames": s1 - s0,
                         "png_frames_in_window": " ".join(str(i) for i in idx)})
        print(f"  {r.code}: {len(clip)} frames, frames.png + video.mp4 (no audio) + "
              + ("prompt_K2.txt" if partner else "no K2 (not in a look-alike pair)"))

    pd.DataFrame(sel_rows).sort_values("phrase_id").to_csv(out / "selection_30.csv", index=False)
    with (out / "key.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=KEY_FIELDS)
        w.writeheader()
        w.writerows(sorted(key_rows, key=lambda x: x["code"]))
    k2_codes = sorted(k["code"] for k in key_rows if k.get("k2_partner_phrase_id"))
    write_howto(out, k2_codes)
    if not answers_path.exists() or args.force:
        rows = [(c, a, "K30") for a in APPS + OPTIONAL_APPS for c in sorted(sel["code"])]
        rows += [(c, a, "K2") for a in APPS + OPTIONAL_APPS for c in k2_codes]
        rows += [(f"N{i}", a, "noimage") for a in APPS for i in range(1, N_NOIMAGE + 1)]  # no image: gemini_frames = gemini
        with answers_path.open("w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=ANSWER_FIELDS)
            w.writeheader()
            w.writerows({"code": c, "app": a, "condition": k} for c, a, k in rows)
    (out / "run_info.json").write_text(json.dumps({
        "made": date.today().isoformat(), "seed": seed, "view": VIEW, "upscale_px": SIDE, "fps": fps,
        "n_clips": len(sel), "pairs_given": bool(args.pairs), "sources": list(SOURCES), "qc_status": QC_STATUS},
        indent=2) + "\n", encoding="utf-8")
    print(f"\nWritten to {out}. key.csv holds the answers: do not open it while testing.")


if __name__ == "__main__":
    main()
