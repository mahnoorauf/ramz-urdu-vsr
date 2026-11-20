"""Ask GPT, Claude, Llama and Gemini to read Urdu phrases from SILENT videos, then score them.

Closed-set task, the same one Ramz solves: the model sees one silent clip and must pick ONE phrase from a fixed
candidate list (data/metadata/phrases.csv). Its answer is scored against the human label.

    # put the clips in Models_Comparison/videos/ (name them P08_xxx.mp4, or fill videos/labels.csv)
    python Models_Comparison/compare_models.py --dry-run                      # test everything, no keys, no uploads
    python Models_Comparison/compare_models.py --confirm-upload --limit 3     # tiny real run
    python Models_Comparison/compare_models.py --confirm-upload               # all clips, all models with keys
    python Models_Comparison/compare_models.py --metrics-only                 # re-score saved predictions

Read Models_Comparison/README.md first: it explains what is sent where, and why you must pass --confirm-upload.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))

import metrics as M  # noqa: E402
import providers as P  # noqa: E402

PRED_FIELDS = ["provider", "model", "file", "speaker", "truth_id", "truth_roman", "pred_id", "pred_roman",
               "confidence", "valid", "latency_s", "in_tokens", "out_tokens", "error", "raw_reply"]
GEMINI_INLINE_LIMIT_MB = 18.0
MAX_FAIL_STREAK = 2  # consecutive failed calls before a provider is skipped for the rest of the run


# ----------------------------------------------------------------------------- setup helpers
def load_env(path: Path) -> None:
    """Tiny .env reader (KEY=value lines). Values already in the environment win."""
    import os
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def load_candidates(phrases_csv: Path, which: str) -> list[dict]:
    rows = list(csv.DictReader(phrases_csv.open(encoding="utf-8-sig")))
    if which == "script":
        rows = [r for r in rows if r.get("in_30_phrase_script") == "1"]
    elif which == "recorded":
        rows = [r for r in rows if r.get("recorded") == "1"]
    if not rows:
        sys.exit(f"No candidate phrases found in {phrases_csv} for --candidates {which}")
    return rows


VIDEO_EXT = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}


def load_clips(labels_csv: Path, video_dir: Path, by_id: dict, dry_run: bool, allow_unlabeled: bool = False) -> list[dict]:
    """Which clip says which phrase. The label always comes from a human, never from a guess:
    1. a labels CSV (columns file, speaker, phrase_id), or
    2. the clip's file name, if it starts with the phrase id, for example P08_clip1.mp4 or P08-ali.mov."""
    rows = []
    if labels_csv.exists():
        rows = [{"file": r["file"], "speaker": r.get("speaker", ""), "phrase_id": r["phrase_id"]}
                for r in csv.DictReader(labels_csv.open(encoding="utf-8-sig"))]
    elif video_dir.exists():
        for f in sorted(video_dir.iterdir()):
            m = re.match(r"(P\d{2})[_\-]", f.name.upper())
            if f.suffix.lower() in VIDEO_EXT and m:
                rows.append({"file": f.name, "speaker": "", "phrase_id": m.group(1)})
        print(f"  no labels file at {labels_csv}; read phrase ids from file names")
    if allow_unlabeled and video_dir.exists():  # clips with no label yet: the models still answer, scoring waits for a human label
        known = {r["file"] for r in rows}
        rows += [{"file": f.name, "speaker": "", "phrase_id": ""} for f in sorted(video_dir.iterdir())
                 if f.suffix.lower() in VIDEO_EXT and f.name not in known]
    clips, skipped = [], []
    for r in rows:
        pid = r["phrase_id"]
        path = video_dir / r["file"]
        if pid and pid not in by_id:
            skipped.append(f"{r['file']}: phrase {pid} is not in the candidate list")
        elif not dry_run and not path.exists():
            skipped.append(f"{r['file']}: video not found in {video_dir}")
        else:
            clips.append({"file": r["file"], "speaker": r["speaker"], "truth_id": pid, "path": path})
    for s_ in skipped:
        print("  skipped", s_)
    return clips


def ffprobe_duration(path: Path) -> float:
    try:
        out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
                             capture_output=True, text=True, check=True).stdout.strip()
        return float(out)
    except Exception:
        return 3.0


def extract_frames(path: Path, n: int, max_side: int) -> list[bytes]:
    """n evenly spaced JPEG frames, audio ignored. Temporary files are deleted straight away."""
    dur = max(ffprobe_duration(path), 0.5)
    with tempfile.TemporaryDirectory() as tmp:
        cmd = ["ffmpeg", "-v", "error", "-i", str(path), "-an",
               "-vf", f"fps={n / dur:.5f},scale=w='min(iw,{max_side})':h=-2",
               "-frames:v", str(n), "-q:v", "3", str(Path(tmp) / "f_%02d.jpg")]
        subprocess.run(cmd, check=True, capture_output=True)
        return [p.read_bytes() for p in sorted(Path(tmp).glob("f_*.jpg"))]


def has_audio(path: Path) -> bool:
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=codec_type",
                          "-of", "csv=p=0", str(path)], capture_output=True, text=True).stdout
    return bool(out.strip())


def make_silent(path: Path, out: Path) -> Path:
    """Write a copy of the clip with the audio track removed, then CHECK that no audio is left."""
    try:
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(path), "-an", "-c:v", "copy", str(out)],
                       check=True, capture_output=True)
    except subprocess.CalledProcessError:  # e.g. webcam webm that cannot be copied into mp4: re-encode instead
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(path), "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(out)],
                       check=True, capture_output=True)
    if has_audio(out):
        raise RuntimeError(f"audio track still present after muting {path.name}")
    return out


def silent_copy(path: Path, tmp_dir: Path) -> Path | None:
    """Muted copy for models that take video. None if too big for an inline upload."""
    out = make_silent(path, tmp_dir / "silent.mp4")
    return out if out.stat().st_size <= GEMINI_INLINE_LIMIT_MB * 1024 * 1024 else None


def build_prompt(candidates: list[dict], n_frames: int | None) -> str:
    if n_frames:
        what = (f"The {n_frames} attached images are frames, in time order, taken at equal intervals from a SILENT video "
                "of one person saying ONE short Urdu phrase.")
    else:
        what = "The attached video is SILENT. It shows one person saying ONE short Urdu phrase."
    listing = "\n".join(f"{c['id']} | {c['roman']} | {c['urdu']} | {c['english']}" for c in candidates)
    return (
        "You are taking part in a lip-reading test. " + what + " There is no audio. Use only the movement of the "
        "lips, jaw and mouth.\n\nThe person said exactly one of these phrases (id | Roman Urdu | Urdu | English):\n"
        + listing + "\n\nChoose the single most likely phrase. You must pick one, even if you are unsure. "
        'Reply with JSON only, in this form: {"phrase_id": "P07", "confidence": 0.4} '
        "where confidence is your own estimate from 0 to 1."
    )


def parse_reply(text: str, by_id: dict) -> tuple[str, float | None]:
    """Return (phrase_id, confidence). phrase_id is "" when the reply has no usable answer."""
    m = re.search(r"\{.*?\}", text, re.S)
    if m:
        try:
            obj = json.loads(m.group(0))
            pid = str(obj.get("phrase_id", "")).strip().upper()
            conf = obj.get("confidence")
            conf = float(conf) if conf is not None else None
            if conf is not None and not 0 <= conf <= 1:
                conf = None
            if pid in by_id:
                return pid, conf
        except (ValueError, TypeError):
            pass
    ids = set(re.findall(r"\bP\d{2}\b", text.upper()))
    if len(ids) == 1 and next(iter(ids)) in by_id:  # the model named exactly one valid id in free text
        return next(iter(ids)), None
    return "", None


# ----------------------------------------------------------------------------- running
def read_predictions(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return list(csv.DictReader(path.open(encoding="utf-8", newline="")))


def run(args, candidates, by_id, clips, out_dir: Path) -> None:
    pred_path = out_dir / "predictions.csv"
    done = {(r["provider"], r["file"]) for r in read_predictions(pred_path) if not r["error"]}  # failed calls are retried

    if args.dry_run:
        clients = [P.DryRun(n, [c["id"] for c in candidates], seed=i) for i, n in enumerate(args.providers)]
        warns = []
    else:
        clients, warns = P.build_providers(args.providers, args.gemini_input == "video")
    for w in warns:
        print("  warning:", w)
    if not clients:
        sys.exit("No model can be called. Set API keys in Models_Comparison/.env (see .env.example) or use --dry-run.")
    print("Models:", ", ".join(f"{c.name} ({c.model})" for c in clients))

    fail_streak: dict[str, int] = {}
    new_file = not pred_path.exists()
    with pred_path.open("a", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=PRED_FIELDS)
        if new_file:
            writer.writeheader()
        for i, clip in enumerate(clips, 1):
            todo = [c for c in clients if (c.name, clip["file"]) not in done]
            if not todo:
                continue
            print(f"[{i}/{len(clips)}] {clip['file']}  (truth {clip['truth_id'] or 'not labelled yet'})")
            frames, silent = [], None
            with tempfile.TemporaryDirectory() as tmp:
                if not args.dry_run:
                    if args.save_muted:
                        muted_dir = args.video_dir / "muted"
                        muted_dir.mkdir(exist_ok=True)
                        make_silent(clip["path"], muted_dir / (Path(clip["file"]).stem + "_muted.mp4"))
                    frames = extract_frames(clip["path"], args.frames, args.max_side)
                    if any(c.takes_video for c in todo):
                        silent = silent_copy(clip["path"], Path(tmp))
                        if silent is None:
                            print(f"   video over {GEMINI_INLINE_LIMIT_MB:g} MB: Gemini gets the frames instead")
                for c in todo:
                    if fail_streak.get(c.name, 0) >= MAX_FAIL_STREAK:  # this provider keeps failing (no credits, quota, outage): stop calling it
                        writer.writerow({**{k: "" for k in PRED_FIELDS}, "provider": c.name, "model": c.model, "file": clip["file"],
                                         "speaker": clip["speaker"], "truth_id": clip["truth_id"],
                                         "truth_roman": by_id.get(clip["truth_id"], {}).get("roman", ""), "valid": 0,
                                         "error": f"skipped: the previous {MAX_FAIL_STREAK} calls to {c.name} failed"})
                        fh.flush()
                        print(f"   {c.name:7s} skipped (earlier calls kept failing)")
                        continue
                    use_video = bool(c.takes_video and silent)
                    prompt = build_prompt(candidates, None if use_video else len(
                        P.subsample(frames, getattr(c, "max_images", None) or len(frames))) or None)
                    row = {"provider": c.name, "model": c.model, "file": clip["file"], "speaker": clip["speaker"],
                           "truth_id": clip["truth_id"], "truth_roman": by_id.get(clip["truth_id"], {}).get("roman", ""),
                           "pred_id": "", "pred_roman": "", "confidence": "", "valid": 0, "latency_s": "",
                           "in_tokens": "", "out_tokens": "", "error": "", "raw_reply": ""}
                    try:
                        reply = c.ask(prompt, frames, silent if use_video else None)
                        pid, conf = parse_reply(reply.text, by_id)
                        row.update(pred_id=pid, pred_roman=by_id[pid]["roman"] if pid else "",
                                   confidence="" if conf is None else conf, valid=int(bool(pid)),
                                   latency_s=round(reply.latency_s, 2), in_tokens=reply.in_tokens or "",
                                   out_tokens=reply.out_tokens or "",
                                   raw_reply=reply.text.replace("\n", " ")[:300])
                        mark = "" if not clip["truth_id"] else ("  OK" if pid == clip["truth_id"] else "  x")
                        print(f"   {c.name:7s} -> {pid or '(no valid answer)'} {by_id[pid]['roman'] if pid else ''}{mark}")
                        fail_streak[c.name] = 0
                    except Exception as e:  # one failing call must not stop the batch
                        fail_streak[c.name] = fail_streak.get(c.name, 0) + 1
                        row["error"] = str(e)[:300]
                        print(f"   {c.name:7s} ERROR {str(e)[:120]}")
                    writer.writerow(row)
                    fh.flush()
                    time.sleep(args.pause)


# ----------------------------------------------------------------------------- scoring
def to_metric_rows(rows: list[dict]) -> list[dict]:
    out = []
    for r in rows:
        out.append({**r, "confidence": float(r["confidence"]) if r["confidence"] not in ("", None) else None,
                    "latency_s": float(r["latency_s"]) if r["latency_s"] not in ("", None) else None})
    return out


def write_responses(out_dir: Path, rows: list[dict], by_id: dict, labels: dict | None) -> None:
    """responses.md: for every clip, what each model answered (or why the call failed). Written by hand-readable rules, no model involved."""
    lines = ["# What each model answered", "",
             "Silent clips (audio removed). Closed-set task: the model picks one phrase from the candidate list.", ""]
    for f in sorted({r["file"] for r in rows}):
        truth = next((r["truth_id"] for r in rows if r["file"] == f and r["truth_id"]), "") or (labels or {}).get(f, "")
        truth_txt = f"{truth} ({by_id[truth]['roman']})" if truth in by_id else "not labelled yet"
        lines += [f"## {f}", "", f"True phrase: {truth_txt}", "",
                  "| Model | Model name | Answer | Confidence | Result | Seconds |", "|---|---|---|---|---|---|"]
        for r in (x for x in rows if x["file"] == f):
            if r["error"]:
                answer, result = "no answer", "call failed"
            elif not r["pred_id"]:
                answer, result = "no valid answer", "unusable reply"
            else:
                answer = f"{r['pred_id']} ({r['pred_roman']})"
                result = "" if not truth else ("correct" if r["pred_id"] == truth else "wrong")
            conf = "" if r["confidence"] in (None, "") else f"{float(r['confidence']):.2f}"
            lines.append(f"| {r['provider']} | {r['model']} | {answer} | {conf} | {result} | {r['latency_s'] or ''} |")
        lines.append("")
        for r in (x for x in rows if x["file"] == f):
            detail = ("Error: " + r["error"]) if r["error"] else ("Raw reply: " + r["raw_reply"])
            lines.append(f"- {r['provider']}: {' '.join(detail.split())}")
        lines.append("")
    (out_dir / "responses.md").write_text("\n".join(lines), encoding="utf-8")


def score(out_dir: Path, n_candidates: int, labels: dict | None = None, by_id: dict | None = None) -> None:
    latest = {}
    for r in read_predictions(out_dir / "predictions.csv"):  # a retried call replaces the earlier failed row
        latest[(r["provider"], r["file"])] = r
    rows = to_metric_rows(list(latest.values()))
    if not rows:
        sys.exit(f"No predictions in {out_dir / 'predictions.csv'} yet.")
    for r in rows:  # a label added after the run (videos/labels.csv or the file name) is picked up here
        if not r["truth_id"] and labels and labels.get(r["file"]):
            r["truth_id"] = labels[r["file"]]
            r["truth_roman"] = by_id[r["truth_id"]]["roman"]
    write_responses(out_dir, rows, by_id or {}, labels)
    print(f"\nResponses written to {out_dir / 'responses.md'}")
    unlabeled = [r for r in rows if not r["truth_id"]]
    rows = [r for r in rows if r["truth_id"]]
    if unlabeled:
        print("\nNot scored yet (no true phrase given). What the models answered:")
        for r in unlabeled:
            print(f"   {r['provider']:12s} {r['file']}: {r['pred_id'] or '(no valid answer)'} {r['pred_roman']}"
                  + (f"   [error: {r['error'][:80]}]" if r["error"] else ""))
    if not rows:
        print("Add the true phrase (rename the file P08_xxx.mp4 or fill videos/labels.csv), then run with --metrics-only.")
        return
    by_provider: dict[str, list[dict]] = {}
    for r in rows:
        by_provider.setdefault(r["provider"], []).append(r)

    summary, phrase_rows = [], []
    for name, all_rs in by_provider.items():
        rs = [r for r in all_rs if not r["error"]]  # a failed API call is not a wrong answer: leave it out of the metrics
        if not rs:
            summary.append({"provider": name, "model": all_rs[0]["model"], "n_clips": 0, "api_errors": len(all_rs),
                            "chance_accuracy": 1 / n_candidates, "majority_class_accuracy": None, "no_answers": True})
            continue
        s = M.summarise(rs, n_candidates)
        s["provider"], s["model"] = name, rs[0]["model"]
        s["api_errors"] = len(all_rs) - len(rs)
        summary.append(s)
        phrase_rows += [{"provider": name, **p} for p in M.per_phrase(rs)]

    cols = ["provider", "model", "n_clips", "accuracy", "acc_ci_low", "acc_ci_high", "macro_precision", "macro_recall",
            "macro_f1", "wer", "valid_reply_rate", "api_errors", "chance_accuracy", "majority_class_accuracy",
            "mean_conf_when_correct", "mean_conf_when_wrong", "mean_latency_s"]
    with (out_dir / "metrics_summary.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for s in summary:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in ((c, s.get(c)) for c in cols)})
    with (out_dir / "per_phrase.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["provider", "phrase_id", "roman", "n", "correct", "accuracy", "most_common_wrong_answer"])
        w.writeheader()
        for p in phrase_rows:
            w.writerow({**p, "accuracy": round(p["accuracy"], 3)})

    lines = ["| Model | Clips | Accuracy (95% CI) | Macro-F1 | WER | Valid replies | Latency s |", "|---|---|---|---|---|---|---|"]
    for s in summary:
        if s.get("no_answers"):
            lines.append(f"| {s['provider']} ({s['model']}) | 0 | no answer: all {s['api_errors']} call(s) failed | | | | |")
            continue
        lat = "" if s["mean_latency_s"] is None else f"{s['mean_latency_s']:.1f}"
        lines.append(f"| {s['provider']} ({s['model']}) | {s['n_clips']} | {s['accuracy']:.1%} "
                     f"({s['acc_ci_low']:.0%} to {s['acc_ci_high']:.0%}) | {s['macro_f1']:.3f} | {s['wer']:.3f} | "
                     f"{s['valid_reply_rate']:.0%} | {lat} |")
    s0 = next((x for x in summary if not x.get("no_answers")), summary[0])
    lines += ["", f"Chance level (random pick from {n_candidates} phrases): {s0['chance_accuracy']:.1%}."
              + (f" Always guessing the most common phrase: {s0['majority_class_accuracy']:.1%}." if s0.get("majority_class_accuracy") is not None else "")]
    table = "\n".join(lines)
    (out_dir / "report.md").write_text("# Models comparison (silent video, closed set)\n\n" + table + "\n", encoding="utf-8")
    print("\n" + table + f"\n\nSaved to {out_dir}: predictions.csv, metrics_summary.csv, per_phrase.csv, report.md")


# ----------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", type=Path, default=HERE / "videos/labels.csv", help="CSV with columns file, speaker, phrase_id (optional: or name clips P08_xxx.mp4)")
    ap.add_argument("--video-dir", type=Path, default=HERE / "videos", help="folder where you put the clips (Models_Comparison/videos)")
    ap.add_argument("--phrases", type=Path, default=REPO / "data/metadata/phrases.csv")
    ap.add_argument("--candidates", choices=["script", "recorded", "all"], default="script",
                    help="which phrases the model may choose from (script = the 30-phrase recording script)")
    ap.add_argument("--providers", default="openai,claude,llama,gemini", help="comma list from: openai, claude, llama, gemini")
    ap.add_argument("--gemini-input", choices=["video", "frames"], default="video",
                    help="video = Gemini watches the file; frames = same frames as the other models (strictest comparison)")
    ap.add_argument("--frames", type=int, default=8, help="frames sent to GPT, Claude and Llama")
    ap.add_argument("--max-side", type=int, default=512, help="frame width in pixels")
    ap.add_argument("--limit", type=int, default=0, help="only the first N clips (0 = all)")
    ap.add_argument("--pause", type=float, default=0.5, help="seconds between API calls")
    ap.add_argument("--out", type=Path, default=HERE / "results")
    ap.add_argument("--save-muted", action="store_true", help="also save the muted copy of each clip to videos/muted/ so you can check it")
    ap.add_argument("--dry-run", action="store_true", help="random answers, no network, no videos needed")
    ap.add_argument("--env-file", type=Path, default=Path(".env"), help="file with the API keys (default Models_Comparison/.env); e.g. Models_Comparison/.env.gemini")
    ap.add_argument("--confirm-upload", action="store_true", help="REQUIRED for real runs: you agree frames of faces are sent to the providers")
    ap.add_argument("--allow-unlabeled", action="store_true", help="also read clips that have no true phrase yet (answers are saved, scoring waits)")
    ap.add_argument("--metrics-only", action="store_true", help="skip the API calls and re-score saved predictions")
    args = ap.parse_args()
    args.providers = [p.strip() for p in args.providers.split(",") if p.strip()]

    env_file = args.env_file if args.env_file.is_absolute() else Path.cwd() / args.env_file
    if args.env_file != Path(".env") and not env_file.exists():
        sys.exit(f"Env file not found: {env_file}")
    load_env(env_file if args.env_file != Path(".env") else HERE / ".env")
    candidates = load_candidates(args.phrases, args.candidates)
    cand = [{"id": c["id"], "roman": c["roman"], "urdu": c["urdu"], "english": c["english"]} for c in candidates]
    by_id = {c["id"]: c for c in cand}
    out_dir = args.out / ("dry_run" if args.dry_run else "")
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"{len(cand)} candidate phrases ({args.candidates}). Results folder: {out_dir}")

    if not args.metrics_only:
        if not args.dry_run and not args.confirm_upload:
            sys.exit(
                "Real runs send frames of people's faces to outside companies (OpenAI, Anthropic, Together or "
                "another Llama host, Google).\nThe project rules say face videos are not uploaded without consent and "
                "approval (CLAUDE.md rule 4, ethics/IRB).\nIf you have that approval, add --confirm-upload. "
                "To test the code safely, use --dry-run.")
        clips = load_clips(args.labels, args.video_dir, by_id, args.dry_run, args.allow_unlabeled)
        if args.limit:
            clips = clips[:args.limit]
        if not clips:
            sys.exit("No usable clips. Check --labels and --video-dir.")
        print(f"{len(clips)} clip(s) to read")
        run(args, cand, by_id, clips, out_dir)
    known = {c["file"]: c["truth_id"] for c in load_clips(args.labels, args.video_dir, by_id, True)}
    score(out_dir, len(cand), known, by_id)


if __name__ == "__main__":
    main()
