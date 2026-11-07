#!/usr/bin/env python3
"""Label clips with their phrase when the speakers read the phrases in RANDOM order.

How it works
  1. Speakers: clips recorded close together belong to one speaker (a gap > --session-gap starts a new one).
  2. Listen: Whisper (faster-whisper, Urdu) transcribes each clip's audio. Audio is used only to LABEL
     the clip; the model never sees it.
  3. Match: the transcript is compared with the Urdu text of the phrases in phrases.csv.
  4. Constraint: each speaker says each phrase once, so within one speaker the phrases must all
     differ. A Hungarian assignment picks the best distinct phrase per clip, which fixes most
     near-miss errors (e.g. jalao vs chalao).
  5. Output: labels.csv (what ingest.py --labels reads) plus review/index.html, a page where you
     play each clip, see the guess, correct it, and download the final labels.csv.

Anything uncertain is flagged needs_review=1. A person must confirm the labels before they are trusted.

Usage
  python src/preprocessing/label_clips.py --raw data/raw --phrases data/metadata/phrases.csv --script-only
  then open data/processed/review/index.html, fix the flagged rows, press Download, and save the file
  as data/metadata/labels.csv.   Finally:
  python src/preprocessing/ingest.py --raw data/raw --phrases data/metadata/phrases.csv --script-only --labels data/metadata/labels.csv
"""
import argparse, csv, difflib, html, json, re, subprocess, sys, unicodedata
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ingest  # noqa: E402

_MAP = str.maketrans({"ي": "ی", "ى": "ی", "ك": "ک", "ۓ": "ے", "ہ": "ہ", "ۃ": "ہ", "ٰ": "", "ء": "", "ؤ": "و", "أ": "ا", "إ": "ا", "آ": "ا"})


def norm_ur(s):
    """Normalise Urdu text for fuzzy matching: drop diacritics/punctuation/spaces, unify letter variants."""
    s = unicodedata.normalize("NFKC", s)
    s = "".join(c for c in s if not unicodedata.category(c).startswith(("M", "P", "S", "Z", "C")))
    return s.translate(_MAP).replace("ھ", "").replace("ہ", "ہ")


def score_matrix(texts, phrases_ur):
    P = [norm_ur(p) for p in phrases_ur]
    return np.array([[difflib.SequenceMatcher(None, norm_ur(t), p).ratio() for p in P] for t in texts])


def assign_distinct(S):
    """S: clips x phrases similarity. Distinct phrase per clip maximising total similarity.
    Falls back to row-wise argmax when there are more clips than phrases."""
    from scipy.optimize import linear_sum_assignment
    if S.shape[0] > S.shape[1]:
        return S.argmax(axis=1)
    r, c = linear_sum_assignment(1 - S)
    out = np.empty(S.shape[0], dtype=int)
    out[r] = c
    return out


def transcribe_all(files, model_name, wav_dir):
    from faster_whisper import WhisperModel
    wav_dir.mkdir(parents=True, exist_ok=True)
    model = WhisperModel(model_name, device="cpu", compute_type="int8")
    texts = []
    for f in files:
        w = wav_dir / (f.stem + ".wav")
        subprocess.run([ingest.tools()[0], "-v", "error", "-y", "-i", str(f), "-vn", "-ac", "1", "-ar", "16000", str(w)])
        seg, _ = model.transcribe(str(w), language="ur", beam_size=5, temperature=0, condition_on_previous_text=False)
        texts.append(" ".join(s.text.strip() for s in seg).strip())
        print(f"  {f.name}: {texts[-1]}", flush=True)
    return texts


def make_review_copy(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists():
        subprocess.run([ingest.tools()[0], "-v", "error", "-y", "-i", str(src), "-vf", "scale=-2:480", "-c:v", "libx264",
                        "-crf", "28", "-preset", "veryfast", "-c:a", "aac", "-b:a", "64k", str(dst)])


def write_review(rows, phrases, out_dir):
    opts = "".join(f'<option value="{p["id"]}">{p["id"]}  {html.escape(p["roman"])}  ({html.escape(p.get("english", ""))})</option>' for p in phrases)
    data = json.dumps([{k: r[k] for k in ("file", "speaker", "phrase_id", "whisper_text", "score", "needs_review")} for r in rows], ensure_ascii=False)
    page = f"""<!doctype html><html><head><meta charset="utf-8"><title>Ramz label review</title>
<style>body{{font:15px system-ui;margin:16px;max-width:1000px}}.row{{display:flex;gap:14px;align-items:center;border:1px solid #ccc;border-radius:8px;padding:8px;margin:8px 0}}
.row.flag{{border-color:#d33;background:#fff4f4}}.row.dup{{outline:3px solid #e90}}video{{width:150px;border-radius:6px}}small{{color:#666}}button{{padding:8px 14px;font-size:15px}}</style></head><body>
<h2>Ramz label review</h2><p>Play each clip. Fix the phrase if the guess is wrong. Red rows are uncertain. Orange rows share a phrase with another clip of the same speaker (each speaker says each phrase once).
Press Download when done and save it as <b>data/metadata/labels.csv</b>.</p>
<p><button onclick="dl()">Download labels.csv</button> <span id="stat"></span></p><div id="rows"></div>
<script>const D={data};const OPTS=`{opts}`;
const rows=document.getElementById('rows');
D.forEach((r,i)=>{{const d=document.createElement('div');d.className='row'+(r.needs_review?' flag':'');d.id='r'+i;
d.innerHTML=`<video controls preload="metadata" src="${{r.file.replace(/\\.[^.]+$/,'.mp4')}}"></video><div><b>${{r.speaker}}</b> <small>${{r.file}}</small><br><small>heard: ${{r.whisper_text||'(nothing)'}} &nbsp; match ${{r.score}}</small><br><select id="s${{i}}" onchange="chk()">${{OPTS}}</select></div>`;
rows.appendChild(d);document.getElementById('s'+i).value=r.phrase_id;}});
function chk(){{const seen={{}};let dups=0;D.forEach((r,i)=>{{const k=r.speaker+'|'+document.getElementById('s'+i).value;(seen[k]=seen[k]||[]).push(i);}});
D.forEach((r,i)=>document.getElementById('r'+i).classList.remove('dup'));
Object.values(seen).forEach(a=>{{if(a.length>1){{dups+=a.length;a.forEach(i=>document.getElementById('r'+i).classList.add('dup'));}}}});
document.getElementById('stat').textContent=D.length+' clips, '+dups+' in duplicate phrases';}}
function dl(){{const cnt={{}};let out='file,speaker,phrase_id,take\\n';D.forEach((r,i)=>{{const p=document.getElementById('s'+i).value;const k=r.speaker+'|'+p;cnt[k]=(cnt[k]||0)+1;out+=`${{r.file}},${{r.speaker}},${{p}},${{cnt[k]}}\\n`;}});
const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([out],{{type:'text/csv'}}));a.download='labels.csv';a.click();}}
chk();</script></body></html>"""
    (out_dir / "index.html").write_text(page, encoding="utf-8")


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", required=True)
    ap.add_argument("--phrases", required=True)
    ap.add_argument("--script-only", action="store_true", help="only phrases with in_30_phrase_script=1")
    ap.add_argument("--model", default="small", help="whisper model: small (default), medium (slower, better)")
    ap.add_argument("--out", default="data/metadata/labels_auto.csv")
    ap.add_argument("--review-dir", default="data/processed/review")
    ap.add_argument("--first-speaker", type=int, default=1)
    ap.add_argument("--min-score", type=float, default=0.75, help="flag clips whose best match is below this")
    ap.add_argument("--min-margin", type=float, default=0.10, help="flag clips whose best and second best are this close")
    a = ap.parse_args()

    with open(a.phrases, newline="", encoding="utf-8-sig") as f:
        phrases = [r for r in csv.DictReader(f) if (r.get("id") or "").strip()]
    if a.script_only:
        phrases = [p for p in phrases if (p.get("in_30_phrase_script") or "").strip() == "1"]
    src = Path(a.raw)
    files = sorted([p for p in src.iterdir() if p.suffix.lower() in ingest.VIDEO_EXT], key=ingest.recorded_at)
    if not files:
        sys.exit("no videos found")
    spk = ingest.auto_labels(files, [p["id"] for p in phrases], 1, ingest.CONFIG["session_gap"], a.first_speaker)
    print(f"{len(files)} clips, {len({v['speaker'] for v in spk.values()})} speaker session(s). Listening...")
    texts = transcribe_all(files, a.model, Path(a.review_dir).parent / "_wav")
    S = score_matrix(texts, [p["urdu"] for p in phrases])

    rows = [None] * len(files)
    for sp in sorted({v["speaker"] for v in spk.values()}):
        idx = [i for i, f in enumerate(files) if spk[f.name]["speaker"] == sp]
        sub = S[idx]
        pick = assign_distinct(sub)
        for j, i in enumerate(idx):
            order = np.sort(sub[j])[::-1]
            best_free = int(sub[j].argmax())
            score, margin = float(sub[j][pick[j]]), float(order[0] - order[1]) if len(order) > 1 else 1.0
            flag = score < a.min_score or margin < a.min_margin or pick[j] != best_free or not texts[i]
            ph = phrases[pick[j]]
            rows[i] = dict(file=files[i].name, speaker=sp, phrase_id=ph["id"], roman=ph["roman"], whisper_text=texts[i],
                           score=round(score, 2), margin=round(margin, 2), needs_review=int(flag),
                           changed_by_constraint=int(pick[j] != best_free))
    seen = {}
    for r in rows:  # take number = how many times this speaker already has this phrase
        k = (r["speaker"], r["phrase_id"])
        seen[k] = seen.get(k, 0) + 1
        r["take"] = seen[k]
    cols = ["file", "speaker", "phrase_id", "take", "roman", "whisper_text", "score", "margin", "needs_review", "changed_by_constraint"]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    rd = Path(a.review_dir)
    for f in files:
        make_review_copy(f, rd / (f.stem + ".mp4"))
    write_review(sorted(rows, key=lambda r: (-r["needs_review"], r["speaker"], r["file"])), phrases, rd)
    nf = sum(r["needs_review"] for r in rows)
    print(f"\nWrote {a.out}. {len(rows)} clips, {nf} flagged for review.")
    print(f"Open {rd / 'index.html'} to check and correct, then download labels.csv.")


if __name__ == "__main__":
    main()
