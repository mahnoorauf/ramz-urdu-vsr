"""Stage 3 pages (git-ignored, local only: they show faces) and the `ramz label <step>` runner.

Every page takes Urdu text ONLY from phrases.csv by phrase_id (hard rule 15); Whisper text is shown as a labelled draft.
"""
from __future__ import annotations

import csv
import html
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from .config import REPO_ROOT, config_hash, resolve_path
from .labels import (GOLDEN_COLUMNS, LABEL_COLUMNS, REVIEW_COLUMNS, SPEAKER_COLUMNS, _nan_to_none, _read, build_labels,
                     capture_order, check_speakers, clip_rows, coverage, draft_clip, earlier_labels, load_speakers,
                     select_golden, speaker_counts, speaker_thumbs, suggest_speakers)
from .runinfo import is_current, run_metadata, write_sidecar

STYLE = """body{font:15px system-ui;margin:16px;max-width:1200px}small{color:#555}.ur{font-size:22px;direction:rtl}
.wh{color:#888;font-size:13px}button{padding:6px 12px;font-size:14px;margin:2px}.row{display:flex;gap:14px;align-items:center;
border:1px solid #ccc;border-radius:8px;padding:8px;margin:8px 0}.flag{color:#b00}.done{outline:3px solid #2a2}
.excl{outline:3px solid #999;background:#f4f4f4}.wrong{outline:3px solid #e90}video{width:220px;border-radius:6px}"""


def _phrase_maps(cfg: dict) -> tuple[list[dict], dict[str, str], dict[str, str]]:
    from .text_match import load_phrases
    from .urdu import official_urdu
    phrases = [p for p in load_phrases(resolve_path(cfg, "phrases_csv")) if (p.get("recorded") or "").strip() == "1"]
    return phrases, official_urdu(resolve_path(cfg, "phrases_csv")), {p["id"]: p["roman"] for p in phrases}


def _options(phrases: list[dict], empty: str) -> str:
    return f'<option value="">{empty}</option>' + "".join(
        f'<option value="{p["id"]}">{p["id"]} {html.escape(p["roman"])} ({html.escape(p.get("english", ""))})</option>' for p in phrases)


# ----------------------------------------------------------------------------- speakers page
def speakers_page(cfg: dict, clips: list[dict], suggested: dict[str, str], thumbs: dict[str, str], existing: dict[str, dict],
                  order: dict[str, str]) -> Path:
    groups: dict[str, list[dict]] = {}
    for c in sorted(clips, key=lambda c: (order.get(c.get("parent_clip_id") or c["clip_id"], "9999"), c.get("start_s") or 0)):
        groups.setdefault(c["session_id"], []).append(c)
    first = {s: order.get(g[0].get("parent_clip_id") or g[0]["clip_id"], "") for s, g in groups.items()}
    data = []
    for s in sorted(groups, key=lambda s: (suggested[groups[s][0]["clip_id"]])):
        g = groups[s]
        data.append({"session": s, "device": s.split("_")[0].replace("other", "other_phone") if s.startswith("other") else s.split("_")[0],
                     "first": first[s], "clips": [{
                         "clip_id": c["clip_id"], "kind": c["kind"], "segment_id": c.get("segment_id") or "",
                         "parent_clip_id": c.get("parent_clip_id") or "", "rel_path": c["rel_path"], "session_id": s,
                         "source": c.get("source_type") or "", "label": (c.get("segment_id") or Path(c["rel_path"]).name)[-22:],
                         "thumb": thumbs.get(c["clip_id"], ""), "suggested": suggested[c["clip_id"]],
                         "current": (existing.get(c["clip_id"], {}).get("speaker_id") or "").strip()} for c in g]})
    attrs = {}
    for r in existing.values():
        sid = (r.get("speaker_id") or "").strip()
        if sid:
            attrs.setdefault(sid, {k: r.get(k, "") for k in ("gender", "beard", "glasses", "notes")})
    page = f"""<!doctype html><html><head><meta charset="utf-8"><title>Ramz speaker IDs</title>
<style>{STYLE}.grp{{border:1px solid #bbb;border-radius:8px;padding:8px;margin:12px 0}}.tiles{{display:flex;flex-wrap:wrap;gap:8px}}
.tile{{width:128px;font-size:12px}}.tile img{{width:128px;height:170px;object-fit:cover;border-radius:4px;background:#333}}
.tile input{{width:60px}}.seg{{background:#eef}}.wa{{background:#fee}}table{{border-collapse:collapse}}td,th{{border:1px solid #ccc;padding:3px 6px}}</style></head><body>
<h2>Ramz: who is who (speaker IDs)</h2>
<p>Give every clip the ID of the person speaking: <b>S01, S02, ...</b>. One person = ONE ID across all their clips (whole files,
WhatsApp, pilot clips and segments of the long recordings). The pre-filled IDs are only <b>suggestions from device and session</b>
(one per session); they are NOT a judgement about who is who: split a session with several people, and give the same ID to one
person who appears in several sessions. Use "set all" per session, then fix single clips. Blue = segment of a long recording,
red = WhatsApp. Nothing on this page leaves this computer.</p>
<p>When done press <b>Download</b> and save the file as <b>data/metadata/speakers.csv</b>.</p>
<p><button onclick="dl()">Download speakers.csv</button> <span id="warn" class="flag"></span></p>
<h3>Speakers (optional details, help explain results later)</h3><table id="spk"></table>
<div id="groups"></div>
<script>const G={json.dumps(data, ensure_ascii=False)};let A={json.dumps(attrs, ensure_ascii=False)};
const ALL=[];G.forEach(g=>g.clips.forEach(c=>ALL.push(c)));
const root=document.getElementById('groups');
G.forEach((g,gi)=>{{const d=document.createElement('div');d.className='grp';
d.innerHTML=`<b>${{g.session}}</b> <small>${{g.clips.length}} clips, first ${{g.first||'(date only)'}} | suggestion ${{g.clips[0].suggested}}</small>
 set all to <input size=4 id="g${{gi}}"> <button onclick="setAll(${{gi}})">set all</button><div class="tiles" id="t${{gi}}"></div>`;
root.appendChild(d);const t=document.getElementById('t'+gi);
g.clips.forEach(c=>{{const e=document.createElement('div');e.className='tile '+(c.kind=='segment'?'seg':(c.source=='whatsapp'?'wa':''));
e.innerHTML=`<img loading="lazy" src="${{c.thumb}}"><br>${{c.label}}<br><input id="c_${{c.clip_id}}" value="${{c.current||c.suggested}}" oninput="upd()">`;
t.appendChild(e);}});}});
function setAll(gi){{const v=document.getElementById('g'+gi).value.trim().toUpperCase();G[gi].clips.forEach(c=>document.getElementById('c_'+c.clip_id).value=v);upd();}}
function ids(){{const m={{}};ALL.forEach(c=>{{const v=document.getElementById('c_'+c.clip_id).value.trim().toUpperCase();m[c.clip_id]=v;}});return m;}}
function sel(id,k,opts){{const v=(A[id]||{{}})[k]||'';return `<select onchange="setA('${{id}}','${{k}}',this.value)">`+opts.map(o=>`<option ${{o==v?'selected':''}}>${{o}}</option>`).join('')+'</select>';}}
function setA(id,k,v){{A[id]=A[id]||{{}};A[id][k]=v;}}
function upd(){{const m=ids();const cnt={{}};Object.values(m).forEach(v=>cnt[v]=(cnt[v]||0)+1);
const bad=Object.keys(cnt).filter(k=>!/^S\\d{{2,3}}$/.test(k));
document.getElementById('warn').textContent=bad.length?('not in the form S01: '+bad.join(', ')):'';
let h='<tr><th>speaker</th><th>clips</th><th>gender</th><th>beard</th><th>glasses</th><th>notes</th></tr>';
Object.keys(cnt).sort().forEach(k=>{{h+=`<tr><td>${{k}}</td><td>${{cnt[k]}}</td><td>${{sel(k,'gender',['','female','male'])}}</td><td>${{sel(k,'beard',['','yes','no'])}}</td><td>${{sel(k,'glasses',['','yes','no'])}}</td><td><input value="${{((A[k]||{{}}).notes||'').replace(/"/g,'')}}" oninput="setA('${{k}}','notes',this.value)"></td></tr>`;}});
document.getElementById('spk').innerHTML=h;}}
function esc(s){{return '"'+String(s||'').replace(/"/g,'""')+'"';}}
function dl(){{const m=ids();let out='{",".join(SPEAKER_COLUMNS)}\\n';ALL.forEach(c=>{{const s=m[c.clip_id];const a=A[s]||{{}};
out+=[c.clip_id,c.kind,c.segment_id,c.parent_clip_id,c.rel_path,c.session_id,s,a.gender||'',a.beard||'',a.glasses||'',esc(a.notes)].join(',')+'\\n';}});
const e=document.createElement('a');e.href=URL.createObjectURL(new Blob([out],{{type:'text/csv'}}));e.download='speakers.csv';e.click();}}
upd();</script></body></html>"""
    p = resolve_path(cfg, "labels_dir") / "speakers.html"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(page, encoding="utf-8")
    return p


# ----------------------------------------------------------------------------- label review page
def review_page(cfg: dict, rows: list[dict], golden_ids: set[str], existing: dict[str, dict]) -> Path:
    phrases, official, roman = _phrase_maps(cfg)
    items = [r for r in rows if r["clip_id"] not in golden_ids]
    items.sort(key=lambda r: (not r["flags"], r["session_id"], r["filename"]))
    data = [{"clip_id": r["clip_id"], "file": r["filename"], "session": r["session_id"], "proposed": r["proposed_phrase_id"],
             "source": r["label_source"], "conf": r["confidence"], "level": r["level"], "whisper": r["whisper_text"],
             "whisper_lip": r["whisper_lip_text"], "prompt": r.get("prompt_text") or "", "lip": r.get("lip_phrase_id") or "",
             "basis": r.get("basis") or "", "flags": r["flags"], "earlier": r.get("earlier_phrase_id") or "",
             "decision": existing.get(r["clip_id"], {}).get("decision", ""), "phrase": existing.get(r["clip_id"], {}).get("phrase_id", ""),
             "reason": existing.get(r["clip_id"], {}).get("reason", "")} for r in items]
    opts = _options(phrases, "(pick the right phrase)")
    page = f"""<!doctype html><html><head><meta charset="utf-8"><title>Ramz label review</title><style>{STYLE}</style></head><body>
<h2>Ramz: review the labels of the whole files</h2>
<p>Flagged clips come first (low confidence, disagreement with an earlier label, background voices, start cut off), then the
high-confidence ones. For each clip: <b>Approve</b> the proposal, <b>Wrong phrase</b> (pick the right one) or <b>Exclude</b> (give a reason).
The large Urdu line is the <b>official text from phrases.csv</b>; the grey lines are what Whisper heard: a <b>draft</b>, never used as a label
(the proposal comes from the whole clip; the speaker's lip-window transcript is a cross-check, and any disagreement is flagged
with a one-click "Use Pxx (lip window)" button). The {len(golden_ids)} golden-set clips are not here:
label them blind on <b>golden.html</b> first. When done press <b>Download</b> and save as <b>data/metadata/label_review.csv</b>.
Nothing on this page leaves this computer.</p>
<p><button onclick="dl()">Download label_review.csv</button> <b id="prog"></b>
 <button onclick="bulk()">Approve all high-confidence clips without flags</button></p><div id="rows"></div>
<script>const D={json.dumps(data, ensure_ascii=False)};const OFFICIAL={json.dumps(official, ensure_ascii=False)};
const ROMAN={json.dumps(roman, ensure_ascii=False)};const OPTS=`{opts}`;const rows=document.getElementById('rows');
D.forEach((r,i)=>{{const d=document.createElement('div');d.className='row';d.id='r'+i;
d.innerHTML=`<video controls preload="none" src="clips/${{r.clip_id}}.mp4"></video><div><b>${{r.file}}</b> <small>${{r.session}} | ${{r.source}}, conf ${{(+r.conf).toFixed(2)}} (${{r.level}})${{r.earlier?' | earlier label '+r.earlier:''}}</small><br>
<b>${{r.proposed||'no proposal'}}</b> ${{ROMAN[r.proposed]||''}} <span class="ur">${{OFFICIAL[r.proposed]||''}}</span><br>
<span class="wh">Whisper, whole clip (draft, basis of the proposal): ${{r.whisper||'(nothing)'}}</span><br>
<span class="wh">Whisper, this speaker's lip window only (draft, cross-check): ${{r.whisper_lip||'(nothing)'}}</span><br>
<span class="wh">Whisper, while the lips are still (draft, usually the off-camera prompt): ${{r.prompt||'(nothing)'}}</span><br>
<span class="flag">${{r.flags}}</span><br>${{r.lip&&r.lip!=r.proposed?`<button onclick="useLip(${{i}})">Use ${{r.lip}} (lip window)</button> ${{ROMAN[r.lip]||''}} <span class="ur">${{OFFICIAL[r.lip]||''}}</span><br>`:''}}
<button onclick="set(${{i}},'approve')">Approve</button> <button onclick="set(${{i}},'wrong_phrase')">Wrong phrase</button>
<select id="p${{i}}" onchange="D[${{i}}].phrase=this.value;show(${{i}})">${{OPTS}}</select> <span class="ur" id="u${{i}}"></span>
 <button onclick="set(${{i}},'exclude')">Exclude</button> <input id="x${{i}}" placeholder="reason" oninput="D[${{i}}].reason=this.value">
 <button onclick="set(${{i}},'')">undo</button> <b id="s${{i}}"></b></div>`;
rows.appendChild(d);document.getElementById('p'+i).value=r.phrase;document.getElementById('x'+i).value=r.reason;show(i);}});
function useLip(i){{document.getElementById('p'+i).value=D[i].lip;D[i].phrase=D[i].lip;set(i,'wrong_phrase');}}
function set(i,dec){{const r=D[i];if(dec=='wrong_phrase'&&!document.getElementById('p'+i).value){{alert('Pick the right phrase first');return;}}
if(dec=='exclude'&&!document.getElementById('x'+i).value.trim()){{alert('Give a reason first');return;}}r.decision=dec;show(i);}}
function show(i){{const r=D[i];const e=document.getElementById('r'+i);e.classList.toggle('done',r.decision=='approve');
e.classList.toggle('wrong',r.decision=='wrong_phrase');e.classList.toggle('excl',r.decision=='exclude');
document.getElementById('s'+i).textContent=r.decision?('-> '+r.decision.replace('_',' ')+(r.decision=='wrong_phrase'?' '+r.phrase:'')):'';
document.getElementById('u'+i).textContent=OFFICIAL[document.getElementById('p'+i).value]||'';
document.getElementById('prog').textContent=D.filter(x=>x.decision).length+' of '+D.length+' reviewed';}}
function bulk(){{const k=D.filter(r=>!r.decision&&!r.flags&&r.level=='high');if(!confirm('Approve '+k.length+' clips? Play a few first.'))return;
k.forEach(r=>r.decision='approve');D.forEach((r,i)=>show(i));}}
function esc(s){{return '"'+String(s||'').replace(/"/g,'""')+'"';}}
function dl(){{let out='{",".join(REVIEW_COLUMNS)}\\n';D.forEach((r,i)=>{{if(!r.decision)return;
out+=[r.clip_id,r.decision,r.decision=='wrong_phrase'?document.getElementById('p'+i).value:'',esc(r.decision=='exclude'?document.getElementById('x'+i).value:'')].join(',')+'\\n';}});
const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([out],{{type:'text/csv'}}));a.download='label_review.csv';a.click();}}
</script></body></html>"""
    p = resolve_path(cfg, "labels_dir") / "review.html"
    p.write_text(page, encoding="utf-8")
    return p


# ----------------------------------------------------------------------------- golden set page (blind)
def golden_page(cfg: dict, golden_ids: list[str], rows: dict[str, dict], existing: dict[str, dict]) -> Path:
    phrases, official, _ = _phrase_maps(cfg)
    data = [{"clip_id": cid, "n": i + 1, "phrase": existing.get(cid, {}).get("phrase_id", ""),
             "notes": existing.get(cid, {}).get("notes", "")} for i, cid in enumerate(golden_ids)]   # no proposal, no file name
    page = f"""<!doctype html><html><head><meta charset="utf-8"><title>Ramz golden set</title><style>{STYLE}</style></head><body>
<h2>Ramz golden set: label these {len(data)} clips blind</h2>
<p>Play each clip and pick the phrase spoken. The automatic proposal is deliberately NOT shown. Do this BEFORE the label review.
The Urdu shown is the official text from phrases.csv for the phrase you pick. Save the download as <b>data/metadata/golden_labels.csv</b>.
Nothing on this page leaves this computer.</p><p><button onclick="dl()">Download golden_labels.csv</button> <b id="prog"></b></p><div id="rows"></div>
<script>const D={json.dumps(data)};const OFFICIAL={json.dumps(official, ensure_ascii=False)};const OPTS=`{_options(phrases, "(not a phrase / unclear)")}`;
const rows=document.getElementById('rows');D.forEach((r,i)=>{{const d=document.createElement('div');d.className='row';
d.innerHTML=`<video controls preload="none" src="clips/${{r.clip_id}}.mp4"></video><div><b>#${{r.n}}</b><br><select id="p${{i}}" onchange="show()">${{OPTS}}</select>
 <span class="ur" id="u${{i}}"></span><br><input id="n${{i}}" placeholder="notes (optional)"></div>`;rows.appendChild(d);
document.getElementById('p'+i).value=r.phrase;document.getElementById('n'+i).value=r.notes;}});
function show(){{let k=0;D.forEach((r,i)=>{{const v=document.getElementById('p'+i).value;k+=!!v;document.getElementById('u'+i).textContent=OFFICIAL[v]||'';}});
document.getElementById('prog').textContent=k+' of '+D.length+' labelled';}}
function esc(s){{return '"'+String(s||'').replace(/"/g,'""')+'"';}}
function dl(){{let out='{",".join(GOLDEN_COLUMNS)}\\n';D.forEach((r,i)=>{{out+=[r.clip_id,document.getElementById('p'+i).value,esc(document.getElementById('n'+i).value)].join(',')+'\\n';}});
const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([out],{{type:'text/csv'}}));a.download='golden_labels.csv';a.click();}}
show();</script></body></html>"""
    p = resolve_path(cfg, "labels_dir") / "golden.html"
    p.write_text(page, encoding="utf-8")
    return p


# ----------------------------------------------------------------------------- runner
def golden_complete(golden_ids: list[str], golden_rows: dict[str, dict]) -> bool:
    """True once Mahnoor has answered every golden clip (a phrase, or a note saying why there is none). Until then no
    page shows the automatic proposals, so the golden labels stay blind."""
    return bool(golden_ids) and all((golden_rows.get(g, {}).get("phrase_id") or golden_rows.get(g, {}).get("notes") or "").strip()
                                    for g in golden_ids)


def _by_clip(path: Path) -> dict[str, dict]:
    return {r["clip_id"]: r for r in _read(path) if r.get("clip_id")}


def run(cfg: dict, args) -> int:
    step = args.step
    clips, dups = clip_rows(cfg)
    if step == "speakers":
        return run_speakers(cfg, clips)
    if step == "draft":
        return run_draft(cfg, clips, args)
    if step == "finalize":
        return run_finalize(cfg, clips, dups)
    if step == "encode":
        from .encodings import run as run_encode
        return run_encode(cfg, args)
    print(f"label {step}: not implemented yet")
    return 2


def run_speakers(cfg: dict, clips: list[dict]) -> int:
    order = capture_order(cfg)
    suggested = suggest_speakers(clips, order)
    existing = load_speakers(cfg)
    page = speakers_page(cfg, clips, suggested, speaker_thumbs(cfg, clips), existing, order)
    print(f"[label speakers] {len(clips)} clips in use in {len(set(c['session_id'] for c in clips))} sessions; page: {page}")
    print("  suggestions come from device + session only (one ID per session); Mahnoor assigns the real IDs")
    if not existing:
        print(f"  no {resolve_path(cfg, 'speakers_csv').relative_to(REPO_ROOT).as_posix()} yet: save the page's download there, then run this again")
        return 0
    problems = check_speakers(existing, clips)
    for p in problems:
        print("  PROBLEM:", p)
    print("  clips per speaker:")
    for sid, d in speaker_counts(existing, clips).items():
        print(f"    {sid}: {d['total']:3d}  ({d['files']} files incl. {d['whatsapp']} WhatsApp, {d['segments']} segments)")
    return 1 if any(not p.endswith("(ignored)") and "ignored" not in p for p in problems) else 0


def run_draft(cfg: dict, clips: list[dict], args) -> int:
    import pandas as pd
    from .labels import earlier_labels as _earlier
    from .runner import run_stage
    from .segments import export_review_clip
    files = [c for c in clips if c["kind"] == "file"]
    phrases, _, _ = _phrase_maps(cfg)
    audio = {r["clip_id"]: r for r in _nan_to_none(pd.read_parquet(resolve_path(cfg, "manifest_audio")).to_dict("records"))}
    inv = {r["clip_id"]: r for r in _nan_to_none(pd.read_parquet(resolve_path(cfg, "inventory_parquet")).to_dict("records"))}
    earlier = _earlier(cfg)
    sections = ("labels", "whisper", "audio")
    h = config_hash({**cfg, "_lips": cfg["segments"]["lips"]}, (*sections, "_lips"))
    base = resolve_path(cfg, "labels_dir")
    meta = run_metadata(cfg, "label_draft", sections)
    work = [{"clip_id": c["clip_id"], "cfg": cfg, "clip": c, "phrases": phrases, "earlier": earlier.get(c["clip_id"]),
             "speech_regions": audio.get(c["clip_id"], {}).get("speech_regions"), "audio_flags": audio.get(c["clip_id"], {}).get("audio_flags"),
             "w": inv.get(c["clip_id"], {}).get("display_width"), "h": inv.get(c["clip_id"], {}).get("display_height")} for c in files]

    def rec_path(cid: str) -> Path:
        return base / "draft" / f"{cid}.json"

    def process(item: dict) -> dict:
        out = draft_clip(item)
        write_sidecar(rec_path(item["clip_id"]), {**out, "config_hash": h, "git_commit": meta["git_commit"]})
        return out

    print(f"[label draft] {len(files)} whole files; Whisper runs in this process (one model in memory)")
    summary = run_stage("label_draft", work, process, is_done=lambda it: is_current(rec_path(it["clip_id"]), h, [rec_path(it["clip_id"])]),
                        clip_ids=args.clip_id, limit=args.limit, force=args.force, workers=1, dry_run=args.dry_run,
                        failures_csv=resolve_path(cfg, "failures_csv"), config_hash=h, git_commit=meta["git_commit"],
                        progress=lambda cid, ok: print(f"  {cid} {'ok' if ok else 'FAILED'}", flush=True))
    print(summary.line())
    if args.dry_run:
        return 0
    rows = [json.loads(rec_path(c["clip_id"]).read_text(encoding="utf-8")) for c in files if rec_path(c["clip_id"]).is_file()]
    for r in rows:
        export_review_clip(REPO_ROOT / r["rel_path"], base / "clips" / f"{r['clip_id']}.mp4", 0.0,
                           float(inv.get(r["clip_id"], {}).get("duration_s") or 10.0), cfg["labels"]["review"])
    df = pd.DataFrame(rows)
    out = resolve_path(cfg, "labels_draft")
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    df.to_csv(out.with_suffix(".csv"), index=False, encoding="utf-8")
    complete = len(rows) == len(files)
    golden_done = _by_clip(resolve_path(cfg, "golden_csv"))
    gfile = base / "golden_ids.json"
    if gfile.is_file() and golden_done:          # Mahnoor has started: the golden set is frozen, never re-picked
        golden = json.loads(gfile.read_text(encoding="utf-8"))
    elif complete:
        spk = {cid: (r.get("speaker_id") or "").strip() for cid, r in load_speakers(cfg).items()}
        golden = select_golden(rows, cfg["labels"]["golden_n"], cfg["seed"], spk or None)
        gfile.write_text(json.dumps(golden, indent=1), encoding="utf-8")
    else:
        golden = []
    gp = golden_page(cfg, golden, {r["clip_id"]: r for r in rows}, golden_done) if complete else None
    # the golden set is labelled BLIND first: no page with proposals exists until every golden clip has Mahnoor's label
    blind_done = complete and golden_complete(golden, golden_done)
    rp = base / "review.html"
    if blind_done:
        review_page(cfg, rows, set(golden), _by_clip(resolve_path(cfg, "label_review_csv")))
    elif rp.is_file():
        rp.unlink()
    print(f"draft: {out} (+ .csv), {len(rows)} of {len(files)} files processed"
          + ("" if blind_done else " (proposals not shown until the golden set is labelled)"))
    if gp and not blind_done:
        spk = load_speakers(cfg)
        print(f"golden set: {len(golden)} clips from {len({next(r['session_id'] for r in rows if r['clip_id'] == g) for g in golden})} sessions, "
              f"{len({(spk.get(g) or {}).get('speaker_id') for g in golden} - {None})} speakers; "
              f"label them blind on {gp}, save as {resolve_path(cfg, 'golden_csv').relative_to(REPO_ROOT).as_posix()}")
    print(f"review page: {rp}" if blind_done else "review page: built after the golden set is labelled (run `ramz label draft` again)")
    return 0 if summary.failed == 0 else 3


def run_finalize(cfg: dict, clips: list[dict], dups: list[dict]) -> int:
    import pandas as pd
    speakers = load_speakers(cfg)
    if not speakers:
        print(f"label finalize: {resolve_path(cfg, 'speakers_csv')} not found; assign speakers first (`ramz label speakers`)")
        return 1
    problems = [p for p in check_speakers(speakers, clips) if "ignored" not in p]
    if problems:
        print("label finalize: fix speakers.csv first:\n  " + "\n  ".join(problems))
        return 1
    draft = {r["clip_id"]: r for r in _nan_to_none(pd.read_parquet(resolve_path(cfg, "labels_draft")).to_dict("records"))}
    gpath = resolve_path(cfg, "labels_dir") / "golden_ids.json"
    golden_ids = set(json.loads(gpath.read_text(encoding="utf-8"))) if gpath.is_file() else set()
    segs = _nan_to_none(pd.read_parquet(resolve_path(cfg, "segments_table")).to_dict("records"))
    golden = _by_clip(resolve_path(cfg, "golden_csv"))
    out = resolve_path(cfg, "labels_csv")
    kept: list[str] = []
    labels = build_labels(cfg, clips, draft, segs, speakers, _by_clip(resolve_path(cfg, "label_review_csv")), golden, golden_ids,
                          previous=_by_clip(out), changed=kept)
    for k in kept:
        print("  KEPT approved label:", k)
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=LABEL_COLUMNS, lineterminator="\n")
        w.writeheader()
        w.writerows(labels)
    phrases, official, roman = _phrase_maps(cfg)
    cov = coverage(labels, [p["id"] for p in phrases if (p.get("in_30_phrase_script") or "").strip() == "1"])
    rep = write_label_report(cfg, labels, cov, golden_ids, golden, draft, roman, segs)
    st = Counter("excluded" if r["excluded"] else ("approved" if r["approved_by"] else "awaiting review") for r in labels)
    print(f"labels: {out} ({len(labels)} clips: {dict(st)}); report: {rep}")
    return 0


def confused_pairs(items: list[tuple[str, str]]) -> tuple[Counter, int]:
    """Unordered (automatic, final) phrase pairs that differ, and the number of misses."""
    c: Counter = Counter()
    for auto, final in items:
        if auto != final:
            c[tuple(sorted([auto or "none", final or "none"]))] += 1
    return c, sum(c.values())


def confusion_section(labels: list[dict], draft: dict[str, dict], segs: list[dict], roman: dict[str, str],
                      frozen: Optional[dict[str, dict]] = None) -> list[str]:
    """Which phrases the automatic labelling mixed up, against the final labels: whole files under both rules (as they were
    used for the golden set and the review when `frozen` is given), and the Stage 2b segment proposals."""
    from .inspection_report import _md_table
    final = {r["clip_id"]: r["phrase_id"] for r in labels if r["approved_by"] and not r["excluded"] and r["phrase_id"]}
    if frozen:
        whole = [(f["whole_clip_rule"] or "", final[c]) for c, f in frozen.items() if c in final]
        lip = [(f["original_rule"] or "", final[c]) for c, f in frozen.items() if c in final]
    else:
        whole = [(d.get("filename_phrase_id") or d.get("whole_clip_phrase_id") or d.get("lip_phrase_id") or "", final[c])
                 for c, d in draft.items() if c in final]
        lip = [(d.get("filename_phrase_id") or d.get("lip_phrase_id") or "", final[c]) for c, d in draft.items() if c in final]
    seg = [(s.get("proposed_phrase_id") or "", s.get("phrase_id") or "") for s in segs if s.get("review_decision") == "approved"]
    out = []
    for name, items in (("Whole files, whole-clip rule", whole), ("Whole files, original rule (lip window first)", lip),
                        ("Long-recording segments (Stage 2b proposals)", seg)):
        c, miss = confused_pairs(items)
        out += ["", f"{name}: {len(items) - miss} of {len(items)} right, {miss} wrong.", ""]
        if c:
            out.append(_md_table(["times", "phrase", "", "confused with", ""],
                                 [[n, a, roman.get(a, ""), b, roman.get(b, "")] for (a, b), n in c.most_common()]))
    return out


def rule_scores(labels: list[dict], golden_ids: set[str], golden: dict[str, dict], draft: dict[str, dict],
                frozen: Optional[dict[str, dict]] = None) -> list[str]:
    """Both proposal rules, scored truthfully (D024, D026).
    - `frozen` (data/metadata/label_proposals_frozen.csv): the proposals of each rule exactly as they were when the golden set
      was labelled and when Mahnoor reviewed. Golden set: the ORIGINAL rule (lip window first) was scored blind; the
      WHOLE-CLIP rule was chosen after seeing the golden set, so its golden score is NOT blind. Independent check: both
      rules against her final labels of the other whole files; not fully blind either (the page showed the whole-clip proposal).
    - The CURRENT rules (refined afterwards, D026) are scored on the same labels too: in-sample, never a test score."""
    from .inspection_report import _md_table
    def lip_rule(d: dict) -> str:    # original rule: filename label, else the lip-window transcript
        return d.get("filename_phrase_id") or d.get("lip_phrase_id") or ""
    def whole_rule(d: dict) -> str:  # whole-clip rule: filename label, else whole clip, else lip window
        return d.get("filename_phrase_id") or d.get("whole_clip_phrase_id") or d.get("lip_phrase_id") or ""
    frozen = frozen or {}
    then_lip = (lambda c: frozen[c]["original_rule"]) if frozen else (lambda c: lip_rule(draft.get(c, {})))
    then_whole = (lambda c: frozen[c]["whole_clip_rule"]) if frozen else (lambda c: whole_rule(draft.get(c, {})))
    when = " (proposals frozen as they were then)" if frozen else ""
    out = []
    done = sorted(g for g in golden_ids if golden.get(g, {}).get("phrase_id"))
    if done:
        a = sum(then_lip(g) == golden[g]["phrase_id"] for g in done)
        b = sum(then_whole(g) == golden[g]["phrase_id"] for g in done)
        out += [f"Golden set ({len(done)} whole files labelled blind by Mahnoor){when}:", "",
                f"- original rule (lip window first): **{a} of {len(done)}** - a blind score;",
                f"- whole-clip rule (used since 2026-11-15): **{b} of {len(done)}** - NOT a blind score: this rule was chosen after "
                "looking at the golden set.", ""]
        out.append(_md_table(["clip_id", "Mahnoor (blind)", "original rule", "whole-clip rule"],
                             [[g, golden[g]["phrase_id"], then_lip(g), then_whole(g)] for g in done]))
    final = {r["clip_id"]: r["phrase_id"] for r in labels if r["approved_by"] and not r["excluded"] and r["phrase_id"]
             and r["clip_id"] in draft and r["clip_id"] not in golden_ids and (not frozen or r["clip_id"] in frozen)}
    if final:
        a = sum(then_lip(c) == p for c, p in final.items())
        b = sum(then_whole(c) == p for c, p in final.items())
        out += ["", f"Independent check on the other {len(final)} whole files with a final label from Mahnoor's review{when}: "
                f"original rule **{a} of {len(final)}**, whole-clip rule **{b} of {len(final)}**. The review page showed the "
                "whole-clip proposal, so this check is not fully blind either."]
    if frozen and (done or final):
        allc = {**{g: golden[g]["phrase_id"] for g in done}, **final}
        a = sum(lip_rule(draft.get(c, {})) == p for c, p in allc.items())
        b = sum(whole_rule(draft.get(c, {})) == p for c, p in allc.items())
        out += ["", f"Current rules (refined AFTER the review, D026: each session matched only against its phrase set, deterministic "
                f"tie-breaking) on the same {len(allc)} labels: original rule {a}, whole-clip rule {b}. These are IN-SAMPLE "
                "numbers (the refinements were made after seeing the labels) and must never be quoted as test scores."]
    return out or ["_No golden labels or reviewed labels yet._"]


def write_label_report(cfg: dict, labels: list[dict], cov: dict, golden_ids: set[str], golden: dict[str, dict],
                       draft: dict[str, dict], roman: dict[str, str], segs: Optional[list[dict]] = None) -> Path:
    from .inspection_report import _md_table
    out = resolve_path(cfg, "reports_dir") / "labels"
    out.mkdir(parents=True, exist_ok=True)
    st = Counter(("excluded" if r["excluded"] else "approved" if r["approved_by"] else "awaiting review", r["label_source"]) for r in labels)
    L = ["# Stage 3 labels", "", f"Generated {datetime.now(timezone.utc).isoformat(timespec='seconds')}. Urdu text: phrases.csv only.", "",
         "## 1. Status", "", _md_table(["status", "source", "clips"], [[a, b, n] for (a, b), n in sorted(st.items())])]
    frozen = _by_clip(resolve_path(cfg, "label_proposals_frozen"))
    L += ["", "## 2. How good are the automatic labels?", ""] + rule_scores(labels, golden_ids, golden, draft, frozen)
    L += ["", "### Confused phrase pairs (automatic proposal as used in the review vs final label)"] +         confusion_section(labels, draft, segs or [], roman, frozen)
    sp, n = cov["speakers"], cfg["labels"]["min_speakers_per_phrase"]
    L += ["", "## 3. Clips per speaker", "", _md_table(["speaker", "clips"], [[s, cov["per_speaker"][s]] for s in sp]),
          "", "## 4. Clips per phrase and phrases x speakers", "",
          _md_table(["phrase", "roman", "clips", "speakers", *sp], [[p, roman.get(p, ""), cov["per_phrase"][p], cov["speakers_per_phrase"][p],
                                                                     *[cov["table"][p][s] or "" for s in sp]] for p in cov["table"]]),
          "", f"## 5. Phrases with fewer than {n} speakers", "",
          ", ".join(f"{p} ({cov['speakers_per_phrase'][p]})" for p in cov["table"] if cov["speakers_per_phrase"][p] < n) or "none"]
    tracked = resolve_path(cfg, "labels_report_tracked")   # same text, committed: ids, phrases and counts only (no images, no audio)
    tracked.parent.mkdir(parents=True, exist_ok=True)
    tracked.write_text(chr(10).join(L) + chr(10), encoding="utf-8")
    p = out / "REPORT.md"
    p.write_text("\n".join(L) + "\n", encoding="utf-8")
    return p
