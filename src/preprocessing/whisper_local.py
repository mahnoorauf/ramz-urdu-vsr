"""Local Whisper (faster-whisper, CPU int8). Audio never leaves this machine; the model files are downloaded
once into paths.whisper_cache. Transcripts are cached per clip and model in paths.transcripts_dir.

Model choice (D018): `whisper.model` (large-v3) is the target for final labels. On a machine where it does not
fit in memory, `whisper.draft_model` is used and every result carries `needs_recheck = True`, to be re-run with
large-v3 on a bigger machine before labels are final.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np

from .config import resolve_path
from .runinfo import write_sidecar

_MODELS: dict[str, Any] = {}


def chosen_model(cfg: dict, ram_gb: Optional[float] = None) -> tuple[str, bool]:
    """(model name, needs_recheck). `whisper.use`: 'model', 'draft', or 'auto' = draft when this machine's total
    RAM is below `model_min_ram_gb` (large-v3 at int8 needs ~3 GB on top of everything else running)."""
    w = cfg["whisper"]
    use = w.get("use", "auto")
    if use == "auto":
        if ram_gb is None:
            from .cli import _ram_gb
            ram_gb = _ram_gb()
        use = "draft" if ram_gb is not None and ram_gb < w["model_min_ram_gb"] else "model"
    if use == "draft":
        return w["draft_model"], True
    return w["model"], False


def transcript_path(cfg: dict, clip_id: str, model: str) -> Path:
    return resolve_path(cfg, "transcripts_dir") / f"{clip_id}__{model}.json"


def _load(model: str, cfg: dict):
    if model not in _MODELS:
        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")   # Windows without symlinks: harmless copy mode
        from faster_whisper import WhisperModel
        w = cfg["whisper"]
        root = resolve_path(cfg, "whisper_cache")
        root.mkdir(parents=True, exist_ok=True)
        _MODELS[model] = WhisperModel(model, device=w["device"], compute_type=w["compute_type"],
                                      download_root=str(root), cpu_threads=w.get("cpu_threads", 0))
    return _MODELS[model]


def peak_memory_gb() -> Optional[float]:
    """Peak working set of this process (Windows) or max RSS (elsewhere), in GB."""
    try:
        import ctypes
        from ctypes import wintypes

        class PMC(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD), ("PeakWorkingSetSize", ctypes.c_size_t),
                        ("WorkingSetSize", ctypes.c_size_t), ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPagedPoolUsage", ctypes.c_size_t), ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaNonPagedPoolUsage", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t),
                        ("PeakPagefileUsage", ctypes.c_size_t)]
        k32, psapi = ctypes.WinDLL("kernel32"), ctypes.WinDLL("psapi")
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
        c = PMC()
        c.cb = ctypes.sizeof(PMC)
        if psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(c), c.cb):
            return round(c.PeakWorkingSetSize / 2**30, 2)
    except (AttributeError, OSError):
        pass
    try:
        import resource
        return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 2)
    except (ImportError, AttributeError):
        return None


def transcribe_array(cfg: dict, key: str, x, force: bool = False) -> dict:
    """Transcript of a short 16 kHz mono array (one segment), cached as transcripts_dir/segments/<key>__<model>.json."""
    from .config import config_hash
    model, recheck = chosen_model(cfg)
    w = cfg["whisper"]
    settings = config_hash({"s": {k: w[k] for k in ("language", "beam_size", "compute_type")} | w["segment"]}, ["s"], 8)
    out = resolve_path(cfg, "transcripts_dir") / "segments" / f"{key}__{model}__{settings}.json"
    if out.is_file() and not force:
        return json.loads(out.read_text(encoding="utf-8"))
    sw = w["segment"]
    # one short phrase: cap the length and forbid repeated word pairs (Whisper loops on short, quiet audio)
    segs, info = _load(model, cfg).transcribe(x, language=w["language"], beam_size=w["beam_size"], temperature=0.0,
                                              condition_on_previous_text=False, vad_filter=False,
                                              max_new_tokens=sw["max_new_tokens"], no_repeat_ngram_size=sw["no_repeat_ngram_size"])
    segs = list(segs)
    text = " ".join(s.text.strip() for s in segs).strip()
    words = text.split()
    collapsed = [t for i, t in enumerate(words) if i == 0 or t != words[i - 1]]
    rec = {"key": key, "model": model, "needs_recheck": recheck, "text": " ".join(collapsed),
           "repetition_removed": len(collapsed) < len(words),
           "avg_logprob": round(float(np.mean([s.avg_logprob for s in segs])), 3) if segs else None,
           "no_speech_prob": round(float(np.max([s.no_speech_prob for s in segs])), 3) if segs else None}
    write_sidecar(out, rec)
    return rec


def transcribe(cfg: dict, clip_id: str, wav: Path, force: bool = False) -> dict:
    """Whole-file transcript with word timestamps (cached). Returns
    {model, needs_recheck, language, segments: [{start, end, text}], words: [{start, end, word, prob}], ...}."""
    model, recheck = chosen_model(cfg)
    out = transcript_path(cfg, clip_id, model)
    if out.is_file() and not force:
        return json.loads(out.read_text(encoding="utf-8"))
    from .audio import read_wav
    w = cfg["whisper"]
    t0 = time.time()
    m = _load(model, cfg)
    x, fs = read_wav(Path(wav))   # the Stage 2 16 kHz WAV as an array (faster-whisper 1.2.1's own decoder breaks on PyAV 19)
    if fs != 16000:
        raise ValueError(f"{wav}: Whisper needs 16 kHz audio, got {fs}")
    segs, info = m.transcribe(x, language=w["language"], beam_size=w["beam_size"], temperature=0.0,
                              word_timestamps=True, condition_on_previous_text=False, vad_filter=False)
    S, W = [], []
    for s in segs:
        S.append({"start": round(s.start, 3), "end": round(s.end, 3), "text": s.text.strip(),
                  "avg_logprob": round(s.avg_logprob, 3), "no_speech_prob": round(s.no_speech_prob, 3)})
        for wd in s.words or []:
            W.append({"start": round(wd.start, 3), "end": round(wd.end, 3), "word": wd.word.strip(), "prob": round(wd.probability, 3)})
    rec = {"clip_id": clip_id, "model": model, "needs_recheck": recheck, "language": info.language,
           "language_prob": round(info.language_probability, 3), "duration_s": round(info.duration, 3),
           "segments": S, "words": W, "seconds": round(time.time() - t0, 1), "peak_memory_gb": peak_memory_gb(),
           "config": {k: w[k] for k in ("language", "beam_size", "compute_type", "device")}}
    write_sidecar(out, rec)
    return rec
