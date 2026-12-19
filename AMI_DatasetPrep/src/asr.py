"""MeetingAI English ASR for one recording. No I/O or model load on import.

Public API: transcribe_chunks(chunks, *, model_id) -> list of timed rows.
Use transcribe_with_report for retry, timing quality and review details.
"""
from __future__ import annotations

import logging
import math
import re
import threading
import time
from contextlib import nullcontext
from copy import deepcopy
from itertools import groupby
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE = "openai/whisper-small.en"
ADAPTER = ROOT / "models" / "sadek_whisper_small_en_lora" / "best_adapter"
RATE = 16000
LIMIT = 30 * RATE
_LOG = logging.getLogger(__name__)
_LOCK = threading.RLock()
_ENGINE = None


class ModelUnavailable(RuntimeError):
    """Map to MODEL_UNAVAILABLE in the app. Never substitute another mode."""


def _validate(chunks, mode):
    if mode not in ("baseline", "fine_tuned"):
        raise ValueError("Use baseline or fine_tuned. Route the bonus separately.")
    seen = set()
    previous = 0.0
    source = None
    for c in chunks:
        if not isinstance(c, dict):
            raise ValueError("Each chunk must be a dictionary")
        needed = {"chunk_id", "source_file", "start_sec", "end_sec",
                  "sample_rate", "channels", "audio_array"}
        missing = needed.difference(c)
        if missing:
            raise ValueError(f"Missing fields: {sorted(missing)}")
        i = c["chunk_id"]
        if type(i) is not int or i < 1 or i in seen:
            raise ValueError("Require unique positive integer chunk IDs")
        seen.add(i)
        name = c["source_file"]
        if not isinstance(name, str) or not name.strip() or source not in (None, name):
            raise ValueError("Pass one recording per call")
        source = name
        if any(isinstance(c[key], (bool, str)) or not isinstance(c[key], (int, float, np.integer, np.floating))
               for key in ("start_sec", "end_sec")):
            raise ValueError("Times must be numeric seconds")
        a, b = float(c["start_sec"]), float(c["end_sec"])
        y = c["audio_array"]
        if (c["sample_rate"] != RATE or c["channels"] != 1 or
                not isinstance(y, np.ndarray) or y.dtype != np.float32 or y.ndim != 1):
            raise ValueError(f"Chunk {i}: expected mono float32 NumPy array, 16000 Hz")
        if not (math.isfinite(a) and math.isfinite(b) and 0 <= a < b and a >= previous):
            raise ValueError(f"Chunk {i}: invalid, unordered or overlapping times")
        if (not 0 < len(y) <= LIMIT or b - a > 30 + 1e-9 or
                abs((b - a)*RATE - len(y)) > 1.00001):
            raise ValueError(f"Chunk {i}: use sample-accurate times, max 30 s")
        if not np.isfinite(y).all() or np.max(np.abs(y)) > 1.00001:
            raise ValueError(f"Chunk {i}: invalid samples or amplitude exceeds 1")
        previous = b


def _words(text):
    return re.sub(r"[^\w\s']", "", text.lower()).split()


def _problem(parts):
    words = _words(" ".join(x[2] for x in parts))
    if not words:
        return "empty"
    if any(sum(1 for _ in run) >= 10 for _, run in groupby(words)):
        return "repetition"
    return None


def _parts(ids, tokenizer, timestamp_zero, duration):
    """Split on Whisper's 20 ms timestamp tokens. Keep unpaired text visible."""
    start = None
    text_ids = []
    out = []
    cursor = 0.0

    def flush(stop):
        nonlocal cursor
        if not text_ids:
            return
        text = tokenizer.decode(text_ids, skip_special_tokens=True).strip()
        text_ids.clear()
        if not text:
            return
        left = max(cursor, start if start is not None else 0.0)
        right = min(duration, stop if stop is not None else duration)
        if right <= left:
            # A predicted span lies entirely in padded audio. Mark for review.
            out.append((0.0, duration, text, "chunk_bounds"))
            return
        quality = "whisper"
        if start is None or stop is None:
            quality = "chunk_bounds"
        elif stop > duration + 0.02 or start < cursor:
            quality = "clipped"
        out.append((left, right, text, quality))
        cursor = right

    for token in ids:
        if timestamp_zero <= token <= timestamp_zero + 1500:
            t = (token - timestamp_zero) * 0.02
            flush(t)
            start = t
        else:
            text_ids.append(token)
    flush(None)
    if any(out[i][0] < out[i-1][1] for i in range(1, len(out))):
        return [(0.0, duration, " ".join(p[2] for p in out), "chunk_bounds")]
    return out


class _Whisper:
    def __init__(self):
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.processor = WhisperProcessor.from_pretrained(BASE, local_files_only=True)
        self.base = WhisperForConditionalGeneration.from_pretrained(
            BASE, dtype=self.dtype, use_safetensors=True, local_files_only=True
        ).to(self.device).eval()
        self.base.config.use_cache = True
        self.adapter = None
        tok = self.processor.tokenizer
        self.zero = tok.convert_tokens_to_ids("<|0.00|>")
        if self.zero is None or tok.convert_tokens_to_ids("<|30.00|>") != self.zero + 1500:
            raise ModelUnavailable("Unexpected Whisper timestamp vocabulary")

    def attach(self):
        from peft import PeftModel
        for name in ("adapter_config.json", "adapter_model.safetensors"):
            if not (ADAPTER / name).is_file():
                raise ModelUnavailable(f"Missing {ADAPTER / name}")
        self.adapter = PeftModel.from_pretrained(
            self.base, str(ADAPTER), local_files_only=True, is_trainable=False
        ).eval()

    def decode(self, y, mode, retry):
        import torch
        if mode == "fine_tuned" and self.adapter is None:
            raise ModelUnavailable("No LoRA adapter attached")
        net = self.adapter if self.adapter is not None else self.base
        ctx = (self.adapter.disable_adapter()
               if mode == "baseline" and self.adapter is not None else nullcontext())
        cfg = deepcopy(self.base.generation_config)
        cfg.forced_decoder_ids = None
        cfg.suppress_tokens = []
        with torch.inference_mode(), ctx:
            batch = self.processor(np.ascontiguousarray(y), sampling_rate=RATE,
                                   return_tensors="pt", return_attention_mask=True)
            tokens = net.generate(
                input_features=batch.input_features.to(self.device, dtype=self.dtype),
                attention_mask=batch.attention_mask.to(self.device),
                generation_config=cfg, return_timestamps=True, do_sample=False,
                max_new_tokens=225, num_beams=1, no_repeat_ngram_size=4 if retry else 0
            )
            if isinstance(tokens, dict):
                tokens = tokens["sequences"]
            ids = tokens[0].detach().cpu().tolist()
        return _parts(ids, self.processor.tokenizer, self.zero, len(y)/RATE)


def _load(mode):
    global _ENGINE
    try:
        if _ENGINE is None:
            _ENGINE = _Whisper()
        if mode == "fine_tuned" and _ENGINE.adapter is None:
            _ENGINE.attach()
        return _ENGINE
    except Exception as exc:
        # A failed PEFT injection can partially mutate the base. Reload next call.
        _ENGINE = None
        raise ModelUnavailable(f"Cannot load {mode}. Check local cache for {BASE} "
                               f"and the selected model assets. {exc}") from exc


def _trim_boundary(prev, row):
    """Conservative phrase match near a hard 30 s cut. Keep short repetitions."""
    if not prev or abs(row["start_sec"] - prev["end_sec"]) > 0.12:
        return 0
    left = _words(prev["text"])
    raw = row["text"].split()
    right = _words(row["text"])
    if len(raw) != len(right):
        return 0
    for k in range(min(12, len(left), len(right)), 3, -1):
        if left[-k:] == right[:k] and len(set(right[:k])) >= 3:
            row["text"] = " ".join(raw[k:])
            return k
    return 0


def _run(chunks, mode, decoder):
    rows, report = [], []
    previous = None
    for c in chunks:
        start = time.perf_counter()
        audio = c["audio_array"]
        silent = not np.any(audio)
        parts = [] if silent else decoder(audio, mode, False)
        reason = _problem(parts)
        retry = bool(not silent and mode == "fine_tuned" and reason)
        if retry:
            parts = decoder(audio, mode, True)
        problem = _problem(parts)
        elapsed = time.perf_counter() - start
        flags = []
        if problem and not silent:
            flags.append(problem)
        hard_cut = (previous is not None and len(previous["audio_array"]) == LIMIT
                    and abs(float(c["start_sec"]) - float(previous["end_sec"])) <= 1/RATE)
        removed = 0
        count = 0
        for j, (a, b, text, quality) in enumerate(parts):
            if quality != "whisper" and quality not in flags:
                flags.append(quality)
            # Fail closed on persistent repetition. The report identifies lost speech.
            if problem:
                continue
            left = float(c["start_sec"])
            right = float(c["end_sec"])
            s, e = max(left, left+a), min(right, left+b)
            if not s < e:
                flags.append("bad_interval")
                continue
            row = dict(chunk_id=c["chunk_id"], start_sec=s, end_sec=e, text=text,
                       model_id=mode, language="English", processing_time=elapsed)
            if (j == 0 and hard_cut and rows and quality == "whisper"
                    and rows[-1]["chunk_id"] == previous["chunk_id"]):
                removed = _trim_boundary(rows[-1], row)
            if row["text"].strip():
                rows.append(row)
                count += 1
        report.append(dict(chunk_id=c["chunk_id"], attempts=0 if silent else 1+int(retry),
                           retry_reason=reason if retry else None, review=flags,
                           timing=[p[3] for p in parts], rows=count, silent=silent,
                           trimmed_words=removed, processing_time=elapsed))
        if flags:
            _LOG.warning("Chunk %s requires review: %s", c["chunk_id"], flags)
        previous = c
    return rows, report


def transcribe_with_report(chunks: list[dict], *, model_id: str) -> tuple[list[dict], list[dict]]:
    """Return (timed segments, per-chunk diagnostics). All output times are global."""
    _validate(chunks, model_id)
    if not chunks:
        return [], []
    with _LOCK:  # PEFT enable/disable modifies shared state.
        if not any(np.any(c["audio_array"]) for c in chunks):
            return _run(chunks, model_id, None)
        return _run(chunks, model_id, _load(model_id).decode)


def transcribe_chunks(chunks: list[dict], *, model_id: str) -> list[dict]:
    """Team v1 English ASR. Use transcribe_with_report for review warnings."""
    return transcribe_with_report(chunks, model_id=model_id)[0]
