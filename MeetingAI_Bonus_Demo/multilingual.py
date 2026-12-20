"""Multilingual ASR with per-chunk language detection and speaker diarization."""
import numpy as np, librosa, torch
from pathlib import Path
from speechbrain.utils.fetching import LocalStrategy
ROOT = Path(__file__).resolve().parent
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from transformers import WhisperProcessor, WhisperForConditionalGeneration
from transformers.models.whisper.tokenization_whisper import LANGUAGES

SR, MAX_LEN = 16000, 30.0
DEV = "cuda" if torch.cuda.is_available() else "cpu"
_cache = {}

def whisper(name="openai/whisper-small"):
    if name not in _cache:
        _cache[name] = (WhisperProcessor.from_pretrained(str(ROOT / "models/whisper-small"), local_files_only=True),
                        WhisperForConditionalGeneration.from_pretrained(str(ROOT / "models/whisper-small"), local_files_only=True, use_safetensors=True).to(DEV).eval())
    return _cache[name]

def ecapa():
    if "ecapa" not in _cache:
        try: from speechbrain.inference.speaker import EncoderClassifier
        except ImportError: from speechbrain.pretrained import EncoderClassifier
        _cache["ecapa"] = EncoderClassifier.from_hparams(
            source=str(ROOT / "models/ecapa"), savedir=str(ROOT / "models/ecapa_runtime"), local_strategy=LocalStrategy.COPY, overrides={"pretrained_path": str(ROOT / "models/ecapa")}, run_opts={"device": DEV})
    return _cache["ecapa"]

def load_audio(path):
    y, _ = librosa.load(path, sr=SR, mono=True)
    if y.size == 0: raise ValueError("Empty audio")
    return y / (np.max(np.abs(y)) + 1e-9)

def vad(y, frame=0.03, ratio=0.1, gap=0.4, min_len=0.3):
    """Energy VAD. Chunk boundaries remain on the original 16 kHz timeline."""
    n = int(frame * SR)
    rms = librosa.feature.rms(y=y, frame_length=n, hop_length=n)[0]
    if rms.max() < 1e-4: return []
    speech = rms > ratio * np.percentile(rms, 95)
    iv, s = [], None
    for i, v in enumerate(speech):
        if v and s is None: s = i * frame
        if not v and s is not None: iv.append([s, i * frame]); s = None
    if s is not None: iv.append([s, len(speech) * frame])
    merged = []
    for a, b in iv:
        if merged and a - merged[-1][1] < gap: merged[-1][1] = b
        else: merged.append([a, b])
    out = []
    for a, b in merged:
        if b - a < min_len: continue
        while b - a > MAX_LEN: out.append((a, a + MAX_LEN)); a += MAX_LEN
        out.append((a, b))
    return out

@torch.no_grad()
def detect_language(p, m, feats):
    tok = p.tokenizer
    # Rank against every language token exposed by this Whisper tokenizer.
    codes = [c for c in LANGUAGES if tok.convert_tokens_to_ids(f"<|{c}|>") != tok.unk_token_id]
    ids = [tok.convert_tokens_to_ids(f"<|{c}|>") for c in codes]
    start = tok.convert_tokens_to_ids("<|startoftranscript|>")
    logits = m(input_features=feats, decoder_input_ids=torch.tensor([[start]], device=DEV)).logits[0, -1]
    prob = torch.softmax(logits[ids], -1)
    i = int(prob.argmax())
    return codes[i], float(prob[i])

def dedupe(prev, cur):
    a, b = prev.lower().split(), cur.split()
    for k in range(min(len(a), len(b), 8), 0, -1):
        if a[-k:] == [w.lower() for w in b[:k]]: return " ".join(b[k:])
    return cur

@torch.no_grad()
def transcribe_chunks(y, chunks, translate=False, model="openai/whisper-small"):
    p, m = whisper(model); res, prev = [], ""
    for a, b in chunks:
        f = p(y[int(a * SR):int(b * SR)], sampling_rate=SR, return_tensors="pt").input_features.to(DEV)
        lang, conf = detect_language(p, m, f)
        if conf < 0.4 and res: lang = res[-1]["lang"]
        ids = m.generate(input_features=f, language=lang, task="translate" if translate else "transcribe")
        text = dedupe(prev, p.batch_decode(ids, skip_special_tokens=True)[0].strip())
        if text:
            res.append(dict(start=a, end=b, lang=lang, language=LANGUAGES[lang].title(),
                            confidence=round(conf, 2), text=text)); prev = text
    return res

@torch.no_grad()
def diarize(y, chunks, k=None, win=1.5, hop=0.75):
    clf, W = ecapa(), []
    for a, b in chunks:
        t = a
        while t < b:
            e = min(t + win, b)
            if e - t >= 0.5:
                audio = torch.tensor(y[int(t * SR):int(e * SR)], dtype=torch.float32)[None].to(DEV)
                emb = clf.encode_batch(audio).squeeze().cpu().numpy()
                W.append((t, e, emb / (np.linalg.norm(emb) + 1e-9)))
            t += hop
    if not W: return []
    X, lab = np.stack([w[2] for w in W]), np.zeros(len(W), int)
    if k is None:
        best = 0.12
        for c in range(2, min(8, len(W) - 1) + 1):
            l = KMeans(n_clusters=c, n_init=10, random_state=0).fit_predict(X)
            if np.bincount(l).min() < 2: continue
            sc = silhouette_score(X, l, metric="cosine")
            if sc > best: best, lab = sc, l
    else:
        k = max(1, min(int(k), len(W)))
        if k > 1: lab = KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(X)
    return [(w[0], w[1], int(l)) for w, l in zip(W, lab)]

def process(path, n_speakers=None, translate=False):
    y = load_audio(path); chunks = vad(y)
    if not chunks: return []
    segs = transcribe_chunks(y, chunks, translate)
    wins = diarize(y, chunks, n_speakers)
    order, out = {}, []
    for s in segs:
        ov = {}
        for a, b, label in wins:
            overlap = min(b, s["end"]) - max(a, s["start"])
            if overlap > 0: ov[label] = ov.get(label, 0) + overlap
        label = max(ov, key=ov.get) if ov else (list(order)[-1] if order else 0)
        order.setdefault(label, len(order) + 1); s["speaker"] = f"Speaker {order[label]}"
        # Keep boundaries as independently timed utterances, not merged across pauses.
        out.append(s)
    for s in out: s["start"], s["end"] = round(s["start"], 2), round(s["end"], 2)
    return out

if __name__ == "__main__":
    import sys, json
    print(json.dumps(process(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else None), ensure_ascii=False, indent=2))
