"""MeetingAI speaker diarization."""
import numpy as np

SAMPLE_RATE = 16000
WINDOW_SEC = 1.5
HOP_SEC = 0.75


def make_windows(chunks):
    windows = []
    size = int(WINDOW_SEC * SAMPLE_RATE)
    hop = int(HOP_SEC * SAMPLE_RATE)

    for chunk in chunks:
        audio = np.asarray(chunk["audio_array"], dtype=np.float32)
        offset = float(chunk["start_sec"])

        if audio.ndim != 1:
            raise ValueError("Expected mono audio")

        if chunk["sample_rate"] != SAMPLE_RATE:
            raise ValueError("Expected 16000 Hz audio")

        if not np.isfinite(audio).all():
            raise ValueError("Invalid audio samples")

        if len(audio) == 0:
            continue

        starts = list(range(0, max(1, len(audio) - size + 1), hop))
        last = max(0, len(audio) - size)

        if starts[-1] != last:
            starts.append(last)

        for start in starts:
            end = min(start + size, len(audio))
            segment = audio[start:end]

            padded = np.pad(
                segment, (0, size - len(segment))
            ).astype(np.float32)

            windows.append({
                "chunk_id": chunk["chunk_id"],
                "start_sec": offset + start / SAMPLE_RATE,
                "end_sec": offset + end / SAMPLE_RATE,
                "audio_array": padded,
                "valid_samples": len(segment)
            })

    return windows


def extract_embeddings(windows, batch_size=16):
    import torch
    from pathlib import Path
    from speechbrain.inference.speaker import EncoderClassifier
    from speechbrain.utils.fetching import LocalStrategy

    if not windows:
        return np.empty((0, 192), dtype=np.float32)

    if batch_size < 1:
        raise ValueError("Invalid batch size")

    device = "cuda" if torch.cuda.is_available() else "cpu"

    model_dir = Path(__file__).resolve().parents[1] / "models" / "ecapa"

    if not (model_dir / "hyperparams.yaml").is_file():
        raise FileNotFoundError(model_dir)

    encoder = EncoderClassifier.from_hparams(
        source=str(model_dir),
        savedir=str(model_dir),
        run_opts={"device": device},
        local_strategy=LocalStrategy.COPY
    )

    encoder.eval()
    embeddings = []

    with torch.inference_mode():
        for i in range(0, len(windows), batch_size):
            batch = windows[i:i + batch_size]

            audio = torch.from_numpy(
                np.stack([w["audio_array"] for w in batch])
            ).float().to(device)

            lengths = torch.tensor(
                [
                    w["valid_samples"] / len(w["audio_array"])
                    for w in batch
                ],
                dtype=torch.float32,
                device=device
            )

            vectors = encoder.encode_batch(
                audio, wav_lens=lengths
            ).reshape(len(batch), -1)

            if vectors.shape[1] != 192:
                raise RuntimeError("Unexpected embedding dimension")

            if not torch.isfinite(vectors).all():
                raise RuntimeError("Non-finite embeddings")

            embeddings.append(vectors.cpu().numpy())

    return np.concatenate(embeddings, axis=0).astype(np.float32)


def normalize_embeddings(embeddings):
    embeddings = np.asarray(embeddings, dtype=np.float32)

    if embeddings.ndim != 2 or embeddings.shape[1] != 192:
        raise ValueError("Expected embeddings with shape (N, 192)")

    if not np.isfinite(embeddings).all():
        raise ValueError("Non-finite embeddings")

    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)

    if np.any(norms <= 1e-8):
        raise ValueError("Zero-norm embeddings")

    return embeddings / norms


def cluster_embeddings(embeddings, n_speakers):
    from sklearn.cluster import KMeans

    if isinstance(n_speakers, bool) or not isinstance(
        n_speakers, (int, np.integer)
    ):
        raise ValueError("Speaker count must be an integer")

    if n_speakers not in (2, 3, 4):
        raise ValueError("Speaker count must be 2, 3 or 4")

    normalized = normalize_embeddings(embeddings)

    if len(normalized) < n_speakers:
        raise ValueError("Insufficient windows for speaker count")

    model = KMeans(
        n_clusters=n_speakers,
        random_state=0,
        n_init=10
    )

    labels = model.fit_predict(normalized)

    if len(np.unique(labels)) != n_speakers:
        raise ValueError("Insufficient distinct speaker clusters")

    # Stable speaker numbering by first chronological appearance.
    mapping = {}
    ordered_labels = []

    for label in labels:
        label = int(label)

        if label not in mapping:
            mapping[label] = len(mapping) + 1

        ordered_labels.append(mapping[label])

    return np.asarray(ordered_labels, dtype=np.int64)


def merge_speaker_turns(windows, labels):
    if len(windows) != len(labels):
        raise ValueError("Windows and labels count mismatch")

    if not windows:
        return []

    turns = []
    groups = []

    for window, label in zip(windows, labels):
        if not groups or groups[-1][0][0]["chunk_id"] != window["chunk_id"]:
            groups.append([])

        groups[-1].append((window, int(label)))

    for group in groups:
        centers = [
            (w["start_sec"] + w["end_sec"]) / 2
            for w, _ in group
        ]

        boundaries = [group[0][0]["start_sec"]]

        for i in range(len(centers) - 1):
            boundaries.append(
                (centers[i] + centers[i + 1]) / 2
            )

        boundaries.append(group[-1][0]["end_sec"])

        for i, (_, label) in enumerate(group):
            start = float(boundaries[i])
            end = float(boundaries[i + 1])

            if end <= start:
                raise ValueError("Invalid speaker turn duration")

            speaker_id = f"Speaker {label}"

            if turns and start < turns[-1]["end_sec"] - 1e-6:
                raise ValueError("Overlapping or unordered chunks")

            if (
                turns
                and turns[-1]["speaker_id"] == speaker_id
                and abs(turns[-1]["end_sec"] - start) <= 1e-6
            ):
                turns[-1]["end_sec"] = end
            else:
                turns.append({
                    "start_sec": start,
                    "end_sec": end,
                    "speaker_id": speaker_id
                })

    return turns


def diarize(chunks: list[dict], *, n_speakers: int) -> list[dict]:
    if (
        isinstance(n_speakers, bool)
        or not isinstance(n_speakers, (int, np.integer))
        or n_speakers not in (2, 3, 4)
    ):
        raise ValueError("Speaker count must be 2, 3 or 4")

    previous_end = 0.0
    source = None
    seen_ids = set()

    required = {
        "chunk_id", "source_file", "start_sec", "end_sec",
        "sample_rate", "channels", "audio_array"
    }

    for chunk in chunks:
        if not isinstance(chunk, dict):
            raise ValueError("Each chunk must be a dictionary")

        missing = required.difference(chunk)
        if missing:
            raise ValueError(f"Missing fields: {sorted(missing)}")

        chunk_id = chunk["chunk_id"]

        if type(chunk_id) is not int or chunk_id < 1 or chunk_id in seen_ids:
            raise ValueError("Require unique positive integer chunk IDs")

        seen_ids.add(chunk_id)

        name = chunk["source_file"]
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Invalid source file")

        if source is not None and source != name:
            raise ValueError("Process one recording at a time")

        source = name

        if any(
            isinstance(chunk[key], (bool, str))
            or not isinstance(
                chunk[key], (int, float, np.integer, np.floating)
            )
            for key in ("start_sec", "end_sec")
        ):
            raise ValueError("Times must be numeric seconds")

        start = float(chunk["start_sec"])
        end = float(chunk["end_sec"])
        audio = chunk["audio_array"]

        if not isinstance(audio, np.ndarray):
            raise ValueError("Expected numpy audio array")

        if audio.dtype != np.float32 or audio.ndim != 1:
            raise ValueError("Expected mono float32 audio")

        if chunk["channels"] != 1 or chunk["sample_rate"] != 16000:
            raise ValueError("Expected mono 16000 Hz audio")

        if not 0 < len(audio) <= 480000:
            raise ValueError("Invalid chunk length")

        if not np.isfinite(audio).all():
            raise ValueError("Non-finite audio")

        if np.max(np.abs(audio)) > 1.00001:
            raise ValueError("Audio outside normalized range")

        if not np.isfinite([start, end]).all():
            raise ValueError("Invalid timestamps")

        if start < 0 or end <= start:
            raise ValueError("Invalid chunk timestamps")

        if (
            end - start > 30 + 1e-9
            or abs((end - start) * 16000 - len(audio)) > 1.00001
        ):
            raise ValueError("Chunk duration mismatch")

        if start < previous_end:
            raise ValueError("Chunks must be ordered and non-overlapping")

        previous_end = end

    windows = make_windows(chunks)

    if not windows:
        return []

    if len(windows) < n_speakers:
        raise ValueError("Insufficient speech windows")

    embeddings = extract_embeddings(windows)
    labels = cluster_embeddings(embeddings, n_speakers)

    return merge_speaker_turns(windows, labels)
