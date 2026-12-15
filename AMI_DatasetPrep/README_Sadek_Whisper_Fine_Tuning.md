# Sadek's Whisper Fine-Tuning — MeetingAI

This README documents Sadek's Whisper training work and gives the application/integration member a reproducible way to load and try the saved LoRA adapter.

## Outcome

The project fine-tuned the English-only checkpoint `openai/whisper-small.en` on AMI meeting speech using LoRA. The best adapter was selected by **Validation WER** and saved for integration.

| Item | Result |
|---|---:|
| Training clips | 12,964 |
| Validation clips | 2,092 |
| Test clips | 2,826 |
| Training epochs | 1 |
| Best validation WER | 0.10748 (10.75%) |
| Best checkpoint step | 1,621 |
| Train loss | 0.54257 |
| Trainable LoRA parameters | 884,736 / 242,618,880 (0.3647%) |

The separately conducted final Test comparison on the same 2,826 clips produced:

| Model | Test WER | Total measured inference time | Average per clip |
|---|---:|---:|---:|
| Original Whisper | 0.22507 (22.51%) | 1,320.11 s (22.00 min) | 0.467 s |
| Fine-tuned Whisper | **0.10336 (10.34%)** | 2,048.63 s (34.14 min) | 0.725 s |

The fine-tuned model reduced WER by **12.17 percentage points**, or **54.08% relative** to the baseline. Its measured inference time was about **55.2% longer**. The Test WER and timing are from Hana's final comparison, not from model selection.

## Artifact locations

Project output root:

```text
AMI_DatasetPrep/models/sadek_whisper_small_en_lora/
```

Important files:

```text
models/
└── sadek_whisper_small_en_lora/
    ├── best_adapter/
    │   ├── adapter_config.json
    │   ├── adapter_model.safetensors
    │   └── processor/tokenizer files
    ├── best_validation_metrics.json
    ├── run_summary.json
    └── checkpoints/
```

For application inference, share **the complete `best_adapter/` directory** and retain access to the base model `openai/whisper-small.en`. A LoRA adapter is not a standalone full model. The `checkpoints/` directory is for training recovery and is not needed by the GUI. Keep the training notebook and run summaries with the project source.

## Dataset and split

The data was prepared from the AMI manual annotations and matching Mix-Headset WAV recordings. XML-derived speech clips were paired with their reference text and saved in manifests. Clips were mono/resampled to 16 kHz for Whisper, and clips were kept non-overlapping and at most 30 seconds.

The fixed meeting-level split was kept intact:

| Split | Meetings | Clips | Use |
|---|---|---:|---|
| Train | ES2002, ES2005–ES2010, ES2012–ES2013, ES2015–ES2016 | 12,964 | Fine-tuning |
| Validation | ES2003, ES2011 | 2,092 | Select best adapter |
| Test | ES2004, ES2014 | 2,826 | Final comparison only |

Test references were not passed to the model during inference or training. Test was used only after training for the final baseline-versus-fine-tuned comparison. Do not tune the model using the reported Test WER.

## Training method

- Base model: `openai/whisper-small.en`
- Method: LoRA / parameter-efficient fine-tuning
- LoRA rank: 8
- LoRA alpha: 16
- Target modules: `q_proj`, `v_proj`
- LoRA dropout: 0.05
- Bias: none
- Epochs: 1
- Per-device train/eval batch size: 1
- Gradient accumulation: 8
- Learning rate: 1e-4
- Warmup ratio: 0.03
- Mixed precision: FP16
- Optimizer: `adamw_torch`
- Gradient checkpointing: enabled with `use_reentrant=False`
- Seed: 42
- Validation: once per epoch; best adapter selected by Validation WER
- Checkpoint saving: every 100 optimizer steps; best adapter separately saved after validation

Whisper audio features were 80-bin Log-Mel features (the model input shape shown by the smoke test was 80 × 3000). Tokenized reference labels were padded and padding positions masked as -100 for loss calculation. The collator returns only `input_features` and `labels`.

The LoRA configuration intentionally omits `task_type`. Whisper receives audio as `input_features`; using PEFT's generic wrapper avoids injecting an incompatible `input_ids` argument into Whisper's forward method.

### Runtime and environment

Training was run locally on a Windows laptop with an NVIDIA GeForce RTX 4050 Laptop GPU, Python 3.11, PyTorch 2.5.1+cu121, Transformers 4.57.1, Accelerate 1.14.0, and PEFT 0.22.0.

The Trainer reported 1,621 steps, train loss 0.54257, and 7,839.18 seconds of training runtime (about 2 h 10 min 39 s; evaluation wall time is separate). A small 16-train/8-validation smoke test was run first to catch path, audio, precision, and training issues; its WER is not a reported project metric.

## Inference settings used for final comparison

Both systems used the same test clips and decoding settings:

- `max_new_tokens=225`
- `num_beams=1`
- `do_sample=False`
- WER normalization: lowercase, remove punctuation except apostrophes, collapse whitespace

Because `whisper-small.en` is English-only, do **not** pass `language="english"` or `task="transcribe"` to `generate()` with this checkpoint; Transformers raises an error for those arguments on this English-only model. The model's normal English transcription behavior is used.

## Load the adapter in the application

Install the project's compatible dependencies in the application environment. The versions below were used for this run; use the project's pinned requirements where available.

```bash
python -m pip install "transformers==4.57.1" "peft==0.22.0" "accelerate==1.14.0" soundfile scipy
```

Install the CUDA-enabled PyTorch build appropriate for the target machine separately. The application may use CPU if no CUDA GPU is available, but inference will be slower.

### Load the model once at application startup

```python
from pathlib import Path
import torch
from transformers import WhisperProcessor, WhisperForConditionalGeneration
from peft import PeftModel

BASE_MODEL_ID = "openai/whisper-small.en"
ADAPTER_DIR = Path(r"models/sadek_whisper_small_en_lora/best_adapter")

device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.float16 if device == "cuda" else torch.float32

processor = WhisperProcessor.from_pretrained(str(ADAPTER_DIR))

base_model = WhisperForConditionalGeneration.from_pretrained(
    BASE_MODEL_ID,
    dtype=dtype,
).to(device)

base_model.config.use_cache = True
base_model.generation_config.forced_decoder_ids = None
base_model.generation_config.suppress_tokens = []

model = PeftModel.from_pretrained(
    base_model,
    str(ADAPTER_DIR),
    is_trainable=False,
).to(device)
model.eval()
```

The base model is downloaded from the Hugging Face Hub on first use unless it is already cached. The adapter directory must be available locally and include its adapter configuration and weights.

### Transcribe a 16 kHz mono NumPy audio chunk

```python
import numpy as np
import torch

def transcribe_chunk(audio_16k_mono: np.ndarray) -> str:
    audio = np.asarray(audio_16k_mono, dtype=np.float32)

    features = processor.feature_extractor(
        audio,
        sampling_rate=16_000,
    ).input_features[0]

    model_dtype = next(model.parameters()).dtype
    input_features = torch.tensor(
        features,
        dtype=model_dtype,
        device=device,
    ).unsqueeze(0)

    with torch.inference_mode():
        token_ids = model.generate(
            input_features=input_features,
            max_new_tokens=225,
            num_beams=1,
            do_sample=False,
        )

    return processor.batch_decode(
        token_ids,
        skip_special_tokens=True,
    )[0].strip()
```

For a WAV file, first decode it to floating-point audio, average channels to mono, and resample to 16 kHz if needed. In the application pipeline, run VAD first and pass speech chunks (up to 30 seconds) to `transcribe_chunk`. Preserve each chunk's original start time so the GUI can restore meeting-level timestamps. This model call returns text; it does not perform speaker diarization or assign meeting timestamps.

### Quick integration check

1. Confirm `ADAPTER_DIR/adapter_config.json` and `adapter_model.safetensors` exist.
2. Load the base model and adapter using the code above.
3. Pass one short, clear English WAV chunk after mono/16 kHz preprocessing.
4. Confirm a non-empty transcript is returned without a forward-argument or dtype error.
5. Run the same short clip through the original model and confirm the GUI can switch between baseline and fine-tuned modes.
6. Keep diarization, speaker-to-text alignment, VAD, and timestamp display in their separate application modules.

## WER definition and interpretation

Word Error Rate is:

```text
WER = (Substitutions + Deletions + Insertions) / Number of reference words
```

WER is an error rate, not accuracy; it can exceed 100%. The Test result indicates a substantial reduction in word errors for the fine-tuned model on the fixed AMI Test meetings, with a latency trade-off.

## Handoff checklist

- [ ] Share the full `best_adapter/` folder with the integration member.
- [ ] Share this README, the training notebook, `run_summary.json`, and `best_validation_metrics.json`.
- [ ] Include the base model ID `openai/whisper-small.en` in setup documentation.
- [ ] Integration member verifies one short audio chunk with the loading example.
- [ ] Keep raw AMI audio/annotations out of public source control; share data only according to course and dataset terms.
- [ ] Preserve the final Test prediction CSVs and comparison JSON from Hana's evaluation.

## Notes for the report

Report the Validation WER (10.75%) as the checkpoint-selection metric and the Test WER comparison (22.51% baseline vs. 10.34% fine-tuned) as the final held-out evaluation. State that Test contains ES2004 and ES2014, use the documented normalization and decoding settings, and report the slower measured inference time alongside the WER reduction.

