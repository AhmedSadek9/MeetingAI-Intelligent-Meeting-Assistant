# Hana's Whisper Baseline and Test Evaluation — MeetingAI

This README documents Hana's evaluation work: running the original Whisper baseline and Sadek's fine-tuned LoRA adapter on the same held-out AMI Test clips, then comparing WER and inference time.

## Executive result

Both models were evaluated on **2,826 clips** from the two held-out meetings **ES2004** and **ES2014**. They used the same audio clips, Whisper base checkpoint, decoding settings, and WER normalization.

| System | Test WER | Total measured inference time | Average per clip |
|---|---:|---:|---:|
| Original pretrained Whisper | 0.22507 (22.51%) | 1,320.11 s (22.00 min) | 0.467 s |
| Fine-tuned Whisper + LoRA adapter | **0.10336 (10.34%)** | 2,048.63 s (34.14 min) | 0.725 s |

The fine-tuned model reduced WER by **0.12171**, equal to **12.17 percentage points** or **54.08% relative WER reduction** compared with the baseline. Its measured per-clip inference time increased by about **55.2%**.

WER is an error rate, not accuracy. The Test result supports the comparison on this held-out AMI split; it does not establish performance on all meeting audio.

## Hana's responsibility

Hana's evaluation module covers:

1. Run the original `openai/whisper-small.en` checkpoint as the baseline.
2. Run Sadek's saved LoRA adapter on the same Test clips.
3. Keep decoding and audio preparation settings identical for both systems.
4. Calculate Test WER and record inference time.
5. Save clip-level predictions and the summary metrics for team handoff.

No fine-tuning is done in this notebook.

## Data and evaluation protocol

### Test data

The notebook reads:

```text
AMI_DatasetPrep/data/processed_final/test_manifest.csv
```

The manifest contains **2,826** clips. The meeting IDs are **ES2004** and **ES2014**, with all four meeting parts kept together. The evaluation checks the row count, split label, and meeting IDs before running inference.

### Leakage control

- Training used the Train split only.
- Validation was used for checkpoint selection.
- The Test transcript is not returned by the audio dataset class and is never passed to `model.generate()`.
- After predictions are generated, the manifest reference text is joined to predictions for WER scoring.
- Test results are final reporting results. Do not use them to pick more epochs, tune decoding, or change the model.

### Audio preparation

For each manifest clip:

1. Load the clip named by `clip_path`.
2. Read as float32 and average channels to mono.
3. Resample to 16 kHz when required.
4. Convert the waveform to Whisper Log-Mel features through `WhisperProcessor`.
5. Pass only `input_features` into generation.

The inference dataset intentionally returns audio features only; it does not return reference tokens to the model.

## Models and decoding configuration

| Setting | Value |
|---|---|
| Base model | `openai/whisper-small.en` |
| Fine-tuned method | LoRA adapter trained by Sadek |
| Adapter directory | `models/sadek_whisper_small_en_lora/best_adapter` |
| Sample rate | 16,000 Hz |
| Maximum generated tokens | 225 |
| Beam count | 1 |
| Sampling | Disabled (`do_sample=False`) |
| Test clips | 2,826 |
| Test meetings | ES2004, ES2014 |

The comparison uses the same generation settings for both systems:

```python
GENERATION_SETTINGS = {
    "max_new_tokens": 225,
    "num_beams": 1,
    "do_sample": False,
}
```

The checkpoint is English-only (`whisper-small.en`). Do not pass `language="english"` or `task="transcribe"` to `generate()` with this model; the Transformers version used raises a ValueError for those arguments. The model's standard English transcription behavior is used.

## WER normalization

Before scoring, the same text normalization was applied to each reference and to both model predictions:

1. Convert to lowercase.
2. Remove punctuation while retaining apostrophes.
3. Collapse repeated whitespace and strip leading/trailing spaces.

Thus capitalization and punctuation differences do not count as word errors. The exact normalization must be reported whenever these WER values are quoted.

WER is:

```text
WER = (Substitutions + Deletions + Insertions) / Number of reference words
```

## Timing methodology

The recorded `inference_seconds` measures model generation and decoding for each clip. Audio file reading, resampling, feature extraction, and model loading occur outside that per-clip timer. The total shown is the sum over the 2,826 clips, so it is a comparable model-inference measurement, not a complete application end-to-end latency.

| System | Sum of per-clip generation/decode time | Mean per clip |
|---|---:|---:|
| Baseline | 1,320.112 s | 0.467131 s |
| Fine-tuned | 2,048.633 s | 0.724924 s |

Actual GUI latency will also include file decoding, VAD, audio preprocessing, chunk handling, and other application modules.

## Test results in detail

```json
{
  "test_clips": 2826,
  "test_meetings": ["ES2004", "ES2014"],
  "baseline_test_wer": 0.2250686970,
  "fine_tuned_test_wer": 0.1033604305,
  "absolute_wer_change_fine_tuned_minus_baseline": -0.1217082665,
  "relative_wer_reduction_percent": 54.0761,
  "baseline_inference_seconds": 1320.1122,
  "fine_tuned_inference_seconds": 2048.6329
}
```

### Interpretation

- Lower WER means fewer word substitutions, deletions, and insertions.
- The fine-tuned system performed better on this Test split, reducing WER from 22.51% to 10.34%.
- The fine-tuned system took longer per clip in this evaluation.
- Short fillers, clipped words, low-volume utterances, and annotation conventions can still produce errors. WER should be considered alongside qualitative examples.
- The result is from one fixed held-out split; it should not be described as a universal error rate for all meeting recordings.

## Notebook and outputs

Notebook:

```text
Hana_Baseline_Test_Evaluation.ipynb
```

The notebook saves outputs under:

```text
AMI_DatasetPrep/models/test_evaluation/
```

Expected deliverables:

```text
test_evaluation/
├── baseline_test_predictions.csv
├── finetuned_test_predictions.csv
├── test_prediction_comparison.csv
└── test_metrics_comparison.json
```

The prediction files contain clip ID, reference text for post-inference scoring, hypothesis text, and measured per-clip inference time. The comparison CSV pairs each clip's reference with both hypotheses.

Predictions are checkpointed to CSV every 100 newly processed clips. If the evaluation cell is rerun, it reads the existing CSV and skips clips that already have predictions.

## Reproducing the evaluation

1. Use the same Python environment as the training notebook, with PyTorch, Transformers, PEFT, pandas, NumPy, SoundFile, SciPy, tqdm, and jiwer installed.
2. Confirm the project path in the notebook's `PROJECT_ROOT` cell and verify the Test manifest has 2,826 rows.
3. Confirm the adapter directory contains `adapter_config.json` and `adapter_model.safetensors`.
4. Run the notebook cells in order: imports and paths, manifest checks, processor/audio dataset, shared inference helper, baseline, fine-tuned adapter, then WER comparison.
5. Allow the baseline evaluation to finish before running the adapter evaluation. Each system processes the full Test set.
6. Preserve the final CSVs and JSON summary with the report.

The adapter is not a complete model by itself. During fine-tuned evaluation, the notebook loads the base checkpoint `openai/whisper-small.en` and attaches the saved adapter using PEFT.

## Integration handoff

The GUI/integration member needs:

- The complete `best_adapter/` directory from Sadek.
- Access to `openai/whisper-small.en` (downloaded from Hugging Face or already cached).
- This evaluation notebook and the output CSV/JSON files.
- The sample rate and decoding settings listed above.

The app should load the model and adapter once at startup, then pass preprocessed 16 kHz mono speech chunks to Whisper. Whisper transcription does not itself provide speaker labels or the final meeting timestamps; diarization and timestamp alignment remain separate modules.

## Environment used

Evaluation ran locally on a Windows laptop with:

- Python 3.11
- NVIDIA GeForce RTX 4050 Laptop GPU
- PyTorch 2.5.1+cu121
- Transformers 4.57.1
- PEFT 0.22.0
- Accelerate 1.14.0
- jiwer 4.0.0

The baseline and fine-tuned models were evaluated sequentially, using the same GPU and inference settings.

## Handoff checklist

- [ ] Keep the four evaluation outputs with the project.
- [ ] Give the baseline and fine-tuned WER and time comparison to the team.
- [ ] State the exact Test meetings and text normalization in the presentation/report.
- [ ] Do not tune against Test after seeing these results.
- [ ] Have the integration member verify the saved adapter loads in the application.

