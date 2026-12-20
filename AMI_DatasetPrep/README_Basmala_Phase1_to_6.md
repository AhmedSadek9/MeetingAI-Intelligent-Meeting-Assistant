# MeetingAI - Basmala Phases 1 to 6

# MeetingAI - Basmala Phase 1
## Runtime Audio Preprocessing

Date: 19 December 2026
Status: Implementation and initial verification passed.

## 1. Objective

Prepare uploaded WAV and MP3 recordings for runtime VAD,
Whisper ASR, speaker diarization, and audio visualization.

## 2. Implementation

Main module: src/audio_preprocessing.py

Implemented functionality:

- WAV and MP3 decoding.
- Audio file validation.
- Multichannel to mono conversion.
- Polyphase resampling to 16,000 Hz.
- Float32 contiguous NumPy output.
- Peak normalization.
- Maximum gain protection.
- Near-silence protection.
- Non-finite sample rejection.
- Original duration and timeline preservation.
- Audio metadata retention.

Default normalization configuration:

- Target peak: 0.95
- Maximum gain: 20.0
- Silence floor: 0.0001

These are initial engineering defaults, not optimized
parameters. Their interaction with VAD will be evaluated
using training and validation data only.

## 3. Public Interface

from src.audio_preprocessing import preprocess_audio

result = preprocess_audio("meeting.wav")

Output fields:

- source_file
- audio_array
- sample_rate
- channels
- original_sample_rate
- original_channels
- original_duration_sec
- duration_sec
- peak_before_normalization
- peak_after_normalization
- normalization_gain

The output is a PreprocessedAudio dataclass.

## 4. Environment

- Windows
- Python 3.10.11
- NumPy 2.2.6
- SciPy 1.15.3
- SoundFile 0.14.0
- Librosa 0.11.0
- Matplotlib 3.10.9

Audio preprocessing runs on CPU.

## 5. Dataset Preparation Verification

Required AMI recordings found: 60/60.

Existing dataset integrity reports contain zero errors.

Dataset split:

- Train: 12,964 clips
- Validation: 2,092 clips
- Test: 2,826 clips
- Total: 17,882 clips

The final and verified dataset manifests, split IDs,
and integrity reports matched by SHA256.

Individual audio file hashes were not compared.

Existing dataset preparation tests: 5/5 passed.

## 6. Automated Tests

Test file: tests/test_audio_preprocessing.py

Audio preprocessing tests: 16/16 passed.
Combined regression tests: 21/21 passed.

Covered cases:

- Mono audio.
- Stereo conversion.
- Resampling from 8, 44.1 and 48 kHz.
- Normalization.
- Maximum gain protection.
- Silent and near-silent audio.
- Timeline preservation.
- Missing files.
- Unsupported extensions.
- Corrupted files.
- Empty audio.
- Non-finite samples.
- Invalid parameters.

## 7. Real Training Clip Verification

Clip: ES2002A_A_77p440_80p210.wav

- Original sample rate: 16000 Hz
- Output sample rate: 16000 Hz
- Duration before and after: 2.77 seconds
- Samples: 44320
- Peak before: 0.012115478515625
- Peak after: 0.2423095703125
- Normalization gain: 20.0
- Result: PASS

## 8. MP3 Compatibility Verification

Synthetic stereo MP3:

- Original sample rate: 44100 Hz
- Original channels: 2
- Output sample rate: 16000 Hz
- Output channels: 1
- Original duration: 3.0 seconds
- Output duration: 3.0 seconds
- Output dtype: float32
- Peak after: 0.949999988079071
- Result: PASS

## 9. Full AMI Meeting Verification

Recording: ES2002a.Mix-Headset.wav
Split: Training

- Original sample rate: 16000 Hz
- Output sample rate: 16000 Hz
- Original channels: 1
- Output channels: 1
- Original duration: 1272.64 seconds
- Output duration: 1272.64 seconds
- Total samples: 20362240
- Output dtype: float32
- Peak before: 0.704925537109375
- Peak after: 0.949999988079071
- Normalization gain: 1.3476600718645828
- Observed processing time: 0.823 seconds
- Output array memory: 77.68 MiB
- Result: PASS

Processing time is a single observed measurement,
not an averaged benchmark.

## 10. Reproduction Commands

Run from AMI_DatasetPrep with the virtual environment active.

Install dependencies:

python -m pip install -r requirements_basmala_audio.txt

Run automated tests:

python -m unittest discover -s tests -v

Run audio verification:

python check_basmala_audio.py

## 11. Data Safety and Test Isolation

- No original dataset audio was modified.
- No dataset preparation was repeated.
- No existing model checkpoints were overwritten.
- Runtime preprocessing checks used synthetic audio
  and training recordings.
- No test audio was used for parameter tuning.
- Existing project source files were preserved.

## 12. Limitations

- MP3 compatibility was verified using a synthetic MP3.
- Full meeting verification covered one training meeting.
- Peak normalization is not noise removal.
- The entire decoded audio is currently held in memory.
- Normalization defaults require VAD interaction checks.
- ASR and diarization integration are not yet verified.
- VAD, visualizations, GUI and backend remain separate phases.

## 13. Next Phase

Phase 2: Energy-based Voice Activity Detection.

The VAD module will consume the preprocessed mono
16 kHz float32 waveform and produce speech chunks
with original meeting-relative timestamps and a
maximum duration of 30 seconds.

---

# MeetingAI - Basmala Phase 2
## Energy-based Voice Activity Detection

Date: 19 December 2026
Status: Implementation and structural verification passed.
Detection accuracy evaluation remains pending.

## 1. Objective

Detect speech regions in preprocessed meeting audio
and produce timestamp-preserving speech chunks for
Whisper ASR and downstream integration.

## 2. Implemented Files

- src/vad.py
- tests/test_vad.py
- check_basmala_vad.py
- README_Basmala_Phase2.md

## 3. Algorithm

1. Receive mono 16 kHz preprocessed audio.
2. Divide the waveform into overlapping short frames.
3. Calculate RMS energy for each frame.
4. Detect active frames using a configurable threshold.
5. Merge overlapping frames and short silent gaps.
6. Remove short isolated regions.
7. Split long regions into chunks of at most 30 seconds.
8. Preserve original recording-relative timestamps.

The final remainder of a split region is retained,
even when shorter than the minimum speech duration.

## 4. Initial Configuration

- Frame duration: 30 ms
- Hop duration: 10 ms
- RMS energy threshold: 0.01
- Minimum speech region: 0.3 seconds
- Merge gap: 0.4 seconds
- Maximum chunk duration: 30 seconds
- Processing device: CPU

These parameters are initial engineering defaults.
They have not yet been optimized against annotations.

## 5. Public Interface

from src.audio_preprocessing import preprocess_audio
from src.vad import detect_speech, VADConfig

audio = preprocess_audio("meeting.wav")
chunks = detect_speech(audio, VADConfig())

Each SpeechChunk contains:

- chunk_id
- source_file
- start_sec
- end_sec
- audio_array
- sample_rate
- channels
- duration_sec property

## 6. Synthetic Smoke Test

Input duration: 12 seconds.

Synthetic active regions:

- 1.0 to 3.0 seconds
- 3.2 to 5.0 seconds
- 7.0 to 10.0 seconds

Detected chunks:

- chunk_000001: 0.98 to 5.02 seconds
- chunk_000002: 6.98 to 10.02 seconds

The short gap was merged successfully.
The longer gap remained separated.
Boundary differences of approximately 20 ms
were observed due to overlapping frames.

Result: PASS.

## 7. Automated Tests

VAD unit tests: 21/21 passed.
Audio preprocessing tests: 16/16 passed.
Original dataset preparation tests: 5/5 passed.
Combined regression tests: 42/42 passed.

VAD test execution time: 1.324 seconds.
Combined test execution time: 1.495 seconds.

Covered functionality:

- Empty, silent and near-silent audio.
- Single speech region detection.
- Short gap merging.
- Long gap separation.
- Short isolated region removal.
- Exact 30-second chunks.
- Long region splitting.
- No sample loss during region splitting.
- Short final chunk preservation.
- Speech at the recording boundary.
- Configurable energy threshold.
- Configurable merge gap.
- Configurable maximum chunk duration.
- Invalid sample rate and channels.
- Invalid waveform shape.
- Non-finite audio.
- Invalid configurations.
- Deterministic output.

## 8. Full AMI Meeting Verification

Recording: ES2002a.Mix-Headset.wav
Split: Training

Input:

- Duration: 1272.64 seconds
- Sample rate: 16000 Hz
- Channels: 1
- Samples: 20362240
- Normalization gain: 1.3476600718645828

VAD output:

- Total chunks: 270
- Shortest chunk: 0.3 seconds
- Longest chunk: 8.28 seconds
- Mean duration: 1.276 seconds
- Median duration: 0.85 seconds
- Retained duration: 344.56 seconds
- Excluded duration: 928.08 seconds
- Retained percentage: 27.07%
- Excluded percentage: 72.93%
- Chunks shorter than 0.3 seconds: 0
- Chunks at 30 seconds: 0

Performance:

- Preprocessing time: 0.477 seconds
- VAD time: 2.121 seconds
- Combined time: 2.598 seconds
- Chunk audio memory: 21.03 MiB

Performance values are single-run measurements,
not averaged benchmarks.

## 9. Structural Validation

- Timestamp bounds: PASS
- Chronological order: PASS
- Non-overlapping chunks: PASS
- Maximum 30-second duration: PASS
- Sample-to-timestamp consistency: PASS
- Original waveform slice consistency: PASS
- Output format: PASS

## 10. Important Evaluation Concern

The initial configuration retained 27.07% of the
full training recording.

This does not establish speech detection accuracy.

The relatively low retention rate may indicate
missed low-energy speech, but this must be confirmed
against reference annotations.

No final threshold has been selected.

Phase 3 will evaluate speech detection precision,
recall, F1 and missed speech duration using AMI
annotations from training and validation recordings.

## 11. Limitations

- Energy-based VAD cannot reliably distinguish all
  speech from background noise.
- Quiet speech may be missed.
- Short utterances may be removed.
- Long regions are split at fixed maximum durations,
  potentially cutting words at chunk boundaries.
- Normalization may affect energy-based decisions.
- Full meeting structural verification covered one
  training recording.
- ASR and diarization integration remain unverified.

## 12. Data Safety

- No original audio files were modified.
- No existing source files were overwritten.
- No model checkpoints were modified.
- No test recordings were used for VAD tuning.
- No dataset preparation was repeated.

## 13. Reproduction

Run from AMI_DatasetPrep with the virtual environment active.

VAD tests:

python -m unittest discover -s tests -p "test_vad.py" -v

Combined regression tests:

python -m unittest discover -s tests -v

Full meeting verification:

python check_basmala_vad.py

## 14. Next Phase

Phase 3: VAD Evaluation, Parameter Selection
and Hana Integration Handoff.

The current VAD implementation is structurally
verified but is not yet the final tuned configuration.

---

# MeetingAI - Basmala Phase 3
## VAD Evaluation, Optimization and Runtime Integration

Date: 19 December 2026

Status:
- VAD implementation: completed.
- Validation-based parameter selection: completed.
- Runtime adapter: verified.
- Combined regression tests: 64/64 passed.
- Joint ASR and diarization integration: pending.
- Subjective listening assessment: not confirmed.
- Final held-out test evaluation: not performed in this phase.

## 1. Objective

Improve the energy-based VAD while preserving the
original recording timeline and preparing a compatible
runtime interface for Hana's ASR and diarization modules.

## 2. Evaluation Protocol

Dataset: AMI Meeting Corpus.
Annotation version: manual v1.6.2.

Development recording:
- ES2002a (training).

Validation recordings:
- ES2003a, ES2003b, ES2003c, ES2003d.
- ES2011a, ES2011b, ES2011c, ES2011d.

Held-out test recordings were excluded from parameter
selection and the Phase 3 experiments.

Reference definitions:
- Word-level: valid timed lexical words.
- Segment-level: valid annotated speech segments.

Overlapping speech intervals are merged across speakers
to prevent double counting.

A narrowly scoped invalid nonlexical segment exception
was recorded for ES2011c.sync.496.

## 3. Evaluation Metrics

TP: correctly retained reference speech duration.
FP: retained duration outside reference speech.
FN: missed reference speech duration.
TN: correctly excluded non-reference duration.

Precision = TP / (TP + FP)
Recall = TP / (TP + FN)
F1 = 2 * Precision * Recall / (Precision + Recall)

Metrics are pooled by duration across the eight
validation recordings.

Mean F1 is the arithmetic mean of pooled word-level
and pooled segment-level F1.

## 4. Evaluation Files

- src/vad_reference.py
- src/vad_evaluation.py
- tests/test_vad_evaluation.py
- evaluate_basmala_vad_baseline.py
- compare_basmala_vad_parameters.py
- refine_basmala_vad_parameters.py

## 5. Baseline Results

Baseline threshold: 0.01

| Metric | Word | Segment |
|---|---:|---:|
| Precision | 97.52% | 98.54% |
| Recall | 57.62% | 55.81% |
| F1 | 72.44% | 71.26% |
| Worst recording recall | 35.77% | 33.82% |

Mean F1: 71.85%.

Word-reference missed duration: 4806.830 seconds.
Word-reference false alarm duration: 166.398 seconds.

The primary baseline limitation was low recall,
particularly for low-energy speech.

## 6. Parameter Comparison

The initial comparison executed 48 candidate runs.
The refinement executed 32 additional candidate runs.

All candidate comparisons used validation recordings.

| Candidate | Mean F1 |
|---|---:|
| fixed_001 | 91.17% |
| fixed_002 | 89.74% |
| fixed_001_gap020 | 89.63% |
| adaptive_010 | 89.19% |
| fixed_001_gap010 | 88.44% |
| fixed_002_gap020 | 87.37% |
| adaptive_010_gap020 | 86.72% |
| adaptive_020 | 85.49% |
| fixed_005 | 84.49% |
| adaptive_040 | 74.74% |
| baseline_010 | 71.85% |

## 7. Selected Configuration

Candidate: fixed_001.

- Frame duration: 30 ms.
- Hop duration: 10 ms.
- RMS energy threshold: 0.001.
- Minimum speech region: 0.3 seconds.
- Merge gap: 0.4 seconds.
- Maximum chunk duration: 30 seconds.
- Sample rate: 16000 Hz.
- Channels: mono.
- Processing device: CPU.

Runtime audio preprocessing uses the Phase 1 defaults:
- Peak normalization target: 0.95.
- Silence floor: 0.0001.
- Maximum gain: 20.

The configuration was selected using validation results,
not held-out test performance.

## 8. Selected Configuration Results

| Metric | Word | Segment |
|---|---:|---:|
| Precision | 89.86% | 92.55% |
| Recall | 91.75% | 90.57% |
| F1 | 90.79% | 91.55% |
| Worst recording recall | 88.18% | 85.82% |

Mean F1: 91.17%.

Improvement over baseline: 19.32 percentage points.

Word-reference missed duration: 935.950 seconds.
Word-reference false alarm duration: 1174.509 seconds.

Missed word-reference duration decreased by
approximately 80.53%.

Trade-off:
The selected configuration improves speech recall and
F1 but increases false alarms and reduces precision.

These results are validation-based VAD metrics.
They do not establish improved ASR WER or diarization DER.

## 9. Diagnostic Audio Review

Recording: ES2003a.
Split: validation.
Original timeline window: 590-650 seconds.

- Original audio duration: 60 seconds.
- Baseline retained duration: 7.78 seconds.
- Selected VAD retained duration: 31.53 seconds.

Word-reference comparison:
- Baseline missed duration: 5.51 seconds.
- Selected missed duration: 1.49 seconds.
- Baseline false alarm duration: 4.94 seconds.
- Selected false alarm duration: 24.67 seconds.

The exported audio files preserve the original timeline
by replacing excluded regions with silence.

All three exported files were verified as mono,
16 kHz, 60-second WAV files.

Numerical waveform verification confirmed that retained
nonzero samples match the original audio and that all
baseline nonzero samples are retained by the selected VAD.

Subjective speech intelligibility and noise assessment
have not been formally confirmed.

## 10. Runtime Interface

New module:
- src/vad_runtime.py

Usage:

    from src.vad_runtime import prepare_runtime_audio

    audio, chunks = prepare_runtime_audio("meeting.wav")

Each chunk is a Python dictionary containing:

- chunk_id: positive integer starting at 1.
- source_file: display basename.
- start_sec: original recording-relative seconds.
- end_sec: original recording-relative seconds.
- sample_rate: 16000.
- channels: 1.
- audio_array: contiguous one-dimensional NumPy float32.

Chunks are chronological and non-overlapping.

Maximum length: 480000 samples (30 seconds).

Valid silence returns an empty list.

The adapter preserves the original preprocessing and
VAD implementations without overwriting their defaults.

## 11. Real Recording Runtime Verification

Recording: ES2003a.

Expected chunks: 245.
Actual chunks: 245.

Reported verification:
- Integer chunk IDs: PASS.
- Source filename contract: PASS.
- Timestamp reproduction: PASS.
- Waveform consistency: PASS.
- Shared runtime contract: PASS.

Compatibility with Hana's documented input contract
was verified structurally.

Actual execution with Hana's ASR and diarization modules
remains a joint integration task.

## 12. Regression Tests

| Component | Passed |
|---|---:|
| Original dataset preparation | 5/5 |
| Audio preprocessing | 16/16 |
| VAD implementation | 21/21 |
| VAD evaluation | 13/13 |
| Runtime adapter | 9/9 |
| Total | 64/64 |

Total test execution time: 1.705 seconds.

Runtime tests cover:
- Selected configuration.
- Shared chunk dictionary contract.
- Silent input.
- Long speech splitting.
- Filename handling.
- Invalid filenames.
- Missing files.
- Corrupted files.
- Stereo-to-mono conversion and resampling.

## 13. Preserved Experimental Evidence

Baseline:
results/basmala_vad_baseline/20261219_022052_036210

Initial comparison:
results/basmala_vad_comparison/20261219_022433_387255

Refinement:
results/basmala_vad_refinement/20261219_032012_909010

Diagnostic audio:
results/basmala_vad_audio_review/20261219_032737_516415

## 14. Reproduction

Run from AMI_DatasetPrep with the virtual environment
activated.

    python -m unittest discover -s tests -v

Evaluation scripts:

    python evaluate_basmala_vad_baseline.py
    python compare_basmala_vad_parameters.py
    python refine_basmala_vad_parameters.py

Preserve historical result directories.
Do not repeat experiments unless necessary.

## 15. Limitations and Next Steps

- Energy-based VAD cannot distinguish every type of
  background noise from human speech.
- Short or very quiet utterances may still be missed.
- Fixed maximum-duration boundaries can split words.
- Increased false alarms may affect ASR inference.
- Validation scores are not held-out test scores.
- End-to-end ASR and diarization remain unverified.

Next:
- Share the runtime interface with Hana.
- Phase 4: Waveform, Spectrogram and MFCC visualization.
- Backend and GUI development.
- Joint end-to-end integration and final verification.

---

# MeetingAI - Basmala Phase 4
## Audio Visualizations

Status: Completed at module level
Date: 19 December 2026
Owner: Basmala

## 1. Objective

Implement Waveform, Spectrogram, and MFCC visualizations
for the complete preprocessed meeting recording.

The visualizations are intended for the final MeetingAI GUI.
They preserve the recording timeline and do not modify
the audio supplied to downstream speech-processing modules.

## 2. Created Files

- src/audio_visualizations.py
- tests/test_audio_visualizations.py
- check_basmala_visualizations.py
- README_Basmala_Phase4.md

Existing preprocessing and VAD modules were not modified
during this phase.

## 3. Implementation

Public API:

    render_audio_plots(audio, output_dir)

Input:
- Preprocessed mono audio.
- Sample rate: 16000 Hz.
- Nonempty finite waveform.

Output:
- waveform.png
- spectrogram.png
- mfcc.png

The function returns a dictionary containing the three
generated image paths.

Existing output directories are rejected to prevent
accidental overwriting of previous results.

## 4. Visualization Configuration

Waveform:
- Original recording time axis.
- Maximum 6000 display bins for long recordings.
- Minimum and maximum amplitude preserved per bin.
- Amplitude display range: approximately -1 to +1.

Spectrogram:
- FFT size: 512.
- Hop length: 160 samples (10 ms).
- Hann window.
- Non-centered STFT.
- Frequency range: 0 to 8000 Hz.
- Relative power display range: -80 to 0 dB.
- Silent recordings handled without invalid values.

MFCC:
- 40 Mel filters.
- 13 MFCC coefficients (C0-C12).
- Separate color scales for C0 and C1-C12.
- Shared recording time axis.
- Coefficient values are not changed by display scaling.

Long recording support:
- Feature computation in batches of 512 frames.
- Maximum 1200 feature display columns.
- Power and MFCC values aggregated for display.
- No full-recording STFT matrix retained.
- Final partial analysis windows are zero-padded.

The plots are display representations, not replacements
for the original audio or model input features.

## 5. Initial Verification

Four audio cases were tested:

1. Synthetic audio: 6 seconds.
2. Silent audio: 1 second.
3. Very short audio: 0.005 seconds.
4. Full AMI training meeting ES2002a: 1272.64 seconds.

Initial result:
- Four cases passed.
- 12 of 12 images generated.
- Original waveform unchanged in every case.
- Full meeting rendering time: 5.823 seconds.

Initial results directory:

results/basmala_visualizations/20261219_034639_211591

## 6. Synthetic Signal Visual Review

Expected signal:

- 0-1 seconds: silence.
- 1-3 seconds: 440 Hz tone.
- 3-4 seconds: silence.
- 4-6 seconds: 880 Hz tone.

Observed:
- Correct visible activity and silence intervals.
- Expected frequency bands visible in spectrogram.
- Normalized waveform amplitude approximately 0.95.
- 13 MFCC coefficients displayed.
- Different MFCC patterns for the two tones.

Visual inspection passed.

## 7. Full Meeting Visual Review

Recording:
ES2002a.Mix-Headset.wav

Dataset split: Training
Duration: 1272.64 seconds
Sample rate: 16000 Hz

The three plots covered the complete recording timeline.

Initial visual limitations:
- Spectrogram contrast was relatively low.
- C0 dominated the shared MFCC color scale.

Improvements:
- Spectrogram converted to relative power display.
- C0 displayed separately from C1-C12.
- Improved visibility of weaker spectral details.
- No changes to underlying waveform or MFCC computation.

Verified backup:

backups/Phase4_Visualizations_20261219_035203

Updated source SHA256:

bf03dd7c89e00a0989fb7264fef9a3dc90cbdcd9e5b386242a486e2c8701b3df

## 8. Final Verification Results

Case             Duration(s)   Rendering time(s)   Result
Synthetic        6.000         3.835               PASS
Silence          1.000         1.222               PASS
Very short       0.005         1.131               PASS
Full meeting     1272.640      4.884               PASS

- Four audio cases passed.
- 12 of 12 images generated.
- Original waveform unchanged in all cases.
- Improved spectrogram and MFCC visually reviewed.
- Full recording timeline preserved.

Final results directory:

results/basmala_visualizations/20261219_035552_199682

Image dimensions:
- Waveform: 1680 x 490 pixels.
- Spectrogram: 1680 x 490 pixels.
- MFCC: 1680 x 630 pixels.

## 9. Permanent Unit Tests

Eleven visualization tests passed:

1. Three valid output images.
2. Silent audio.
3. Very short audio.
4. Single sample.
5. Audio preservation.
6. Empty audio rejection.
7. Nonfinite audio rejection.
8. Invalid sample rate rejection.
9. Stereo input rejection.
10. Existing output preservation.
11. Batched feature aggregation execution.

## 10. Full Regression Results

Dataset preparation: 5/5
Audio preprocessing: 16/16
VAD: 21/21
VAD evaluation: 13/13
VAD runtime: 9/9
Audio visualizations: 11/11

Total: 75/75 passed
Failures: 0
Errors: 0
Execution time: 9.746 seconds

## 11. Reproduction

From the AMI_DatasetPrep project root,
using the existing Python virtual environment:

    python check_basmala_visualizations.py

    python -m unittest discover -s tests -v

Dependencies are covered by:

requirements_basmala_audio.txt

No additional model training or GPU is required
for this visualization module.

## 12. Limitations

- Visual inspection is not an independent numerical
  verification of every MFCC or STFT value.
- Long recordings use aggregated display columns.
- Relative spectrogram colors are recording-dependent
  and should not be interpreted as absolute power
  comparisons between recordings.
- Rendering times are individual local measurements,
  not averaged performance benchmarks.
- Full-length verification used one AMI training meeting.
- Final GUI and backend integration remain pending.
- Test split recordings were not used in this phase.

## 13. Integration Contract

Example:

    from src.audio_preprocessing import preprocess_audio
    from src.audio_visualizations import render_audio_plots

    audio = preprocess_audio(uploaded_file)
    plots = render_audio_plots(audio, unique_output_dir)

The backend should create a unique output path for
each processing request.

The GUI should display the three returned image files.

Visualization processing should remain independent
of the VAD, ASR, diarization and alignment results.

## 14. Project Status

Phase 0 - Project inspection and setup: Completed
Phase 1 - Audio preprocessing: Completed
Phase 2 - VAD implementation: Completed
Phase 3 - VAD evaluation and handoff: Completed
Phase 4 - Audio visualizations: Completed at module level

Remaining:
- Backend.
- GUI.
- Joint integration with Hana.
- End-to-end functional verification.
- Final packaging and documentation.

Phase 1-3 handoff package:

Basmala_Phases_1_3_20261219_034236_184372.zip

The existing handoff remains valid.
Phase 4 does not modify its runtime VAD interface.

---

# MeetingAI - Basmala Phase 5
## Processing Pipeline and FastAPI Backend

Date: 19 December 2026
Owner: Basmala

Status:
- Processing pipeline: completed and verified.
- FastAPI backend: completed and verified.
- Live local HTTP test: passed.
- Full regression suite: 101/101 passed.
- GUI integration: pending.
- Real ASR and diarization integration: pending.

## 1. Objective

Provide a local backend connecting audio uploads,
preprocessing, VAD, visualizations, and transcript
results through the agreed MeetingAI API.

Support independent GUI development while Hana
completes the model integration.

## 2. Implemented Files

- src/pipeline.py
- src/backend.py
- tests/test_pipeline.py
- tests/test_backend.py
- requirements_backend.txt
- README_Basmala_Phase5.md

Existing preprocessing, VAD, evaluation, visualization
and dataset preparation modules were preserved.

## 3. Backend Dependencies

Python: 3.10.11

- FastAPI: 0.162.5
- Uvicorn: 0.54.0
- python-multipart: 0.0.32
- HTTPX: 0.29.0
- Pydantic: 2.14.4
- Starlette: 1.7.0

Dependency check:
No broken requirements found.

The initial TestClient smoke test produced a
StarletteDeprecationWarning.

Permanent backend tests use HTTPX ASGITransport
rather than the deprecated TestClient combination.

Pre-installation environment snapshot:

backups/Phase5_Before_Backend_20261219_040225_621

## 4. Processing Pipeline

1. Validate model and speaker options.
2. Validate audio file and recording duration.
3. Preprocess to mono 16 kHz audio.
4. Detect speech using the selected VAD configuration.
5. Render Waveform, Spectrogram and MFCC.
6. Execute the explicitly selected inference mode.
7. Return JSON-compatible results.

The selected VAD configuration remains unchanged:

- RMS threshold: 0.001
- Frame: 30 ms
- Hop: 10 ms
- Minimum speech: 0.3 seconds
- Merge gap: 0.4 seconds
- Maximum chunk: 30 seconds

## 5. API Endpoints

GET /api/health

Reports:
- Server availability.
- Backend CPU device.
- Inference mode.
- Real engine configuration status.
- Processing busy status.

POST /api/transcribe

Multipart fields:
- file: readable WAV or MP3.
- model_id: baseline or fine_tuned.
- n_speakers: 2, 3 or 4.

Successful response fields:

- inference_mode
- model_id
- requested_speakers
- speaker_count
- speakers
- empty
- reason
- duration_sec
- sample_rate
- chunk_count
- elapsed_sec
- plots
- segments
- asr_report
- chunk_bounds

Plots are returned as PNG Base64 data URLs.

Speaker count reflects assigned speakers in returned
rows, excluding Unknown.

The ASR diagnostic report adapter will be verified
against Hana's actual model outputs during integration.

## 6. Inference Modes

Real mode:
- Default mode.
- Does not silently fall back to mock results.
- Returns MODEL_UNAVAILABLE if speech is detected
  and the real engine is not configured.

Mock mode:
- Explicitly enabled for development.
- Returns clearly marked [DEMO ONLY] transcript rows.
- Uses the real audio preprocessing, VAD and plots.
- Returns up to four example transcript rows.
- Does not perform real ASR or speaker recognition.

A valid silent recording skips inference.

## 7. Error Handling and Resource Limits

400 INVALID_AUDIO
413 FILE_TOO_LARGE
413 AUDIO_TOO_LONG
422 INVALID_OPTIONS
429 BUSY
500 PROCESSING_FAILED
503 MODEL_UNAVAILABLE

Empty successful responses distinguish:
- NO_SPEECH
- NO_TRANSCRIPT

Resource limits:
- Maximum uploaded file size: 128 MiB.
- Maximum recording duration: 60 minutes.
- One processing request at a time per server process.

Uploaded filenames are not used directly as disk paths.

Request-specific temporary directories are automatically
cleaned after successful processing and failures.

Unexpected technical errors are logged locally without
including internal error details in HTTP responses.

These controls target a local desktop application,
not a production internet-facing deployment.

The upload-size limit is enforced during file copying
after multipart handling.

## 8. Pipeline Verification

Eleven tests passed in 10.423 seconds.

Covered:
- Mock processing pipeline.
- Real model unavailable.
- Silent audio.
- Invalid model and speaker count.
- Empty and corrupt files.
- Unsupported extension.
- Extension/content mismatch.
- Speech without recognized text.
- Unknown speaker preservation.

## 9. Backend API Verification

Fifteen tests passed in 7.880 seconds.

Covered:
- Health endpoint.
- WAV and MP3 upload.
- Explicit mock results.
- Real model unavailable.
- Silent audio.
- Invalid input options.
- Missing, empty and corrupt files.
- Unsupported file extension.
- Upload size limits.
- Safe filenames.
- Error response and temporary-file cleanup.
- Concurrent-request rejection.

Some tests use injected fixtures to verify behavior,
rather than actual AI model execution.

## 10. Live Local HTTP Verification

Host: 127.0.0.1
Port: 8765
Server: Uvicorn
Mode: mock

Input:
ES2002A_A_77p440_80p210.wav

Dataset split: Training
Recording duration: 2.77 seconds
Detected chunks: 1
Mock transcript rows: 1

Verified:
- Server startup.
- HTTP health endpoint.
- Real WAV upload.
- Three PNG visualization data URLs.
- Explicit mock identification.
- Automatic test server shutdown.

Measured elapsed processing time: 3.971 seconds.

This is a single mock-mode local timing measurement,
not a real ASR or diarization performance benchmark.

Evidence:

results/basmala_backend/20261219_041541_175980

- response.json
- server.log

## 11. Full Regression Results

Dataset preparation: 5/5
Audio preprocessing: 16/16
VAD: 21/21
VAD evaluation: 13/13
VAD runtime: 9/9
Audio visualizations: 11/11
Processing pipeline: 11/11
Backend API: 15/15

Total: 101/101 passed
Failures: 0
Errors: 0
Execution time: 23.234 seconds

Dependency verification:
No broken requirements found.

## 12. Local Startup

Run from AMI_DatasetPrep with the virtual environment
activated.

For explicit mock-mode development:

    $env:MEETINGAI_MODE = "mock"

    python -m uvicorn src.backend:app --host 127.0.0.1 --port 8000

For real mode:

    $env:MEETINGAI_MODE = "real"

    python -m uvicorn src.backend:app --host 127.0.0.1 --port 8000

Real model processing remains unavailable until Hana's
engine is connected.

Run all tests:

    python -m unittest discover -s tests -v

Check dependencies:

    python -m pip check

## 13. Limitations and Next Steps

- Real Whisper inference is not yet integrated.
- Real speaker diarization and alignment remain pending.
- Mock speaker labels and transcript text are illustrative.
- GUI behavior has not yet been verified.
- Real model diagnostic serialization remains pending.
- No real ASR accuracy or speaker accuracy is established
  by this phase.
- Local resource limits are not production deployment
  guarantees.

Next phase:
GUI development, audio playback, transcript rendering,
search, timestamp seeking, TXT and JSON export.

Followed by joint integration and end-to-end testing.

---

# MeetingAI - Basmala Phase 6
## GUI Development and Verification

Date: 19 December 2026
Owner: Basmala

Status:
- GUI implemented and locally served.
- Mock-mode browser workflow verified.
- Exported TXT and JSON contents verified.
- Error and silent-audio handling verified.
- Automated regression tests: 106/106 passed.
- Real model integration: pending.

## 1. Implemented Files

- frontend/index.html
- frontend/style.css
- frontend/app.js
- src/web_app.py
- tests/test_web_app.py
- README_Basmala_Phase6.md

## 2. Implemented GUI Features

- WAV and MP3 file selection.
- Original recording playback.
- Original Whisper and Fine-tuned Whisper selection.
- Speaker count selection: 2, 3 or 4.
- Processing status and error messages.
- Recording duration and speech chunk statistics.
- Transcript speaker count and processing time.
- Waveform, Spectrogram and MFCC tabs.
- Timestamped transcript with speaker and language.
- Case-insensitive transcript search.
- Search match highlighting.
- Timestamp seeking and review playback.
- TXT and JSON transcript export.
- Stale result clearing when file or options change.
- Explicit mock-mode warnings.

Transcript text is rendered using safe DOM text
operations rather than inserting raw HTML.

## 3. Frontend Architecture

HTML, CSS and JavaScript are served through the same
local FastAPI application.

GET / serves the GUI.

GET /static/style.css serves the stylesheet.

GET /static/app.js serves browser functionality.

The existing API remains available:
- GET /api/health
- POST /api/transcribe

No additional frontend framework is required.

## 4. Local Startup

From AMI_DatasetPrep with the virtual environment active:

    $env:MEETINGAI_MODE = "mock"

    python -m uvicorn src.web_app:app --host 127.0.0.1 --port 8000

Open:

    http://127.0.0.1:8000

Mock mode is for GUI development only.

## 5. Browser Verification

Diagnostic audio:
01_original.wav

Source:
ES2003a validation recording, original 590-650 second
window exported during Phase 3.

Uploaded clip duration: 60 seconds.

Observed GUI results:
- Speech chunks: 14.
- Mock transcript rows: 4.
- Mock assigned speakers: 2.
- Processing time: 5.02 seconds.
- Waveform displayed.
- MFCC displayed.
- Review notices displayed.
- Audio playback active.
- Search and export enabled.

The mock returns a maximum of four example rows.
It does not perform actual transcription or speaker
recognition.

The spectrogram was generated and verified at module
level. Its GUI tab still needs explicit final visual
confirmation in the joint integration test.

## 6. Search and Export Verification

Search query: chunk 3

Observed:
- One matching row out of four.
- Search match highlighted.

Exported files:
- meetingai_demo.txt
- meetingai_demo.json

Actual file contents were independently inspected.

Both contained all four transcript rows despite the
active search filter.

Verified:
- Consistent transcript text.
- Speaker labels preserved.
- Timestamps preserved.
- Model selection preserved in JSON.
- Explicit DEMO ONLY labels.

Audio playback was observed after timestamp selection.
Exact seeking error was not independently measured.

## 7. Empty and Error Cases

Silent WAV:
- Duration: 3 seconds.
- Speech chunks: 0.
- Transcript speakers: 0.
- Processing time: 0.94 seconds.
- No transcript produced.
- Waveform displayed.

Corrupted WAV:
- Invalid audio decoding handled.
- User-visible error message displayed.
- Previous metric and plot results cleared.
- Application remained available.

## 8. GUI Label Correction

The Detected speakers label was changed to
Transcript speakers to match API semantics.

This metric represents distinct assigned speakers
in returned transcript rows, excluding Unknown.

A backup of the previous HTML was preserved.

## 9. Automated Tests

Dataset preparation: 5/5
Audio preprocessing: 16/16
VAD: 21/21
VAD evaluation: 13/13
VAD runtime: 9/9
Audio visualizations: 11/11
Processing pipeline: 11/11
Backend API: 15/15
Web application: 5/5

Total: 106/106 passed
Failures: 0
Errors: 0
Execution time: 19.619 seconds

Dependency verification:
No broken requirements found.

## 10. Limitations

- Browser tests used explicit mock mode.
- Full real ASR, diarization and alignment remain pending.
- The displayed mock speaker labels are illustrative.
- Exact browser seek accuracy remains unmeasured.
- Cross-browser and comprehensive mobile testing
  have not been performed.
- Real ASR diagnostic report compatibility must be
  verified after integrating Hana's modules.

## 11. Next Phase

Joint integration with Hana:
- Import and verify actual ASR and diarization modules.
- Connect the real inference engine.
- Validate actual ASR report serialization.
- Test both English recognition models.
- Complete end-to-end GUI verification.
- Prepare final launch instructions and demonstration.

Preserve all previous experiments and result files.

Do not use held-out test recordings for development
or configuration tuning.
