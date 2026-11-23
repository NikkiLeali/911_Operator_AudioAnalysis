# QA1: audio-only adaptation of the second paper

This isolated experiment starts from the hash-verified QA1 recording, without a
transcript, word alignment, role anchors, or QA labels. It adapts the feature
extraction portion of Chin et al. (2021), DOI
[10.1016/j.resuscitation.2021.08.032](https://doi.org/10.1016/j.resuscitation.2021.08.032).
It does not train their SVM or predict the caller's emotional state or operator QA.

The existing audio-plus-transcript experiment remains in `experiments/qa1_features`
and `data/09_qa1_features/run_002`. That experiment is itself an adaptation of the
first paper, not a reproduction of its manually verified phonetic segmentation.

## Method fidelity

The second paper reports noise reduction, speaker separation, 12 MFCC dimensions,
and full-interaction/caller-only datasets. It does not give enough implementation
detail to reconstruct its exact feature vectors. Author code was not located in
the article or targeted title/author searches; retrieval of the publisher's
supplement was unsuccessful. We do not assume what the supplement contains.

[method_audit.json](method_audit.json) records each adopted step, its source, and
each substitution or omission. In particular:

- Noise processing follows the magnitude spectral-subtraction procedure in the
  paper's reference 30, [Karam et al. (2014)](https://www.scirp.org/pdf/JSIP_2014051615300944.pdf).
  Its sections 2–4 describe Hann windows, FFT, subtraction of a mean noise
  magnitude spectrum, half-wave rectification, original phase, and inverse FFT.
  We use its illustrated 256-sample, half-overlap configuration. That source
  studied 44.1 kHz signals; QA1 remains 8 kHz here. These are not settings reported
  by Chin. The automatic noise reference uses complete frames inside predicted
  non-speech, trimmed by 40 ms, and has not been manually verified. Original audio
  is retained as a control. No SNR improvement is claimed.
- The paper's reference 31, [Eskidere and Gurhanli (2015), section 3](https://doi.org/10.1155/2015/956249),
  supplies 16 kHz, 30 ms frames, 15 ms hop, 29 mel filters, and C1–C12 excluding
  C0. We use the conventional Hamming baseline described there, not its
  multitaper optimization. This citation does not establish that Chin used all
  those settings. The source's 0–1 scaling is deferred; no training scaler can be
  fitted or evaluated meaningfully with QA1 alone.
- MFCC computation uses the published
  [python_speech_features](https://python-speech-features.readthedocs.io/en/latest/)
  implementation, version 0.6. Explicit additional choices are 512-point FFT,
  0–8 kHz mel filterbank, no pre-emphasis, no liftering, and orthonormal DCT-II.
  Frame means provide the 12 values per view; Chin does not specify pooling.
  All frame values are retained so this choice can be revised without losing
  the frame-level observations. Resampling cannot restore missing frequencies.
- Nemotron replaces the paper's insufficiently specified change-point/grouping
  speaker procedure. This is an explicit project substitution, not attributed
  to Chin. A raw-audio pass supplies the provisional noise reference; a second
  pass analyzes the noise-reduced audio. Both use the already installed pinned
  checkpoint, with no training or forced speaker count.
- The authors manually removed ringtones. QA1 has not had that manual review;
  no ringtone is claimed to have been removed.

There are six 12-dimensional mean vectors: original versus noise-reduced audio,
each for the full interaction and each of the two anonymous speakers. Roles
remain unresolved during extraction. This retains the paper's whole-interaction
versus single-speaker structure; identifying the caller requires a separately
validated role assignment. Original timestamps are preserved. Single-speaker
features exclude predicted overlap, while full-interaction features retain it.
No windows cross artificial joins, and short intervals have no fabricated values.

The additional `common_paper1_*.csv` files are a separate comparison diagnostic:
the same existing Praat/timing functions and settings are run on each waveform.
These values are not added to the second paper's 12-dimensional MFCC vector.
The new MFCCs are not numerically interchangeable with eGeMAPS MFCC1–4.

## Isolated execution

Local packages are in this folder's `.venv`; dependencies are pinned in
`requirements.lock.txt`. Existing environments are unchanged. Remote inference
uses the existing project environment and pinned weights read-only under
`/isis/home/katebej/cps_911_qa1_pilot`. Its new inputs/results are confined to
`experiments/qa1_audio_only/`. All outputs refuse to overwrite an existing run.

The remote `diarize.py` accepts only the confirmed QA1 file hash, verifies the
model hashes, acquires the project inference lock, and checks GPU utilization
before using GPU 0. Inference is offline. No shell profile, system package,
GPU setting, or persistent service is changed.

```bash
python3.11 -m venv experiments/qa1_audio_only/.venv
experiments/qa1_audio_only/.venv/bin/python -m pip install -r experiments/qa1_audio_only/requirements.lock.txt
```

Remote command, after placing only `1_AUDIO.flac` in this experiment's `inputs/`
and copying `diarize.py` and `signal_methods.py` alongside it:

```bash
/isis/home/katebej/cps_911_qa1_pilot/run python /isis/home/katebej/cps_911_qa1_pilot/experiments/qa1_audio_only/diarize.py --gpu 0
```

Remote output is retained and copied into
`data/10_qa1_audio_only/remote/run_001`. Local commands:

```bash
experiments/qa1_audio_only/.venv/bin/python experiments/qa1_audio_only/run.py --run-name run_001
experiments/qa1_audio_only/.venv/bin/python experiments/qa1_audio_only/compare.py --run-name run_001
experiments/qa1_audio_only/.venv/bin/python -m unittest discover -s tests -p test_qa1_audio_only.py -v
```

These runs already exist. Select a new `--run-name` for another local extraction;
the comparison currently reads the fixed completed extraction `run_001` and
existing baseline `run_002`. No command exposes a dataset-wide processing mode.
The extraction's Python data-read guard rejects undeclared inputs. Native
soundfile reads are separately fixed and hash-checked; the guard is not a full
process sandbox. Comparison reads the old branch only after extraction finishes.

## QA1 results and interpretation

The saved comparison is under `data/11_qa1_method_comparison/run_001/` and
contains shared-feature tables, MFCC comparisons, and timing differences.

| Observation | Original audio | Noise-reduced audio |
| --- | ---: | ---: |
| Detected speakers | 2 | 2 |
| Speaker activity disagreement with existing baseline | 0 s | 3.00 s |
| Predicted speech union | 80.42 s | 77.92 s |
| Predicted overlap | 2.74 s | 2.36 s |
| Operator-candidate pitch median, after comparison-only role mapping | 236.741 Hz | 237.019 Hz |
| Caller-candidate pitch median, after comparison-only role mapping | 344.916 Hz | 345.420 Hz |
| Full-interaction MFCC frames | 8,562 | 8,562 |
| Speaker-0 MFCC frames | 3,717 | 3,667 |
| Speaker-1 MFCC frames | 1,404 | 1,313 |

All 96 comparable acoustic/timing values from the original-audio branch match
the existing baseline within 1e-9 relative/absolute tolerance (observed numeric
differences are zero). This is expected: the original branch already measured
those acoustics from audio, and rerunning the same diarizer produced the same
timeline. It demonstrates transcript independence, not measurement accuracy.
Transcription still supplies word rate and possible later linguistic analysis.

The noise-reduced branch differs over 79 short timeline intervals totaling 3 s.
Its changes combine waveform processing and a new diarization pass. We cannot
infer that it is more accurate, or attribute all feature differences to noise
reduction alone. The noise reference, semantic roles, overlaps, and full-call
boundaries remain unvalidated. Pitch, HNR, MFCCs, and a quieter signal are not
operator-quality labels. QA1 is a development example, not a held-out test.

Nine tests check complete-window timing, missing short intervals, MFCC gain
behavior, overlapping-speech noise exclusion, zero-noise reconstruction,
speaker-ID permutation, known boundary disagreement, and rejection of a
transcript data read. They do not measure accuracy on real calls.

## Output locations

- `data/10_qa1_audio_only/remote/run_001/`: new raw/processed diarization,
  noise-profile provenance, processed waveform, pinned model/environment metadata.
- `data/10_qa1_audio_only/run_001/`: all MFCC frames and six vectors; separate
  shared-feature diagnostics; both timelines; original-time audio derivatives;
  input hashes, source snapshots, method audit, and package versions.
- `data/11_qa1_method_comparison/run_001/`: HTML report, PNG/SVG figures,
  numeric comparisons, and comparison provenance.

All recordings/results remain identifiable private local/authorized-Jarvis data,
ignored by Git. Original audio, previous pilot outputs, and QA labels are retained.
