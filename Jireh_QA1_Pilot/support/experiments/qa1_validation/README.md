# QA1 validation and final human review

This experiment checks both completed QA1 workflows without changing their
outputs or processing another call. The validation report separates verified
calculations, diagnostic disagreements, pending human references, and outcomes
that were never predicted. Model agreement is never reported as accuracy.

## What can be checked before human review

| Output | Automated evidence | What this cannot establish |
| --- | --- | --- |
| Files and timestamps, both branches | Original audio and input hashes; full timeline partitions; matching source identity; frame containment; unchanged word records | Whether the model heard the right person or words |
| First-paper acoustic adaptation | Recompute relative RMS from original sample windows; compare saved autocorrelation pitch with Praat cross-correlation; check known harmonic signals and silence | Actual human pitch ground truth, emotional state, or QA quality |
| Second-paper 12 MFCCs | Independently evaluate the FFT/filterbank/log/DCT equations with identical declared settings; verify all frame coordinates, six vector means and denominators | Recovery of the paper's undocumented settings, or predictive value for our QA items |
| eGeMAPS | Check all 88 values per interval, finiteness, per-speaker medians and valid counts; preserve native warnings and bandwidth caveats | Whether every descriptor is suitable for 8 kHz recordings |
| Noise reduction | Compare MFCCs on identical original windows so boundary changes are not a confound; compare recorded levels; known-clean synthetic harmonic/noise controls | Improved intelligibility or SNR on QA1, for which clean speech is unavailable |

The alternate pitch method is the published
[Praat cross-correlation algorithm](https://www.fon.hum.uva.nl/praat/manual/pitch_analysis_by_raw_cross-correlation.html),
compared with the saved autocorrelation output. Both use Praat and can share
errors. Nearest frame matching allows at most 5.001 ms; no pitch is interpolated
through unvoiced regions. More than 20% pitch disagreement is a review trigger,
informed by the gross-pitch-error convention in
[Graf et al. (2017)](https://www.isca-archive.org/interspeech_2017/graf17_interspeech.pdf).
It is called disagreement, not gross error, when neither track is ground truth.

Known-signal tests include 120, 240, and 350 Hz harmonic sources, silence, and
stationary noise at 20, 10, and 0 dB input SNR. The synthetic noise test uses the
existing [Karam et al. spectral-subtraction adaptation](https://www.scirp.org/pdf/JSIP_2014051615300944.pdf).
SNR against known clean synthetic samples is meaningful for those samples only.
Clean-signal sanity thresholds (99% voiced recall and median error under 20 cents)
are software checks, not clinical or emergency-call acceptance thresholds.
No reference-based real-speech quality score such as PESQ is fabricated.

The MFCC equation check uses vectorized NumPy FFT, triangular filters, and an
explicit orthonormal cosine matrix, without calling the extraction library or
its DCT routine. It checks the declared configuration against the saved output,
not the appropriateness of that configuration for operator assessment.

## Final review and genuine accuracy metrics

Human reference annotations must cover the relevant words or speech intervals.
Listening notes and individual corrections help identify errors; calculating
accuracy also requires a defined, completely annotated evaluation region.
The scoring script supports the following metrics:

- **Transcript:** [JiWER](https://jitsi.github.io/jiwer/) computes substitutions,
  deletions, insertions and WER against a completed human transcript. This follows
  the reference-transcript evaluation approach used by
  [NIST](https://www.nist.gov/system/files/documents/2021/08/03/OpenASR20_EvalPlan_v1_5.pdf).
  Both strings are lowercased, punctuation except apostrophes becomes spaces,
  and whitespace is collapsed. Number forms and names are not silently rewritten.
  A full-call transcript is required for this version. Overlapping speech needs a
  consistent word-order convention; ambiguous passages should remain incomplete.
  WER applies only to the existing ASR branch, since the audio-only branch produces
  no words. WER does not measure word-boundary accuracy.
- **Speaker activity:** [pyannote.metrics](https://pyannote.github.io/pyannote-metrics/reference.html)
  computes DER against human speaker intervals, with `collar=0` and
  `skip_overlap=False`. False alarms, missed speech and speaker confusion are
  retained. Only explicitly completed review regions are scored. Annotation
  gaps outside those regions are not silently treated as true silence.
- **Speech and overlap detection:** time-based precision, recall and F1 use the
  same reviewed regions. Missing denominators are reported as undefined, not as
  perfect scores. No-overlap reference regions cannot establish overlap recall.
- **Roles and appropriateness:** the reviewer separately confirms operator/caller
  roles and interprets gaps, overlaps and processing artifacts. DER permits
  arbitrary speaker-label permutation and therefore does not validate semantic
  operator/caller roles. No calmness, courtesy or other QA classifier is scored.

The reference starts blank. Its annotation mode records whether the reviewer
used model suggestions; this self-report does not prove independence.
QA1 has already informed development and is not a held-out test under any review
mode. A single reviewer also cannot establish inter-rater reliability. Later
generalization claims require untouched calls and an adequate reference set.

## Reproduce and score

Validation uses its own local environment. Existing environments, GPU setup,
remote jobs, and earlier results are not modified.

```bash
python3.11 -m venv experiments/qa1_validation/.venv
experiments/qa1_validation/.venv/bin/python -m pip install -r experiments/qa1_validation/requirements.lock.txt
experiments/qa1_validation/.venv/bin/python -m unittest discover -s tests -p test_qa1_validation.py -v
experiments/qa1_validation/.venv/bin/python experiments/qa1_validation/validate.py --run-name run_002
```

Existing output folders cannot be overwritten. Use a new run name for subsequent
validation runs. The input calls and baseline versions are fixed to QA1.

After a human review file with completed reference fields exists:

```bash
experiments/qa1_validation/.venv/bin/python experiments/qa1_validation/score_reference.py --reference /path/to/qa1_human_review.json --run-name review_001
```

The scorer refuses mismatched calls, blank completed transcripts, incomplete
scored regions, or a reference with no completed metric inputs. A file containing
only listening decisions is still useful for correction, but cannot produce WER
or DER. Scores are written separately in `data/12_qa1_validation/human_scores/`.
No human reference is fabricated or silently accepted as ground truth.

## Artifacts

`data/12_qa1_validation/run_002/` contains the report, original/processed listening
audio, review queue, word flags, frame/interval pitch comparisons, MFCC equation
checks, fixed-window noise sensitivity, synthetic benchmarks, the empty reference
template, source snapshots, dependency versions, and input hashes.

The report's `summary.json` is authoritative for check results. `actual_wer` and
`actual_der` remain null until an explicit human reference is scored. All outputs
remain identifiable local project data and are ignored by Git.

## Completed QA1 checks

The final numerical checks passed: 27,225 MFCC frames match the independent
equations within a maximum absolute coefficient difference of 2.46e-11; all six
12-value mean vectors reproduce exactly. The two workflows share 7,232 identical
original-audio acoustic frame rows. All 271 original word records are preserved,
with 38 carrying text/timing/assignment review flags. These flags are not 38
confirmed transcription errors.

For original audio, the two pitch methods have 4,723 jointly voiced frames,
median absolute difference 8.28 cents, 4.87% voicing disagreement, and 1.40% of
jointly voiced frames differing by more than 20%. The second method is not a
ground-truth pitch track. All 23 eGeMAPS intervals retain the already documented
native warning and remain provisional for research interpretation.

The initial validator in `run_001` found up to a 1.50 dB RMS mismatch. Investigation
showed that reconstructing local frame centers from absolute floating timestamps
changed half-sample rounding ties by one sample in 1,900 of the combined raw and
processed frames. Reconstructing the original local Praat grid, while verifying
every absolute timestamp, gives zero RMS difference. `run_002` records both
diagnostics. Earlier feature outputs were not changed, and the initial validation
run remains as an audit trail.

Ten focused tests cover equations, timestamp rounding, reference completeness,
known WER, label permutations, overlap misses, and unreviewed-region exclusion.
