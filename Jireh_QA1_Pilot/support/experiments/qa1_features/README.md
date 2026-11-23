# QA1 acoustic and interaction feature pilot

This experiment adapts acoustic measurements from Dantas et al. (2026) and the
standard eGeMAPS feature set to QA1's saved Nemotron speaker timeline. It adds
conversation timing while preserving the original audio, words, timestamps,
speaker assignments, and operator QA labels. No model is trained or rerun.

Only the confirmed QA1 audio hash is accepted. There is no dataset-wide option.
Outputs are private local files under `data/09_qa1_features/<run-name>/`, ignored
by Git. An existing run directory cannot be overwritten. This experiment does
not replace the older pipeline or any previous results.

## Environment and execution

The separate environment is `experiments/qa1_features/.venv`. It runs on the local
CPU; no Jarvis job, system package, GPU configuration, or earlier environment is
changed. The resolved package versions are in `requirements.lock.txt` and copied
into each run. The initial dependency specifications are in `requirements.txt`.

From `Jireh_QA1_Pilot/support/`:

```bash
python3.11 -m venv experiments/qa1_features/.venv
experiments/qa1_features/.venv/bin/python -m pip install -r experiments/qa1_features/requirements.lock.txt
experiments/qa1_features/.venv/bin/python -m unittest discover -s tests -p test_acoustic_pilot.py -v
experiments/qa1_features/.venv/bin/python experiments/qa1_features/run.py --run-name run_002
```

Choose a new run name for every execution. The runner verifies the QA1 audio
hash, call IDs, and associated input hashes; saves copies of its extraction code
and installed versions; and checks that input files did not change. It uses the
previously saved operator-question anchors only as a provisional role mapping.
The two human-confirmed caller replies are used only for a post-extraction check,
not to adjust model outputs, boundaries, or features.

The current saved baseline is `data/09_qa1_features/run_002/`.
`run_001` is retained as the initial run; `run_002` adds native openSMILE
diagnostics for every processed interval. The acoustic and timing values are
unchanged between these two runs.

## Adopted measurements

| Layer | Implementation |
| --- | --- |
| Basic acoustic measurements | Praat autocorrelation pitch (75–500 Hz, 10 ms step), pitch dispersion/range, pitch slopes within voiced stretches, 30 ms RMS recording level, and HNR. Summaries pool eligible frames for each speaker. |
| Standard acoustic descriptors | openSMILE 2.6.0, eGeMAPSv02, 88 functionals per eligible continuous single-speaker interval. Speaker summaries are unweighted medians of interval functionals, with valid-interval counts. They are not whole-call eGeMAPS functionals. |
| Timing | Internal speech-free intervals, boundary silence, overlap duration and onset attribution, exclusive speech share, continuous bout duration, and signed timing of unambiguous floor transfers. |
| Word rate | Original ASR words that receive an acoustic assignment and fall wholly inside an eligible interval, divided by that interval's duration. Counts and denominators are saved. This is not syllable articulation rate or a corrected transcript rate. |
| Trajectories | Frame-level measurements on original recording time and first/last-third pitch and level summaries when at least two voiced seconds are available in the section. The first third is not a known neutral baseline. |

The first study used verified phonetic annotations and SpeechRhythmExtractor.
This pilot does not reproduce its complete phonetic rhythm, articulation-rate,
peak/valley, or exact chunk aggregation procedure. It uses independently
implemented Praat measurements plus the published eGeMAPS implementation.
SpeechRhythmExtractor source was consulted as a methodological reference; its
code has not been copied into this experiment.

## Overlap and short intervals

Keep the complete call. Partition the speaker timeline into exclusive speech,
simultaneous speech, and no detected speech. Overlap is excluded from both
speakers' acoustic summaries but remains in the timing table and listening
report. A word touching overlap or competing speaker intervals remains
unassigned by the acoustic method. Other words require at least 80% coverage
by one speaker. New assignments are nested under `nemotron_assignment`; every
original word field remains unchanged.

Trim 40 ms from each exclusive interval boundary. Basic acoustic extraction
requires at least 250 ms afterward; eGeMAPS requires at least one second.
Standard-feature aggregation additionally requires at least 200 ms of voiced
Praat frames, finite output, and no Python extraction warning. Native diagnostic
messages are also retained for every interval. The `egemapsv02_smoE` buffer
warning, also present in the upstream documentation example, is explicitly
flagged and allowed only in exploratory aggregates; other native warnings or
errors exclude the interval from aggregation. These are pilot
eligibility settings, not thresholds validated for this task. Skipped short
replies remain in the transcript and timing outputs. Coverage is reported.

Pitch smoothing is confined to voiced islands, split at adjacent changes greater
than six semitones; excluded jumps are counted. Slopes never cross silence,
speaker changes, overlap, or artificial audio joins. An additional boundary
sensitivity check restricts the saved frames to 80 ms interiors; this is not a
second pitch-tracking run or a measure of diarization accuracy.

Overlap with return to the first speaker is not counted as a floor transfer.
For a clear A → A+B → B sequence, the signed gap is negative. A positive gap
means B begins after A ends. File boundaries never create response gaps. No
overlap is automatically called an interruption, and no speech-free interval
is automatically labeled inappropriate dead air or an unexplained hold.
Those interpretations need surrounding language and task context.

## Recording limitations and validation

QA1 is an 8 kHz, two-channel recording. Channels are highly correlated and are
averaged without gain normalization, consistent with the diarization input.
Praat uses the native 8 kHz signal. openSMILE receives a resampled 16 kHz signal;
resampling does not restore missing frequencies. Spectral, formant, MFCC, and
voice-quality measurements carry interpretation flags in `feature_catalog.json`.
Producing 88 numeric values does not establish that all 88 are suitable for this
telephone recording. RMS values are relative digital levels, not physical vocal
loudness; jitter/shimmer/HNR are exploratory recording-dependent descriptors.

The model's predicted overlap can itself be wrong or incomplete. Full-call
diarization, exact boundaries, and role mapping remain unvalidated.
The 15 tests check timeline accounting, file cuts, word preservation, abstention,
known synthetic pitch/level, missing values, and standard extraction dimensions;
they do not estimate real-call accuracy.

## Outputs

- `summary.json`: provenance, configuration, coverage, timing, QA labels,
  boundary sensitivity, and the two development-reference checks.
- `alignment_nemotron.json`: all original word records with separate new
  acoustic assignments and counts; original timestamps and labels retained.
- `timeline.json`, `timeline_events.csv`: full activity partition, pauses,
  overlaps, and floor transfers on original call time.
- `frames.csv`, `interval_features.csv`, `speaker_features.csv`: acoustic
  measurements with speaker IDs, original times, eligibility, and denominators.
- `egemaps_intervals.csv`, `egemaps_speaker_medians.csv`: 88 standard features
  per processed interval and explicitly defined speaker aggregates.
- `qa_labels.json`, `operator_candidate_features.csv`: original call QA row
  and target labels joined to the operator candidate after extraction.
- `feature_catalog.json`, `source/`, `requirements.lock.txt`, `opensmile_logs/`:
  definitions, interpretation flags, code snapshots, versions, and native logs.

This stage produces descriptive features, not automatic scores for listening,
calmness, courtesy, professionalism, or stress. Contextual language tags and
validation across other calls remain subsequent work. The current seven QA
targets have insufficient negative examples for a credible prediction study;
see the [QA label counts](../../docs/COHORT_NOTES.md).

## Method sources

- [Dantas et al., first emergency-operator acoustic study](https://doi.org/10.1016/j.jvoice.2026.09.067): starting acoustic dimensions and comparison with human perception.
- [Eyben et al., GeMAPS](https://sail.usc.edu/publications/files/eyben-preprinttaffc-2015.pdf): standardized acoustic descriptor rationale.
- [openSMILE documentation](https://audeering.github.io/opensmile-python/usage.html): the eGeMAPSv02 implementation and feature definitions. Its license permits research/educational use and distinguishes commercial use.
- [Templeton et al., response timing](https://www.pnas.org/doi/10.1073/pnas.2116915119): motivation for conversational timing, not an emergency-QA threshold.
