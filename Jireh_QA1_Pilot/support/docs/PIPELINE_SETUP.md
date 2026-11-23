# Running the QA1 pipeline

Run these commands from `Jireh_QA1_Pilot/support/`. All inputs and generated
outputs belong in its local `data/` directory. Audio, transcripts, annotations,
and saved analysis outputs are excluded from Git.

## Environments

Each experiment has its own requirements and environment. The lock files record
the Python 3.11 environments used for the pilot.

```bash
python3.11 -m venv experiments/qa1_features/.venv
experiments/qa1_features/.venv/bin/python -m pip install -r experiments/qa1_features/requirements.lock.txt

python3.11 -m venv experiments/qa1_audio_only/.venv
experiments/qa1_audio_only/.venv/bin/python -m pip install -r experiments/qa1_audio_only/requirements.lock.txt

python3.11 -m venv experiments/qa1_validation/.venv
experiments/qa1_validation/.venv/bin/python -m pip install -r experiments/qa1_validation/requirements.lock.txt
```

## Local inputs

The feature runners consume the saved QA1 preprocessing and model outputs.
Keep their original directory structure and file contents so recorded hashes
continue to match.

| Input | Local location under `support/` |
| --- | --- |
| Prepared QA1 recording | `data/01_prepared_audio/1_AUDIO.flac` |
| QA metadata | `data/05_preprocessing/qa_calls.csv` |
| Original word alignment, role evidence, and limited listening reference | `data/07_diarization_fix/call_1/` |
| Pretrained model outputs and comparison | `data/08_remote_qa1/` |
| Independent original/processed audio and speaker timelines | `data/10_qa1_audio_only/remote/run_001/` |

The [model experiment](../experiments/remote_qa1/README.md) describes inference.
The [audio-only experiment](../experiments/qa1_audio_only/README.md) describes
noise reduction and the separate speaker timelines. Model inference remains
restricted to QA1.

## Feature extraction

Choose a new run name each time. Existing result directories are protected
against overwriting.

```bash
experiments/qa1_features/.venv/bin/python experiments/qa1_features/run.py --run-name features_001
experiments/qa1_audio_only/.venv/bin/python experiments/qa1_audio_only/run.py --run-name audio_001
```

These commands extract features from saved model outputs. They preserve the
recording timeline and run without training a model.

## Comparison and validation

The comparison and validation scripts read the fixed pilot baselines
`data/09_qa1_features/run_002/` and `data/10_qa1_audio_only/run_001/`.
A new output run name still compares those baselines. Comparing newly extracted
features requires explicitly updating the input selection.

```bash
experiments/qa1_audio_only/.venv/bin/python experiments/qa1_audio_only/compare.py --run-name comparison_001
experiments/qa1_validation/.venv/bin/python experiments/qa1_validation/validate.py --run-name validation_001
```

Validation saves equation checks, synthetic controls, timing checks, and an
annotation template. Completed human reference annotations can then be scored:

```bash
experiments/qa1_validation/.venv/bin/python experiments/qa1_validation/score_reference.py --reference /absolute/path/to/qa1_human_review.json --run-name review_001
```

Word error rate requires a completed reference transcript. Diarization and
speech-detection scores require fully annotated time regions. Partial speaker
corrections alone do not establish either accuracy measure.

## Software checks

```bash
experiments/qa1_features/.venv/bin/python -m unittest discover -s tests -p test_acoustic_pilot.py -v
experiments/qa1_audio_only/.venv/bin/python -m unittest discover -s tests -p test_qa1_audio_only.py -v
experiments/qa1_validation/.venv/bin/python -m unittest discover -s tests -p test_qa1_validation.py -v
python3 -m unittest discover -s tests -p test_remote_pilot.py -v
```

These checks use synthetic fixtures and preserve the saved call outputs.
