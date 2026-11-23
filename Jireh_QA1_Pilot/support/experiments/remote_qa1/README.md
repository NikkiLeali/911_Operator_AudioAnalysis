# QA1 experiments on Jarvis

Remote workspace: `katebej@jarvis.isis.vanderbilt.edu:/isis/home/katebej/cps_911_qa1_pilot`

This experiment compares three already-trained models on **QA1 only**. The
original acoustic pipeline, earlier pilot outputs, and source recordings remain
separate. No QA-rating classifier or diarization model is trained here.

The remote machine has two NVIDIA RTX 6000 Ada GPUs, each with 48 GB. The runner
uses one selected GPU and checks its utilization and memory before starting.
It never changes the GPU driver, CUDA system installation, shell profiles,
system Python, or another project environment. Python 3.12 is provided by the
host; CUDA-enabled PyTorch and all other packages are installed in this folder's
`.venv`. Environment variables and caches are scoped by the `run` wrapper.

## Layout

```text
cps_911_qa1_pilot/
  .venv/                 isolated Python packages
  run                    command wrapper; sets project-local caches and temp paths
  inputs/                hash-verified QA1 audio and original automatic outputs
  src/pilot.py           bounded download and GPU inference commands
  models/                pinned model snapshots; no duplicate GGUF downloads
  outputs/{model}/       raw model outputs, timings, script copy, summary
  logs/                  installation/download/inference logs
  manifests/             input scope, model hashes, environment, home-file baseline
  requirements.lock.txt  installed package versions
  cache/, tmp/, licenses/
```

The remote workspace is private to the account (mode 700). No system-wide
installation or persistent service is needed. The working audio is identifiable;
only QA1 was transferred to this user-authorized SSH machine. Inference is offline
after model downloads. Human listening answers and QA ratings are not inference
inputs. The runner rejects any other audio hash and has no dataset-wide option.

## Reuse

```bash
ssh katebej@jarvis.isis.vanderbilt.edu
cd /isis/home/katebej/cps_911_qa1_pilot
./run python -c 'import torch; print(torch.cuda.is_available())'
./run python src/pilot.py download nemotron
./run python src/pilot.py run nemotron --gpu 0
```

Models: `nemotron`, `context`, `vibevoice`. Run one inference at a time; the
runner takes a project lock. Completed result directories are protected from
accidental overwrite. Create a separately named experiment for a new configuration.
The shared filesystem must retain at least 20 GiB free after a model download.

For an interactive shell with the same isolated paths:

```bash
./run bash --noprofile --norc
```

## Model inputs and interpretation

- [DiarizationLM-Gemma-4-E4B-v1](https://huggingface.co/diarizers-community/DiarizationLM-Gemma-4-E4B-v1)
  receives the original acoustic speaker-labeled transcript using its documented
  prompt format. Unknown labels need provisional acoustic-dominant/nearest input
  labels; those imputations are recorded. Generated words cannot replace source
  text. Speaker labels transfer only to matched original words; unmatched words
  abstain. This uses learned model weights, without hand-written answer patterns.
- [Nemotron-3-Diarization](https://huggingface.co/nvidia/Nemotron-3-Diarization)
  receives the full audio and predicts speaker intervals, including overlap.
  Speaker count is not forced by this model runner.
- [VibeVoice-ASR-HF](https://huggingface.co/microsoft/VibeVoice-ASR-HF)
  receives the full audio and produces a new transcript, timestamps, and speaker
  IDs. It uses Microsoft's Transformers checkpoint, not hosted inference. Its
  transcript needs separate evaluation; its timestamps are not assumed identical
  to the original ASR timestamps.

All checkpoints are revision-pinned in `pilot.py`, with downloaded-file hashes
saved in manifests. Existing CUDA 12.8 driver support is used through
`torch==2.9.1+cu128`; `transformers==5.24.0` supplies the model implementations.
The complete installed versions are recorded remotely in `requirements.lock.txt`.

The two multimodal implementations use eager attention because propagating an
SDPA override to their audio encoders is unsupported in Transformers 5.24. For
VibeVoice, the 240,000-sample audio chunk size is configured on the model object;
this library version rejects it as a `generate()` keyword argument. No library
source or system package was patched.

## QA1 development results

| Model | Observed result |
| --- | --- |
| Nemotron-3-Diarization | Found two speakers without forcing the count. Both known caller-reply intervals map to the caller candidate. About 3.4 seconds including model loading; 0.41 GiB peak PyTorch allocation. |
| DiarizationLM-Gemma-4-E4B-v1 | Both known replies map to the caller candidate. All 271 input words matched generated words and retain their original text/timing in the saved alignment. Proposes 13 changes to previously assigned labels and fills 26 previously unknown labels; these additional changes are unvalidated. About 29.7 seconds; 14.89 GiB peak PyTorch allocation. |
| VibeVoice-ASR-HF | Generated 20 segments with two speaker IDs and three unattributed events. Merged a long interval containing both people and omitted the repeated replies. Not a suitable replacement based on this example. |

VibeVoice inference completed, but the initial parser rejected an event without
a `Speaker` field. The parser was fixed to retain such events as unknown; the
saved raw generation was reprocessed without another GPU run. Its runtime and
peak allocation were not captured and are explicitly missing, rather than
estimated. Earlier failed setup attempts are preserved in the remote logs.

The preferred candidate for further QA1 listening review is Nemotron, because it
provides audio-based timing for acoustic measurements. Learned context correction
is an additional comparison, not proof that disputed audio belongs to a speaker.
Saved Nemotron intervals supply the subsequent acoustic feature experiment.

## Local comparison

Results are copied back into ignored `data/08_remote_qa1/outputs/`. From the local
project directory:

```bash
.venv/bin/python experiments/remote_qa1/evaluate.py
```

This saves comparison summaries and word-label checks under `data/08_remote_qa1/`.
Role mapping uses the earlier operator-question intervals as unvalidated anchors.
The only human reference is two caller replies, at approximate ASR word intervals.
This is a development check, **not a full-call accuracy estimate or a test of
generalization**. Agreement on two words does not validate other changes. No new
model's outputs are automatically promoted into acoustic-feature tables.
