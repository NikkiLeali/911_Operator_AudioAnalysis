# 911 Call Operator - Audio Analysis Project

CS6378 - Cyber Physical AI
**Team:** Nikki Leali, Suad Mohamed, Jireh Katebe

## Setup

Activate a virtual environemnet

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Then, install the requirements:

```bash
pip install -r requirements.txt
```

Note: the openai-whisper packages requires FFmpeg.
On a Mac:

```bash
brew install ffmpeg
```

## Speaker Diarization Setup

Speaker diarization uses the pretrained pyannote/speaker-diarization-community-1 model from Hugging Face.

1. Log into Hugging Face.
2. Accept the conditions for Community-1
3. Create a read-access token at Hugging Face Tokens
4. Create a .env file containing this token (see `.env.example`)

## The Pipeline

The QA and audio is given.

To get final diarized transcripts, run

```bash
python src/transcribe.py
python src/diarize.py
python src/align_speakers.py
```

Each steps output is saved into their respective data folder. The final useable transcripts are located in `data/04_aligned`

## Pipeline

Generate speaker-labeled transcripts:

python src/transcribe.py
python src/diarize.py
python src/align_speakers.py

Final transcripts are stored in data/04_aligned/.

### Speaker-Role Identification

Call-takers are identified using manual annotations and empirically derived linguistic patterns: service greetings, location requests, and callback requests.

python src/sample_call_openings.py
python src/annotate_call_takers.py

### Speaker-Role Validation

Evaluate the frozen linguistic identification method using the held-out manual annotations.

python src/evaluate_frozen_roles.py prepare
python src/annotate_call_takers.py --validation
python src/evaluate_frozen_roles.py evaluate

## Final Speaker Roles

Combine manual and automatic assignments, review unresolved calls, and generate the finalized speaker-role dataset.

python src/consolidate_speaker_roles.py
python src/annotate_call_takers.py --remaining
python src/finalize_speaker_roles.py

Outputs are stored in data/07_speaker_roles/. Preserve existing annotations and operator mappings.

## Acoustic Feature Extraction

Extract turn-level and frame-level acoustic features using openSMILE eGeMAPSv02, focusing on F0, loudness, jitter, shimmer, and HNR.

python src/extract_acoustic_features.py

## Call-Level Acoustic Aggregation

Aggregate acoustic measurements across call-taker speech turns.

python src/aggregate_acoustic_features.py

The resulting call_level_features.csv contains pooled-frame statistics, within-turn variability, duration-weighted functionals, and extraction-quality indicators.

## Matched calls and simulated conversations

How similar do two calls sound when their QA ratings agree? The [matched-call notebook](notebooks/call_profiles/matched_calls.ipynb) compares 12 measurements of the operator's pitch, loudness and voice quality. Among calls with similar QA ratings and the same recorded call type, the median acoustic distance was **2.08 for the same operator** and **3.94 for different operators**.

**[Download the synthetic call player](notebooks/call_profiles/simulations.html)** using GitHub's **Download raw file** button, then open the file in a browser. It works offline. Choose a version, jump to a wait or interruption, and switch between both voices and the operator alone. All four versions use synthetic voices and fictional personal details.

The [simulation notebook](notebooks/call_profiles/simulations.ipynb) runs directly from the player and the aggregate reference statistics. It reuses the team's extractor to measure how the operator's profile changes across the four versions. The simulations have no independent QA ratings.

To repeat the comparisons with recorded calls, keep `call_level_features.csv` in `data/06_acoustic_features/` and `qa_data.csv` in `data/05_descriptive_stats/`. If the QA table lacks `call_type`, the notebook reads item 1.2 from the local forms in `data/00_qa/`. The notebooks display aggregate results and leave the input files unchanged.

## Linguistic Features

`notebooks/linguistic_semantic_features.ipynb` extracts eight features of operator speech over the whole call from `data/04_aligned`, using the operator labels in `data/07_speaker_roles/finalized_speaker_roles.csv`: MATTR, utterance length (mean, std), lexical density, and NRC VAD valence and arousal (mean, std). Outputs go to `data/05_descriptive_stats/`

Added dependency: `spacy` and english model

```bash
python -m spacy download en_core_web_sm
```

Download the NRC VAD Lexicon by hand into `data/lexicons/NRC-VAD-Lexicon-v2.1.txt` (git-ignored). Find it here: https://saifmohammad.com/WebPages/nrc-vad.html

## About the Data

The organization of the data folder is

```
data/
├── 00_qa/                # original QA evaluations
├── 01_audio/             # original audio recordings
├── 02_transcripts/       # Whisper transcription outputs
├── 03_diarization/       # speaker diarization outputs
├── 04_aligned/           # final speaker-labeled transcripts
├── 05_descriptive_stats/ # QA data and QA descriptive outputs
├── 06_acoustic_features/ # extracted turn, frame and call-level features
└── 07_speaker_roles/     # role annotations, validation and final assignments
```

This data folder numbering system follows the pipeline for transcribing and diarizing the original audio files.
The finalized role CSV is stored in `07_speaker_roles/`. A local symbolic link
at `data/07_speaker_roles/finalized_speaker_roles.csv` is retained solely for
the existing extraction script and its run-manifest hash; it is not a second
copy. Keep the link when resuming the existing extraction run.

NOTE: Audio file `453` has a typo that needs to be fixed. Additionally, Audio file 26 is in two parts. Rather than cleanly merging or resturctuing logic, I temporarily dropped this from the dataset.

### File Naming

For consistency, files will be named as
`{CALL_ID}_{FILE_TYPE}.{extension}`

The call ID is used to match the audio, QA evaluation, and processed outputs.
