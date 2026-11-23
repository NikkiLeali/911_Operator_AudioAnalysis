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
python src/align speakers.py
```

Each steps output is saved into their respective data folder. The final useable transcripts are located in `data/04_aligned`

## About the Data

The organization of the data folder is

```
data/
├── 00_qa/                # original QA evaluations
├── 01_audio/             # original audio recordings
├── 02_transcripts/       # Whisper transcription outputs
├── 03_diarization/       # speaker diarization outputs
├── 04_aligned/           # final speaker-labeled transcripts
└── 05_descriptive_stats/ # descriptive stats output on provided data
```

This data folder numbering system follows the pipeline for transcribing and diarizing the original audio files.

NOTE: Audio file `453` has a typo that needs to be fixed. Additionally, Audio file 26 is in two parts. Rather than cleanly merging or resturctuing logic, I temporarily dropped this from the dataset.

### File Naming

For consistency, files will be named as
`{CALL_ID}_{FILE_TYPE}.{extension}`

The call ID is used to match the audio, QA evaluation, and processed outputs.
