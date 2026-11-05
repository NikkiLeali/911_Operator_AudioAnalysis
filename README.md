# 911 Call Operator - Audio Analysis Project

CS6378 - Cyber Physical AI
Nikki Leali, Suad Mohamed, Jireh Katebe

## Setup

First install the requirements:
```bash
pip install -r requirements.txt
```

Note: the openai-whisper packages requires ffmpeg. On a Mac:
```bash
brew install ffmpeg
```

## Data

The organization of the data folder is 
```bash
data/
├── 00_qa/             # original QA evaluations
├── 01_audio/          # original audio recordings
├── 02_transcripts/    # Whisper transcription outputs
├── 03_diarization/    # speaker diarization outputs
└── 04_aligned/        # final speaker-labeled transcripts
```

This data folder numbering system follows the pipeline for transcribing and diarizing the original audio files. 

### File Naming

For consistency, files will be named as
`{CALL_ID}_{FILE_TYPE}.{extension}`

