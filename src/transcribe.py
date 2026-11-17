# src/transcribe.py

'''
transcribe raw audio files from data/01_audio/ into text
output goes to data/02_transcripts/
'''

import json
from pathlib import Path

import whisper
from utils import get_call_id


AUDIO_DIR = Path("data/01_audio")
OUTPUT_DIR = Path("data/02_transcripts")
MODEL_NAME = "small.en"

EXTENSIONS = {".mp3"} # add as needed
BATCH_SIZE = 10  # set to None to process all files

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    audio_files = sorted(
        (path for path in AUDIO_DIR.iterdir()
        if path.is_file() and path.suffix.lower() in EXTENSIONS),
        key=lambda path: int(get_call_id(path))
    )

    # find files that haven't been transcribed yet
    remaining_files = [
        path for path in audio_files
        if not (OUTPUT_DIR / f"{get_call_id(path)}_TRANSCRIPT.json").exists()
    ]
    print(f"Total audio files: {len(audio_files)}")
    print(f"Already transcribed: {len(audio_files) - len(remaining_files)}")
    print(f"Remaining: {len(remaining_files)}")

    # only process the next batch
    if BATCH_SIZE is not None:
        remaining_files = remaining_files[:BATCH_SIZE]

    # load model only once
    model = None

    # loop through the next batch of unprocessed audio files
    for audio_path in remaining_files:
        call_id = get_call_id(audio_path)
        output_path = OUTPUT_DIR / f"{call_id}_TRANSCRIPT.json"

        if model is None:
            model = whisper.load_model(MODEL_NAME)

        print(f"Transcribing {audio_path.name}")

        # actually transcribe
        result = model.transcribe(
            str(audio_path),
            language="en",
            fp16=False,
        )

        output = {
            "call_id": call_id,
            "audio_file": audio_path.name,
            "model": MODEL_NAME,
            "language": result["language"],
            "text": result["text"].strip(),
            "segments": [
                {
                    "start": segment["start"],
                    "end": segment["end"],
                    "text": segment["text"].strip(),
                }
                for segment in result["segments"]
            ],
        }

        output_path.write_text(
            json.dumps(output, indent=2),
            encoding="utf-8",
        )

        print(f"Saved {output_path}")


if __name__ == "__main__":
    main()
