# src/transcribe.py

'''
transcribe raw audio files from data/01_audio/ into text
output goes to data/02_transcripts/
'''

import json
import re
from pathlib import Path
import whisper


AUDIO_DIR = Path("data/01_audio")
OUTPUT_DIR = Path("data/02_transcripts")
MODEL_NAME = "small.en"

EXTENSIONS = {".mp3"} # add as needed


# get the call id for file naming
def get_call_id(audio_path):
    match = re.fullmatch(r"(\d+)_AUDIO", audio_path.stem)

    if not match:
        raise ValueError(f"Invalid audio filename: {audio_path.name}")

    return match.group(1)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    audio_files = sorted(
        path for path in AUDIO_DIR.iterdir()
        if path.suffix.lower() in EXTENSIONS
    )

    # load model only once
    model = None

    # loop through all files in data/01_audio/
    for audio_path in audio_files:
        call_id = get_call_id(audio_path)
        output_path = OUTPUT_DIR / f"{call_id}_TRANSCRIPT.json"

        # check if audio has been transcribed already
        if output_path.exists():
            print(f"Skipping {audio_path.name}: transcript exists")
            continue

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
