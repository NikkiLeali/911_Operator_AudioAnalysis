# src/transcribe.py

'''
transcribe raw audio files from data/audio into text
output goes to data/transcripts
'''

import json
from pathlib import Path
import whisper


AUDIO_DIR = Path("data/audio")
OUTPUT_DIR = Path("data/transcripts")
MODEL_NAME = "small.en"

EXTENSIONS = {".mp3"} # add as needed


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    audio_files = sorted(
        path for path in AUDIO_DIR.iterdir()
        if path.suffix.lower() in EXTENSIONS
    )

    # load model only once
    model = None

    for audio_path in audio_files:
        output_path = OUTPUT_DIR / f"{audio_path.stem}.json"

        # check if audio has been transcribed already
        if output_path.exists():
            print(f"Skipping {audio_path.name}: transcript exists")
            continue

        if model is None:
            model = whisper.load_model(MODEL_NAME)

        print(f"Transcribing {audio_path.name}")

        # transcribe with model
        result = model.transcribe(
            str(audio_path),
            language="en",
            fp16=False,
        )

        output = {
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
