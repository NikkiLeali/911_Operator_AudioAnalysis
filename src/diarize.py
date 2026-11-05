# src/diarize.py

'''
diarize raw audio files from data/01_audio/ into speaker time stamps
output goes to data/03_diarization/
'''

import json
import os
from pathlib import Path

from pyannote.audio import Pipeline
from utils import get_call_id

from dotenv import load_dotenv
load_dotenv()


AUDIO_DIR = Path("data/01_audio")
OUTPUT_DIR = Path("data/03_diarization")

MODEL_NAME = "pyannote/speaker-diarization-community-1"
EXTENSIONS = {".mp3"} # add as needed


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    audio_files = sorted(
        path for path in AUDIO_DIR.iterdir()
        if path.is_file() and path.suffix.lower() in EXTENSIONS
    )

    # only get once
    pipeline = None

    # loop through all audio files
    for audio_path in audio_files:
        call_id = get_call_id(audio_path)
        output_path = OUTPUT_DIR / f"{call_id}_DIARIZATION.json"

        if output_path.exists():
            print(f"Skipping {call_id}: diarization exists")
            continue

        if pipeline is None:
            token = os.getenv("HF_TOKEN")

            if not token:
                raise RuntimeError("HF_TOKEN is not set")

            pipeline = Pipeline.from_pretrained(
                MODEL_NAME,
                token=token,
            )

        print(f"Diarizing call {call_id}...")

        # actually diariaze
        result = pipeline(str(audio_path))

        segments = [
            {
                "start": round(turn.start, 3),
                "end": round(turn.end, 3),
                "speaker": speaker,
            }
            for turn, speaker in result.speaker_diarization
        ]

        exclusive_segments = [
            {
                "start": round(turn.start, 3),
                "end": round(turn.end, 3),
                "speaker": speaker,
            }
            for turn, speaker in result.exclusive_speaker_diarization
        ]

        output = {
            "call_id": call_id,
            "audio_file": audio_path.name,
            "model": MODEL_NAME,
            "speakers": sorted(set(s["speaker"] for s in segments)),
            "segments": segments,
            "exclusive_segments": exclusive_segments,
        }

        output_path.write_text(
            json.dumps(output, indent=2),
            encoding="utf-8",
        )

        print(f"Saved {output_path}")


if __name__ == "__main__":
    main()
