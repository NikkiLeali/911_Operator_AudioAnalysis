# src/align_speakers.py

'''
align transcription segments with diarization speaker timestamps
output goes to data/04_aligned/
'''

import json
from pathlib import Path

from utils import get_call_id

TRANSCRIPT_DIR = Path("data/02_transcripts")
DIARIZATION_DIR = Path("data/03_diarization")
OUTPUT_DIR = Path("data/04_aligned")


# find the speaker with the greatest timestamp overlap 
def get_speaker(start, end, speaker_segments):
    overlap_by_speaker = {}

    for segment in speaker_segments:
        overlap = max(
            0,
            min(end, segment["end"]) - max(start, segment["start"])
        )

        if overlap > 0:
            speaker = segment["speaker"]
            overlap_by_speaker[speaker] = (
                overlap_by_speaker.get(speaker, 0) + overlap
            )

    if not overlap_by_speaker:
        return None

    return max(overlap_by_speaker, key=overlap_by_speaker.get)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    transcript_files = sorted(
        TRANSCRIPT_DIR.glob("*_TRANSCRIPT.json")
    )

    # loop through all transcript files
    for transcript_path in transcript_files:
        call_id = get_call_id(transcript_path)

        diarization_path = (
            DIARIZATION_DIR / f"{call_id}_DIARIZATION.json"
        )
        output_path = OUTPUT_DIR / f"{call_id}_ALIGNED.json"

        if output_path.exists():
            print(f"Skipping {call_id}: alignment exists")
            continue

        if not diarization_path.exists():
            print(f"Skipping {call_id}: no diarization found")
            continue

        transcript = json.loads(
            transcript_path.read_text(encoding="utf-8")
        )
        diarization = json.loads(
            diarization_path.read_text(encoding="utf-8")
        )

        # use exclusive diarization to assign at most one speaker
        # still only one speaker for overlapping speech
        speaker_segments = diarization["exclusive_segments"]

        aligned_segments = []

        for segment in transcript["segments"]:
            speaker = get_speaker(
                segment["start"],
                segment["end"],
                speaker_segments,
            )

            aligned_segments.append({
                "start": segment["start"],
                "end": segment["end"],
                "speaker": speaker,
                "text": segment["text"],
            })

        output = {
            "call_id": call_id,
            "audio_file": transcript["audio_file"],
            "transcription_model": transcript["model"],
            "diarization_model": diarization["model"],
            "segments": aligned_segments,
        }

        output_path.write_text(
            json.dumps(output, indent=2),
            encoding="utf-8",
        )

        print(f"Saved {output_path}")


if __name__ == "__main__":
    main()
