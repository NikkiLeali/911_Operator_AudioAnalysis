# src/utils.py

'''
Utilities file for reused functions
'''


import re
from pathlib import Path


# get the call id for file naming
def get_call_id(audio_path: Path) -> str:
    match = re.fullmatch(r"(\d+)_AUDIO", audio_path.stem)

    if not match:
        raise ValueError(f"Invalid audio filename: {audio_path.name}")

    return match.group(1)


