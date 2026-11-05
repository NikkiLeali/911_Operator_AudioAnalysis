# src/utils.py

'''
Utilities file for reused functions
'''


import re
from pathlib import Path


# get the call id for file naming
def get_call_id(file_path: Path) -> str:
    match = re.fullmatch(
        r"(\d+)_(AUDIO|QA|TRANSCRIPT|DIARIZATION|ALIGNED)",
        file_path.stem
    )

    if not match:
        raise ValueError(f"Invalid filename: {file_path.name}")

    return match.group(1)


