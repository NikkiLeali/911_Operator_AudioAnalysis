# scripts/check_invalid_filenames.py

import sys
from pathlib import Path

sys.path.insert(0, "src")
from utils import get_call_id

for path in sorted(Path("data/01_audio").glob("*.mp3")):
    try:
        get_call_id(path)
    except ValueError:
        print(f"Invalid filename: {path.name}")
