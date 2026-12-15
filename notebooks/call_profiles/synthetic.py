"""Recompute operator measurements from the synthetic tracks embedded in the player."""
import base64
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from profiles import HERE, standardize, supported


def recordings():
    # The player stores FLAC audio and rendered operator intervals in one JSON block.
    marker = '<script id="simulations" type="application/json">'
    html = (HERE / "simulations.html").read_text(encoding="utf-8")
    return json.loads(html.split(marker, 1)[1].split("</script>", 1)[0])


def extract():
    """Use the team's extractor and aggregator without changing its data folder."""
    import soundfile as sf
    from extract_acoustic_features import MARGIN, extract_call, feature_extractors
    from aggregate_acoustic_features import aggregate_call

    functionals, descriptors, names = feature_extractors()
    rows = {}
    with TemporaryDirectory() as tmp:
        audio = Path(tmp) / "operator.flac"
        timing = Path(tmp) / "turns.json"
        for case in recordings():
            audio.write_bytes(base64.b64decode(case["operator"], validate=True))
            info = sf.info(audio)
            if info.samplerate != 8000 or info.channels != 1 or info.frames != round(case["seconds"] * 8000):
                raise ValueError("Expected an 8 kHz mono operator track on the call timeline")
            role = dict(call_id=case["id"], operator_id="synthetic", speaker_label="OPERATOR",
                        assignment_status="synthetic", speaker_assignment_error="",
                        general_error_flag="", validation_error_flag="", diarization_label_check="known")
            segments = [dict(speaker="OPERATOR", start=a, end=b) for a, b in case["turns"]]
            timing.write_text(json.dumps(dict(call_id=case["id"], audio_file=audio.name,
                                              segments=segments)))
            turns, frames = extract_call(role, audio, timing, functionals, descriptors, names)
            meta = dict(call_id=case["id"], turn_count=len(turns), frame_count=len(frames),
                        quality_counts=turns.quality_status.value_counts().to_dict())
            rows[case["label"]] = aggregate_call(role, turns, frames, meta, names, MARGIN)
    result = pd.DataFrame.from_dict(rows, orient="index")
    if not supported(result).all():
        raise ValueError("At least one simulation lacks adequate speech or feature coverage")
    return result


def saved_reference():
    """Only aggregate means, sample standard deviations and sample size are shared."""
    return pd.read_csv(HERE / "reference.csv", index_col="feature")


def baseline_distances(rows, reference):
    z = standardize(rows, reference)
    return pd.Series(np.linalg.norm(z - z.loc["Baseline"], axis=1),
                     index=z.index, name="Distance from synthetic baseline")


def compare_to_peers(rows, reference, z, pairs, anchor="1"):
    """Select the reference group from the recorded call's QA and type matches only."""
    matched = pairs.loc[pairs.type.ne("") & (pairs.a.eq(anchor) | pairs.b.eq(anchor))]
    peers = matched.a.where(matched.b.eq(anchor), matched.b)
    if peers.empty or peers.duplicated().any() or peers.eq(anchor).any():
        raise ValueError("Expected a nonempty set of distinct matches for the recorded call")
    synthetic = standardize(rows, reference)
    if not z.columns.equals(synthetic.columns):
        raise ValueError("All profiles must use the same measurements in the same order")
    points = pd.concat([z.loc[[anchor]].rename(index={anchor: "Recorded call"}), synthetic])
    distances = pd.DataFrame({name: np.linalg.norm(z.loc[peers] - point, axis=1)
                              for name, point in points.iterrows()})
    return distances.agg(["count", "mean", "min", "max"]).T
