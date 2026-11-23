"""Acoustic and interaction measurements; no inference of QA or emotional state.

Speaker intervals, word assignments, and roles remain separate measurements.
All times refer to the original recording. Silence means no detected speech.
"""

import math

import numpy as np
from scipy.ndimage import median_filter


def number(value):
    return float(value) if value is not None and math.isfinite(value) else None


def stats(values, prefix):
    values = np.asarray([x for x in values if x is not None], dtype=float)
    values = values[np.isfinite(values)]
    functions = {"mean": np.mean, "median": np.median, "sd": np.std,
                 "p10": lambda x: np.percentile(x, 10),
                 "p90": lambda x: np.percentile(x, 90),
                 "iqr": lambda x: np.percentile(x, 75) - np.percentile(x, 25)}
    return {f"{prefix}_{key}": number(fn(values)) if len(values) else None
            for key, fn in functions.items()}


def complete_timeline(segments, parts, duration):
    """Partition unioned speaker activity, including silence and file boundaries."""
    ordered_parts = sorted(parts, key=lambda p: p["start"])
    for i, part in enumerate(ordered_parts):
        if not 0 <= part["start"] < part["end"] <= duration + 1e-6:
            raise ValueError("Invalid source part bounds")
        if i and ordered_parts[i - 1]["end"] > part["start"]:
            raise ValueError("Source parts overlap")
    for s in segments:
        if not 0 <= s["start"] < s["end"] <= duration + 1e-6 or s["speaker"] is None:
            raise ValueError("Invalid diarization interval")
    timeline = []
    for part in ordered_parts:
        inside = [s for s in segments if s["start"] < part["end"] and s["end"] > part["start"]]
        edges = sorted({part["start"], part["end"],
                        *[max(part["start"], s["start"]) for s in inside],
                        *[min(part["end"], s["end"]) for s in inside]})
        for start, end in zip(edges, edges[1:]):
            speakers = sorted({s["speaker"] for s in inside if s["start"] < end and s["end"] > start})
            if timeline and timeline[-1]["part"] == part["part"] and timeline[-1]["speakers"] == speakers:
                timeline[-1]["end"] = end
            else:
                timeline.append({"part": part["part"], "start": start, "end": end, "speakers": speakers})
    for i, row in enumerate(timeline):
        row["interval_id"] = i
        row["kind"] = "exclusive_speech" if len(row["speakers"]) == 1 else "overlap" if row["speakers"] else "no_detected_speech"
    return timeline


def assign_words(original_rows, timeline, minimum_coverage=0.8):
    """Add a nested assignment without modifying any original record field."""
    output = []
    for index, row in enumerate(original_rows):
        start, end = row["start"], row["end"]
        spans = [s for s in timeline if s["part"] == row.get("part", 1)
                 and s["start"] < end and s["end"] > start]
        coverage = {}
        has_overlap = any(len(s["speakers"]) > 1 for s in spans)
        for s in spans:
            for speaker in s["speakers"]:
                coverage[speaker] = coverage.get(speaker, 0) + max(0, min(end, s["end"]) - max(start, s["start"]))
        dominant = max(coverage, key=coverage.get) if coverage else None
        fraction = min(1.0, coverage.get(dominant, 0) / (end - start)) if end > start else 0
        status = ("invalid_duration" if end <= start else "simultaneous_speech" if has_overlap
                  else "multiple_speakers" if len(coverage) > 1 else "no_speech_coverage" if not coverage
                  else "low_coverage" if fraction < minimum_coverage else "assigned")
        output.append({**row, "source_word_index": index,
                       "nemotron_assignment": {"speaker": dominant if status == "assigned" else None,
                                                "status": status, "coverage_fraction": fraction,
                                                "overlap_seconds_by_speaker": coverage}})
    return output


def conversation_events(timeline):
    """Separate pauses, overlap, and unambiguous floor transfers.

An overlap with return to the first speaker is not a floor transfer. Its
communicative function (e.g. acknowledgment versus interruption) is unknown.
"""
    events = []
    for i, current in enumerate(timeline):
        before = timeline[i - 1] if i and timeline[i - 1]["part"] == current["part"] else None
        after = timeline[i + 1] if i + 1 < len(timeline) and timeline[i + 1]["part"] == current["part"] else None
        base = {"part": current["part"], "start": current["start"], "end": current["end"],
                "duration_seconds": current["end"] - current["start"]}
        if not current["speakers"]:
            internal = before is not None and after is not None
            previous = before["speakers"] if before else []
            following = after["speakers"] if after else []
            category = ("recording_boundary" if not internal else
                        "within_speaker" if len(previous) == 1 and previous == following else
                        "between_speakers" if len(previous) == len(following) == 1 else "ambiguous")
            events.append({**base, "event": "no_detected_speech", "category": category,
                           "internal": internal, "previous_speakers": previous, "following_speakers": following})
            if category == "between_speakers":
                events.append({**base, "event": "floor_transfer", "category": "gap",
                               "from_speaker": previous[0], "to_speaker": following[0],
                               "signed_gap_seconds": base["duration_seconds"]})
        elif len(current["speakers"]) > 1:
            prior = before["speakers"] if before else []
            following = after["speakers"] if after else []
            entrants = sorted(set(current["speakers"]) - set(prior))
            initiator = entrants[0] if len(prior) == 1 and len(entrants) == 1 else None
            events.append({**base, "event": "overlap", "speakers": current["speakers"],
                           "onset_speaker": initiator, "category": "function_unreviewed"})
            if (len(current["speakers"]) == 2 and len(prior) == len(following) == 1
                    and prior != following and set(prior + following) == set(current["speakers"])):
                events.append({**base, "event": "floor_transfer", "category": "overlap",
                               "from_speaker": prior[0], "to_speaker": following[0],
                               "signed_gap_seconds": -base["duration_seconds"]})
        elif before and len(before["speakers"]) == 1 and before["speakers"] != current["speakers"]:
            events.append({"part": current["part"], "start": current["start"], "end": current["start"],
                           "duration_seconds": 0.0, "event": "floor_transfer", "category": "touching",
                           "from_speaker": before["speakers"][0], "to_speaker": current["speakers"][0],
                           "signed_gap_seconds": 0.0})
    return events


def timing_summary(timeline, events):
    duration = sum(s["end"] - s["start"] for s in timeline)
    exclusive = sum(s["end"] - s["start"] for s in timeline if len(s["speakers"]) == 1)
    speech = sum(s["end"] - s["start"] for s in timeline if s["speakers"])
    overlaps = [e for e in events if e["event"] == "overlap"]
    silences = [e for e in events if e["event"] == "no_detected_speech" and e["internal"]]
    overlap_seconds = sum(e["duration_seconds"] for e in overlaps)
    call = {"analyzable_seconds": duration, "speech_union_seconds": speech,
            "exclusive_speech_seconds": exclusive, "overlap_seconds": overlap_seconds,
            "overlap_fraction_of_speech_union": overlap_seconds / speech if speech else None,
            "internal_no_speech_seconds": sum(e["duration_seconds"] for e in silences),
            "internal_no_speech_count": len(silences),
            "longest_internal_no_speech_seconds": max((e["duration_seconds"] for e in silences), default=None),
            "boundary_no_speech_seconds": sum(e["duration_seconds"] for e in events
                                              if e["event"] == "no_detected_speech" and not e["internal"]),
            "floor_transfer_count": sum(e["event"] == "floor_transfer" for e in events),
            **{f"internal_no_speech_count_gt_{n}s": sum(e["duration_seconds"] > n for e in silences) for n in [1, 2, 3, 5]}}
    speakers = []
    for speaker in sorted({s for row in timeline for s in row["speakers"]}):
        spans = [s for s in timeline if s["speakers"] == [speaker]]
        seconds = sum(s["end"] - s["start"] for s in spans)
        incoming = [e["signed_gap_seconds"] for e in events if e["event"] == "floor_transfer" and e["to_speaker"] == speaker]
        speakers.append({"speaker": speaker, "exclusive_speech_seconds": seconds,
                         "exclusive_share_of_all_exclusive_speech": seconds / exclusive if exclusive else None,
                         "exclusive_bout_count": len(spans),
                         "overlap_onset_count": sum(e.get("onset_speaker") == speaker for e in overlaps),
                         "incoming_floor_transfer_count": len(incoming),
                         **stats(incoming, "incoming_signed_gap_seconds"),
                         **stats([s["end"] - s["start"] for s in spans], "exclusive_bout_seconds")})
    return call, speakers


def pitch_dynamics(frequencies, step):
    """Smooth within voiced islands only; exclude octave-sized adjacent jumps."""
    voiced = np.isfinite(frequencies) & (frequencies > 0)
    semitones = np.full(len(frequencies), np.nan)
    semitones[voiced] = 12 * np.log2(frequencies[voiced] / 100)
    smooth = np.full(len(frequencies), np.nan)
    derivative = np.full(len(frequencies), np.nan)
    indexes = np.flatnonzero(voiced)
    chunks = np.split(indexes, np.flatnonzero(np.diff(indexes) != 1) + 1) if len(indexes) else []
    jump_count = 0
    for chunk in chunks:
        if not len(chunk):
            continue
        # Avoid smoothing across likely octave-tracking jumps as well as gaps.
        jumps = np.flatnonzero(np.abs(np.diff(semitones[chunk])) > 6) + 1
        jump_count += len(jumps)
        for island in np.split(chunk, jumps):
            smooth[island] = median_filter(semitones[island], size=5, mode="nearest")
            if len(island) >= 2:
                derivative[island[1:]] = np.diff(smooth[island]) / step
    return smooth, derivative, jump_count


def acoustic_frames(audio, sample_rate, span, margin=0.04, floor=75, ceiling=500):
    """Analyze one uninterrupted single-speaker interval with boundary trimming."""
    import parselmouth
    first = math.ceil((span["start"] + margin) * sample_rate)
    last = math.floor((span["end"] - margin) * sample_rate)
    if last - first < 0.25 * sample_rate:
        return [], {"status": "too_short_after_margin", "eligible_seconds": max(0, (last - first) / sample_rate)}
    signal = np.asarray(audio[first:last], dtype=np.float64)
    sound = parselmouth.Sound(signal, sampling_frequency=sample_rate)
    pitch = sound.to_pitch_ac(time_step=0.01, pitch_floor=floor, pitch_ceiling=ceiling)
    f0 = pitch.selected_array["frequency"]
    smooth, slopes, jumps = pitch_dynamics(f0, 0.01)
    harmonicity = sound.to_harmonicity_cc(time_step=0.01, minimum_pitch=floor)
    hnr = harmonicity.values[0].copy()
    hnr[hnr <= -100] = np.nan
    h = np.interp(pitch.xs(), harmonicity.xs(), hnr, left=np.nan, right=np.nan)
    frames = []
    half = round(sample_rate * 0.015)
    for i, t in enumerate(pitch.xs()):
        center = round(t * sample_rate)
        section = signal[max(0, center - half):min(len(signal), center + half)]
        level = 20 * np.log10(max(np.sqrt(np.mean(section * section)), 1e-10))
        frames.append({"interval_id": span["interval_id"], "part": span["part"],
                       "speaker": span["speakers"][0], "time_seconds": first / sample_rate + t,
                       "f0_hz": number(f0[i]) if f0[i] > 0 else None,
                       "f0_smoothed_semitones_re_100hz": number(smooth[i]),
                       "f0_slope_semitones_per_second": number(slopes[i]),
                       "hnr_db": number(h[i]) if f0[i] > 0 else None, "rms_dbfs": number(level)})
    voiced = f0[f0 > 0]
    return frames, {"status": "extracted", "eligible_seconds": (last - first) / sample_rate,
                    "analysis_start": first / sample_rate, "analysis_end": last / sample_rate,
                    "frame_count": len(frames), "voiced_frame_count": len(voiced),
                    "voiced_seconds": len(voiced) * 0.01, "excluded_pitch_jump_count": jumps,
                    "pitch_boundary_frame_fraction": float(np.mean((voiced < floor * 1.05) | (voiced > ceiling * .95))) if len(voiced) else None}


def summarize_frames(frames):
    pitch = [r["f0_hz"] for r in frames if r["f0_hz"] is not None]
    semitones = 12 * np.log2(np.asarray(pitch) / 100) if pitch else []
    slopes = [r["f0_slope_semitones_per_second"] for r in frames if r["f0_slope_semitones_per_second"] is not None]
    return {"frame_count": len(frames), "voiced_frame_count": len(pitch),
            "voiced_seconds": len(pitch) * .01,
            "voiced_frame_fraction": len(pitch) / len(frames) if frames else None,
            **stats(pitch, "f0_hz"), **stats(semitones, "f0_semitones"),
            **stats([r["rms_dbfs"] for r in frames], "rms_dbfs"),
            **stats([r["hnr_db"] for r in frames], "hnr_db"),
            "pitch_mean_rising_slope_st_per_s": number(np.mean([s for s in slopes if s > 0])) if any(s > 0 for s in slopes) else None,
            "pitch_mean_falling_slope_st_per_s": number(np.mean([s for s in slopes if s < 0])) if any(s < 0 for s in slopes) else None}


def supported_words(words, speaker, start, end):
    """Only words fully inside the measured interval contribute to its rate."""
    return [w for w in words if w["unit"] == "word"
            and w["nemotron_assignment"]["speaker"] == speaker
            and start <= w["start"] < w["end"] <= end]


def egemaps_category(name, source_sample_rate):
    """Flags for interpretation; raw standard features are preserved separately."""
    if source_sample_rate < 10000 and any(key in name.lower() for key in
                                         ["alpha", "hammarberg", "mfcc", "spectral", "f1", "f2", "f3", "h1-a3", "h1-h2", "slopev"]):
        return "bandwidth_sensitive_exploratory"
    if any(key in name.lower() for key in ["jitter", "shimmer", "hnr", "logrel"]):
        return "voice_quality_exploratory"
    if any(key in name.lower() for key in ["segment", "peakspersec"]):
        return "voicing_or_energy_structure_not_conversation_timing"
    return "acoustic_descriptor_not_qa_score"


def native_diagnostics(log):
    """Retain native warnings, which Python's warnings module cannot catch.

    The smoE buffer warning also occurs in the upstream documented example.
    This categorization is not proof of feature accuracy. Other warnings/errors
    disqualify a segment from the exploratory aggregation.
    """
    warnings = [line.strip() for line in log.splitlines() if "(WRN)" in line]
    errors = [line.strip() for line in log.splitlines() if "(ERR)" in line or "(FATAL)" in line]
    documented = [line for line in warnings if "destination levels are full" in line and "egemapsv02_smoE." in line]
    return {"native_warnings": warnings, "native_errors": errors,
            "native_warning_status": "error" if errors else
            "unreviewed_warning" if len(documented) != len(warnings) else
            "buffer_warning_also_present_in_upstream_example" if warnings else "none",
            "native_diagnostics_allow_exploratory_summary": not errors and len(documented) == len(warnings)}


def summarize_egemaps(rows, feature_names, speakers):
    """Median of valid segment functionals; not a whole-call eGeMAPS extraction."""
    output = []
    for speaker in speakers:
        selected = [r for r in rows if r["speaker"] == speaker and r["eligible_for_summary"]]
        row = {"speaker": speaker, "eligible_segment_count": len(selected),
               "aggregation": "unweighted_median_of_eligible_continuous_segment_functionals"}
        for name in feature_names:
            values = [r[name] for r in selected if r[name] is not None]
            row["segment_median__" + name] = number(np.median(values)) if values else None
            row["valid_segments__" + name] = len(values)
        output.append(row)
    return output
