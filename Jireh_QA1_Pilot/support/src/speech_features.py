"""Exploratory measurements, with automatic speaker roles kept as hypotheses."""

import math
import re
from collections import defaultdict

import numpy as np


def partition_speech(segments, parts):
    """Partition the timeline without assigning overlapping voices to one speaker."""
    rows = []
    for part in parts:
        clipped = [{**s, "start": max(s["start"], part["start"]),
                    "end": min(s["end"], part["end"])} for s in segments
                   if s["end"] > part["start"] and s["start"] < part["end"]]
        edges = sorted({t for s in clipped for t in (s["start"], s["end"])})
        for start, end in zip(edges, edges[1:]):
            speakers = sorted({s["speaker"] for s in clipped
                               if s["start"] < end and s["end"] > start})
            if not speakers:
                continue
            if (rows and rows[-1]["part"] == part["part"]
                    and rows[-1]["speakers"] == speakers and rows[-1]["end"] == start):
                rows[-1]["end"] = end
            else:
                rows.append({"start": start, "end": end, "speakers": speakers, "part": part["part"]})
    return rows


def response_gaps(timeline):
    """Positive speech-free gaps between distinct speakers, excluding file cuts.

    Overlapping speech is never counted as a silent gap. These gaps are not a
    complete response-latency distribution (which would include interruptions).
    """
    gaps = []
    for before, after in zip(timeline, timeline[1:]):
        if before["part"] != after["part"] or before["end"] >= after["start"]:
            continue
        if len(before["speakers"]) != 1 or len(after["speakers"]) != 1:
            continue
        if before["speakers"] == after["speakers"]:
            continue
        gaps.append({"start": before["end"], "end": after["start"],
                     "seconds": after["start"] - before["end"],
                     "from_speaker": before["speakers"][0],
                     "to_speaker": after["speakers"][0], "part": after["part"]})
    return gaps


# A role hypothesis needs multiple different cues. Scores are rule counts, not
# probabilities. QA answers are deliberately never used to infer speaker roles.
ROLE_PATTERNS = {
    "service_opening": r"\b(?:nine one one|9[- ]1[- ]1|911|police department|sheriff.s (?:office|department)|emergency communications)\b",
    "request_location": r"\b(?:what(?:'s| is) (?:the |your )?(?:address|location)|where (?:are you|is (?:the|your) emergency))\b",
    "request_callback": r"\b(?:what(?:'s| is) (?:a |the |your )?(?:good )?(?:phone|telephone|callback|call back) number|number (?:you.re|you are) calling from)\b",
    "request_problem": r"\b(?:what(?:'s| is) (?:the |your )?(?:emergency|problem)|how can i help you|tell me (?:exactly )?what happened)\b",
    "dispatch_action": r"\b(?:i(?:'ll| will|.m going to) (?:get|send|dispatch)|we(?:'ll| will|.re going to) (?:get|send|dispatch))\b.{0,45}\b(?:officer|deputy|ambulance|help|someone|police)\b",
}


def infer_operator(aligned_rows):
    # Build short contiguous utterances, avoiding text stitched across another
    # speaker, long gaps, file cuts, or unreliable ASR segments.
    groups = []
    previous_usable = False
    for row in aligned_rows:
        if row.get("speaker") is None or row.get("asr_flagged") or row.get("probability", 1) < 0.5:
            previous_usable = False
            continue
        if (previous_usable and groups and groups[-1]["speaker"] == row["speaker"]
                and groups[-1]["part"] == row.get("part", 1)
                and 0 <= row["start"] - groups[-1]["end"] < 1.5):
            groups[-1]["text"] += " " + row["text"]
            groups[-1]["end"] = row["end"]
        else:
            groups.append({"speaker": row["speaker"], "part": row.get("part", 1),
                           "start": row["start"], "end": row["end"], "text": row["text"]})
        previous_usable = True
    evidence = defaultdict(list)
    for group in groups:
        text = group["text"].lower()
        for rule, pattern in ROLE_PATTERNS.items():
            if re.search(pattern, text) and (rule != "service_opening" or group["start"] < 45):
                evidence[group["speaker"]].append({"rule": rule, "start": group["start"], "end": group["end"]})
    counts = {s: len({e["rule"] for e in entries}) for s, entries in evidence.items()}
    ranked = sorted(counts, key=lambda s: (-counts[s], s))
    candidate = ranked[0] if ranked else None
    # Multiple dispatchers / transfers may produce competing candidates.
    qualified = [s for s in ranked if counts[s] >= 2]
    unique = len(qualified) == 1
    return {"operator_candidate": candidate if unique else None,
            "status": "heuristic_candidate_unvalidated" if unique else "unknown_or_ambiguous",
            "validated": False, "rule_counts": counts, "evidence": dict(evidence),
            "method": "at least two distinct operator-language cues in one speaker; no competing qualified speaker"}


def finite(value):
    return float(value) if value is not None and math.isfinite(value) else None


def describe(values, prefix):
    x = np.asarray(values)
    x = x[np.isfinite(x)]
    return {f"{prefix}_{name}": finite(fn(x)) if x.size else None
            for name, fn in [("mean", np.mean), ("sd", np.std), ("p10", lambda v: np.percentile(v, 10)),
                             ("median", np.median), ("p90", lambda v: np.percentile(v, 90))]}


def frame_mask(times, spans, margin=0.025):
    keep = np.zeros(len(times), dtype=bool)
    for span in spans:
        keep |= (times >= span["start"] + margin) & (times <= span["end"] - margin)
    return keep


def extract_features(audio, sample_rate, timeline, aligned, roles, call_id):
    import parselmouth

    sound = parselmouth.Sound(audio, sampling_frequency=sample_rate)
    pitch = sound.to_pitch_ac(time_step=0.01, pitch_floor=75, pitch_ceiling=500)
    frequencies = pitch.selected_array["frequency"]
    harmonicity = sound.to_harmonicity_cc(time_step=0.01, minimum_pitch=75)
    hnr = harmonicity.values[0]
    # Original continuous audio, without concatenating speech segments. Frame
    # centers near a speaker boundary are excluded from acoustic summaries.
    hop, half = round(sample_rate * 0.01), round(sample_rate * 0.015)
    centers = np.arange(half, len(audio) - half, hop)
    squares = np.concatenate(([0.0], np.cumsum(np.square(audio, dtype=np.float64))))
    rms = np.sqrt((squares[centers + half] - squares[centers - half]) / (2 * half))
    levels = 20 * np.log10(np.maximum(rms, 1e-10))
    gaps = response_gaps(timeline)
    speakers = sorted({s for interval in timeline for s in interval["speakers"]})
    rows = []
    for speaker in speakers:
        spans = [x for x in timeline if x["speakers"] == [speaker]]
        seconds = sum(x["end"] - x["start"] for x in spans)
        words = [r for r in aligned if r.get("speaker") == speaker and r["unit"] == "word"]
        acoustic_words = [r for r in words if not r.get("context_conflict")]
        trusted = [w for w in words if not w.get("asr_flagged") and w.get("probability", 0) >= 0.5]
        pmask = frame_mask(pitch.xs(), spans, margin=0.04)
        voiced = frequencies[pmask & (frequencies > 0)]
        hmask = frame_mask(harmonicity.xs(), spans, margin=0.04)
        hvalues = hnr[hmask & (hnr > -100)]
        row = {"call_id": call_id, "speaker": speaker,
               "role": "operator_candidate" if roles["operator_candidate"] == speaker else "unresolved",
               "role_validated": False, "exclusive_speech_seconds": seconds,
               "exclusive_interval_count": len(spans), "assigned_word_count": len(words),
               "acoustically_supported_word_count": len(acoustic_words),
               "context_assigned_word_count": len(words) - len(acoustic_words),
               "unflagged_word_count_probability_ge_0_5": len(trusted),
               "asr_words_per_minute_exclusive_speech": len(acoustic_words) * 60 / seconds if seconds else None,
               "pitch_eligible_frame_count": int(pmask.sum()),
               "pitch_voiced_seconds": len(voiced) * 0.01,
               "pitch_voiced_fraction": len(voiced) / int(pmask.sum()) if pmask.any() else None,
               "f0_semitone_sd": finite(np.std(12 * np.log2(voiced / 100))) if len(voiced) else None,
               "incoming_positive_gap_count": sum(g["to_speaker"] == speaker for g in gaps),
               **describe(voiced, "f0_hz"), **describe(hvalues, "hnr_db"),
               **describe(levels[frame_mask(centers / sample_rate, spans)], "rms_dbfs"),
               **describe([g["seconds"] for g in gaps if g["to_speaker"] == speaker], "incoming_positive_gap_seconds")}
        flags = []
        if seconds < 10:
            flags.append("less_than_10_seconds_exclusive_speech")
        if len(voiced) < 200:
            flags.append("less_than_2_seconds_pitch")
        if not words:
            flags.append("no_assigned_asr_words")
        row["quality_flags"] = ";".join(flags)
        rows.append(row)
    return rows, gaps
