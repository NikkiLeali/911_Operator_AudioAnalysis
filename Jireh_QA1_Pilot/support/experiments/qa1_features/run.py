"""Run research-based acoustic/timing extraction on hash-verified QA1 only."""

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import html
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import warnings

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
sys.path.insert(0, str(PROJECT / "src"))
os.environ.setdefault("MPLCONFIGDIR", str(HERE / ".cache/matplotlib"))

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from acoustic_pilot import (acoustic_frames, assign_words, complete_timeline,
                            conversation_events, egemaps_category, native_diagnostics, number,
                            summarize_egemaps, summarize_frames, supported_words,
                            timing_summary)

QA1_SHA256 = "fe3d7e4347baefb33b0a3b98a371b975904d1d24d54f7629351c86fab05a30fd"
CONFIG = {"call_id": "1", "boundary_margin_seconds": 0.04, "pitch_floor_hz": 75,
          "pitch_ceiling_hz": 500, "praat_time_step_seconds": 0.01,
          "pitch_smoothing": "5-frame median within voiced islands; split jumps >6 semitones",
          "word_minimum_coverage": 0.8, "minimum_basic_interval_seconds": 0.25,
          "egemaps_minimum_interval_seconds": 1.0, "egemaps_minimum_praat_voiced_seconds": 0.2,
          "egemaps_feature_set": "eGeMAPSv02", "egemaps_sample_rate": 16000,
          "egemaps_aggregation": "unweighted_median_of_eligible_continuous_segment_functionals",
          "internal_gap_thresholds_seconds": [1, 2, 3, 5], "qa_prediction": False}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def table(path, rows):
    if not rows:
        Path(path).write_text("")
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v) if isinstance(v, (dict, list)) else v for k, v in row.items()})


def load_inputs():
    paths = {"audio": PROJECT / "data/01_prepared_audio/1_AUDIO.flac",
             "words": PROJECT / "data/07_diarization_fix/call_1/acoustic_alignment/1_ALIGNED.json",
             "baseline": PROJECT / "data/07_diarization_fix/call_1/calls/1.json",
             "diarization": PROJECT / "data/08_remote_qa1/outputs/nemotron/diarization.json",
             "model_summary": PROJECT / "data/08_remote_qa1/outputs/nemotron/summary.json",
             "comparison": PROJECT / "data/08_remote_qa1/comparison.json",
             "reference": PROJECT / "data/07_diarization_fix/call_1/validation_reference.json",
             "qa": PROJECT / "data/05_preprocessing/qa_calls.csv"}
    hashes = {str(p.relative_to(PROJECT)): digest(p) for p in paths.values()}
    if hashes[str(paths["audio"].relative_to(PROJECT))] != QA1_SHA256:
        raise ValueError("Only the confirmed QA1 recording is accepted")
    data = {key: read(path) for key, path in paths.items() if key not in ["audio", "qa"]}
    for key, d in data.items():
        if d.get("call_id") != "1" or d.get("audio_sha256") != QA1_SHA256:
            raise ValueError(f"Mismatched source identity: {key}")
    return paths, data, hashes


def plot_report(output, timeline, frames, roles, duration):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"0": "#176d9c", "1": "#c46c29"}
    fig, axes = plt.subplots(3, 1, figsize=(13, 7), sharex=True,
                             gridspec_kw={"height_ratios": [1, 2, 2]}, constrained_layout=True)
    for row in timeline:
        for speaker in row["speakers"]:
            axes[0].broken_barh([(row["start"], row["end"] - row["start"])],
                                (int(speaker) - .28, .56), facecolors=colors[speaker], alpha=.8)
        if len(row["speakers"]) > 1:
            for ax in axes:
                ax.axvspan(row["start"], row["end"], color="#b9517c", alpha=.10)
    axes[0].set_yticks([0, 1], [roles["0"].replace("_", " "), roles["1"].replace("_", " ")])
    for speaker in roles:
        group = [r for r in frames if r["speaker"] == speaker]
        axes[1].scatter([r["time_seconds"] for r in group], [r["f0_hz"] if r["f0_hz"] is not None else np.nan for r in group],
                        s=3, color=colors[speaker], alpha=.6, label=roles[speaker].replace("_", " "))
        # Draw each continuous interval independently; never connect file cuts/turns.
        for iid in sorted({r["interval_id"] for r in group}):
            segment = [r for r in group if r["interval_id"] == iid]
            axes[2].plot([r["time_seconds"] for r in segment], [r["rms_dbfs"] for r in segment],
                         color=colors[speaker], lw=.7, alpha=.8)
    axes[0].set_title("QA1 · automatic speaker timeline and acoustic measurements", loc="left", fontsize=15)
    axes[1].set_ylabel("Pitch (Hz)")
    axes[1].set_ylim(60, 510)
    axes[1].legend(loc="upper right", markerscale=3)
    axes[2].set_ylabel("Relative level (dBFS)")
    axes[2].set_xlabel("Original recording time (seconds)")
    axes[2].set_xlim(0, duration)
    for ax in axes:
        ax.grid(axis="x", alpha=.16)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(output / "qa1_timeline.png", dpi=170)
    fig.savefig(output / "qa1_timeline.svg")
    plt.close(fig)


def report(output, summary, speakers, intervals, words, events):
    def fmt(v):
        return "—" if v is None else f"{v:.2f}" if isinstance(v, (int, float)) else html.escape(str(v))
    def button(start, end):
        return f'<button data-start="{max(0, start):.3f}" data-end="{min(summary["duration_seconds"], end):.3f}">Listen {start:.2f}–{end:.2f}s</button>'
    measurements = [("Exclusive speech (s)", "exclusive_speech_seconds"),
                    ("Usable voiced audio (s)", "voiced_seconds"),
                    ("Median pitch (Hz)", "f0_hz_median"),
                    ("Pitch SD (semitones)", "f0_semitones_sd"),
                    ("Median recorded level (dBFS)", "rms_dbfs_median"),
                    ("Recorded level IQR (dB)", "rms_dbfs_iqr"),
                    ("Median HNR (dB; exploratory)", "hnr_db_median"),
                    ("Retained ASR words / eligible minute", "retained_asr_words_per_minute"),
                    ("Median incoming signed gap (s)", "incoming_signed_gap_seconds_median")]
    header = "".join(f'<th>{html.escape(s["role"].replace("_", " "))}<br>speaker {s["speaker"]}</th>' for s in speakers)
    feature_rows = "".join(f'<tr><td>{label}</td>{"".join(f"<td>{fmt(s.get(key))}</td>" for s in speakers)}</tr>' for label, key in measurements)
    interval_rows = []
    for item in intervals:
        text = " ".join(w["text"] for w in words if w["nemotron_assignment"]["speaker"] == item["speaker"]
                        and item["start"] <= (w["start"] + w["end"]) / 2 < item["end"])
        interval_rows.append(f'<tr><td>{button(item["start"], item["end"])}</td><td>{html.escape(item["role"].replace("_", " "))}</td>'
                             f'<td>{html.escape(text)}</td><td>{fmt(item.get("f0_hz_median"))}</td><td>{fmt(item.get("rms_dbfs_median"))}</td>'
                             f'<td>{html.escape(item["basic_status"])}</td></tr>')
    event_rows = []
    for event in events:
        if event["event"] == "floor_transfer":
            continue
        details = event.get("category", "")
        if event["event"] == "overlap":
            details = "onset speaker: " + str(event.get("onset_speaker")) + "; function unreviewed"
        event_rows.append(f'<tr><td>{button(max(0, event["start"]-2), event["end"]+2)}</td><td>{html.escape(event["event"].replace("_", " "))}</td>'
                          f'<td>{event["start"]:.2f}–{event["end"]:.2f}</td><td>{event["duration_seconds"]:.2f}</td><td>{html.escape(details)}</td></tr>')
    unresolved = [w for w in words if w["nemotron_assignment"]["speaker"] is None]
    unresolved_rows = "".join(f'<tr><td>{button(max(0,w["start"]-1),w["end"]+1)}</td><td>{html.escape(w["text"])}</td><td>{html.escape(w["nemotron_assignment"]["status"])}</td></tr>' for w in unresolved)
    counts = summary["alignment_counts"]
    timings = summary["conversation"]
    page = f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>QA1 acoustic and interaction pilot</title><style>
body{{font:16px/1.55 system-ui;max-width:1200px;margin:auto;padding:24px;color:#172436;background:#f7f9fb}}
h1{{font-size:28px}}table{{border-collapse:collapse;width:100%;background:white}}th,td{{padding:9px;text-align:left;border-bottom:1px solid #d9e0e7;vertical-align:top}}
button{{cursor:pointer;white-space:nowrap;border:1px solid #b5c4cf;background:#edf4f8;border-radius:5px;padding:6px}}details{{margin:22px 0}}summary{{font-weight:650;cursor:pointer}}
img,audio{{width:100%}}.note{{background:#fff0c5;padding:14px;border-radius:7px}}.player{{position:sticky;top:0;background:#f7f9fb;padding:10px 0;z-index:2}}.scroll{{overflow:auto}}a{{color:#176d9c}}</style>
<h1>QA1 · acoustic and interaction pilot</h1>
<p>{summary["duration_seconds"]:.3f} seconds · saved Nemotron speaker intervals · Praat and eGeMAPSv02 · no model training.</p>
<p class="note">Provisional measurements, not QA scores. Operator/caller roles use the earlier question anchors and have not been validated over the full call.
QA1's original 8 kHz recording limits spectral/formant interpretation; resampling does not add information. This local report includes identifiable transcript content.</p>
<div class="player"><audio id="audio" controls src="audio_review.wav"></audio><button data-start="33" data-end="50">Listen to the previously reviewed exchange</button></div>
<img src="qa1_timeline.png" alt="QA1 speaker activity, pitch and relative level versus original call time">
<p>Shaded areas mark predicted simultaneous speech. Pitch and level use uninterrupted single-speaker intervals with 40 ms removed at each boundary. Lines do not cross gaps.</p>
<h2>Speaker measurements</h2><div class="scroll"><table><tr><th>Measurement</th>{header}</tr>{feature_rows}</table></div>
<p>Word rate counts only retained, acoustically assigned ASR words fully inside eligible intervals. Boundary exclusions and recognition errors can reduce the count. HNR is a recording-dependent descriptor, not an assessment of the speaker.</p>
<h2>Coverage and conversation timing</h2>
<p>{counts.get("assigned",0)} of {summary["original_word_count"]} original words received an acoustic speaker assignment; {len(unresolved)} remain unresolved.
All original word fields are preserved. There are {timings["internal_no_speech_count"]} internal speech-free intervals, totalling {timings["internal_no_speech_seconds"]:.2f} seconds;
the longest is {fmt(timings["longest_internal_no_speech_seconds"])} seconds. Predicted overlap totals {timings["overlap_seconds"]:.2f} seconds.</p>
<p>A gap is not necessarily inappropriate dead air, and overlap is not necessarily an interruption. Explanations for holds and other language behaviors have not been classified.</p>
<p>openSMILE returned 88 values for each of {summary["egemaps_extracted_intervals"]} eligible-length intervals; {summary["egemaps_summary_intervals"]} met the voiced-duration and finite-output checks for aggregation.
The speaker table in <a href="egemaps_speaker_medians.csv">egemaps_speaker_medians.csv</a> contains medians of segment functionals, not whole-call functionals.
See <a href="feature_catalog.json">feature definitions and interpretation flags</a>.</p>
<p>{summary["egemaps_intervals_with_native_warnings"]} intervals logged an openSMILE native warning. Each interval's log and warning classification is retained.
The documented buffer warning also appears in the tool's official example; affected vectors remain exploratory, with no claim of measurement validation. The Praat measurements are extracted separately.</p>
<details><summary>Continuous speaker intervals and original transcript excerpts</summary><p>Text is drawn from the preserved ASR words assigned by overlap with the audio timeline; it is not manually corrected.</p>
<div class="scroll"><table><tr><th>Audio</th><th>Role hypothesis</th><th>ASR text</th><th>Pitch median Hz</th><th>Level median dBFS</th><th>Status</th></tr>{"".join(interval_rows)}</table></div></details>
<details><summary>Speech-free intervals and overlap · listen with surrounding context</summary><div class="scroll"><table><tr><th>Audio</th><th>Event</th><th>Event seconds</th><th>Duration s</th><th>Interpretation</th></tr>{"".join(event_rows)}</table></div></details>
<details><summary>Unresolved word assignments ({len(unresolved)})</summary><table><tr><th>Audio</th><th>Original word</th><th>Reason</th></tr>{unresolved_rows}</table></details>
<p>Downloads: <a href="speaker_features.csv">speaker features</a> · <a href="interval_features.csv">interval features</a> · <a href="timeline_events.csv">timing events</a> · <a href="egemaps_intervals.csv">88 acoustic features per interval</a> · <a href="alignment_nemotron.json">preserved words and new assignments</a> · <a href="summary.json">summary and provenance</a> · <a href="qa1_timeline.svg">exportable SVG figure</a>.</p>
<script>const p=document.getElementById('audio');let stop=null;document.querySelectorAll('button[data-start]').forEach(b=>b.addEventListener('click',()=>{{p.currentTime=Number(b.dataset.start);stop=Number(b.dataset.end);p.play()}}));p.addEventListener('timeupdate',()=>{{if(stop!==null&&p.currentTime>=stop){{p.pause();stop=null}}}});</script></html>'''
    (output / "index.html").write_text(page)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name", default="run_001", help="New output folder within data/09_qa1_features")
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", args.run_name):
        parser.error("run-name must be a simple folder name")
    if Path(sys.prefix).resolve() != (HERE / ".venv").resolve():
        raise RuntimeError("Run with experiments/qa1_features/.venv/bin/python")
    paths, data, hashes = load_inputs()
    output = PROJECT / "data/09_qa1_features" / args.run_name
    output.mkdir(parents=True, exist_ok=False)
    (output / "source").mkdir()
    (output / "opensmile_logs").mkdir()
    for p in [Path(__file__), PROJECT / "src/acoustic_pilot.py", HERE / "requirements.txt"]:
        shutil.copy2(p, output / "source" / p.name)
    (output / "requirements.lock.txt").write_text(subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True))
    source, native_rate = sf.read(paths["audio"], dtype="float64", always_2d=True)
    audio = source.mean(axis=1)
    duration = len(audio) / native_rate
    parts = data["baseline"]["parts"]
    segments = data["diarization"]["segments"]
    if sorted({s["speaker"] for s in segments}) != ["0", "1"]:
        raise ValueError("Unexpected QA1 speaker identities")
    role_evidence = next(x["role_evidence"] for x in data["comparison"]["models"] if x["model"] == "nemotron")
    operator = role_evidence["operator"]
    if operator not in [None, "0", "1"]:
        raise ValueError("Invalid saved operator role hypothesis")
    roles = {s: "operator_candidate" if s == operator else "caller_candidate" if operator is not None else "unresolved" for s in ["0", "1"]}
    timeline = complete_timeline(segments, parts, duration)
    words = assign_words(data["words"]["segments"], timeline, CONFIG["word_minimum_coverage"])
    assert all(all(new[k] == v for k, v in old.items()) for old, new in zip(data["words"]["segments"], words))
    events = conversation_events(timeline)
    conversation, speaker_timing = timing_summary(timeline, events)
    import opensmile
    smile = opensmile.Smile(feature_set=opensmile.FeatureSet.eGeMAPSv02,
                            feature_level=opensmile.FeatureLevel.Functionals,
                            num_workers=1, logfile=str(output / "opensmile.log"), loglevel=2)
    names = smile.feature_names
    if len(names) != 88:
        raise RuntimeError("Unexpected eGeMAPSv02 feature count")
    common = __import__("math").gcd(native_rate, 16000)
    resampled = resample_poly(audio, 16000 // common, native_rate // common).astype(np.float32)
    intervals, frames, standard = [], [], []
    for span in timeline:
        if len(span["speakers"]) != 1:
            continue
        speaker = span["speakers"][0]
        measured, quality = acoustic_frames(audio, native_rate, span, CONFIG["boundary_margin_seconds"],
                                            CONFIG["pitch_floor_hz"], CONFIG["pitch_ceiling_hz"])
        frames.extend({"call_id": "1", "role": roles[speaker], **frame} for frame in measured)
        row = {"call_id": "1", "interval_id": span["interval_id"], "part": span["part"],
               "speaker": speaker, "role": roles[speaker], "start": span["start"], "end": span["end"],
               "basic_status": quality["status"], **quality, **summarize_frames(measured)}
        counted = supported_words(words, speaker, quality.get("analysis_start", span["start"]), quality.get("analysis_end", span["start"]))
        row["retained_asr_word_count"] = len(counted)
        row["unflagged_word_count_probability_ge_0_5"] = sum(not w.get("asr_flagged") and w.get("probability", 0) >= .5 for w in counted)
        row["retained_asr_words_per_minute"] = len(counted) * 60 / quality["eligible_seconds"] if measured else None
        row["egemaps_status"] = "too_short_after_margin"
        if quality["status"] == "extracted" and quality["eligible_seconds"] >= CONFIG["egemaps_minimum_interval_seconds"]:
            start, end = quality["analysis_start"], quality["analysis_end"]
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                result = smile.process_signal(resampled[round(start * 16000):round(end * 16000)], 16000)
            native_log = (output / "opensmile.log").read_text()
            (output / "opensmile_logs" / f'interval_{span["interval_id"]}.log').write_text(native_log)
            diagnostics = native_diagnostics(native_log)
            if len(result) != 1:
                raise RuntimeError("Expected one eGeMAPS row per interval")
            feature_values = {name: number(result.iloc[0][name]) for name in names}
            valid = (quality["voiced_seconds"] >= CONFIG["egemaps_minimum_praat_voiced_seconds"]
                     and all(v is not None for v in feature_values.values()) and not caught
                     and diagnostics["native_diagnostics_allow_exploratory_summary"])
            standard.append({"call_id": "1", "interval_id": span["interval_id"], "speaker": speaker,
                             "role": roles[speaker], "part": span["part"], "start": start, "end": end,
                             "eligible_for_summary": valid, "praat_voiced_seconds": quality["voiced_seconds"],
                             "source_sample_rate": native_rate, "analysis_sample_rate": 16000,
                             "warnings": [str(w.message) for w in caught], **diagnostics, **feature_values})
            row["egemaps_status"] = "extracted" if valid else "extracted_but_failed_summary_quality_check"
            row["egemaps_native_warning_status"] = diagnostics["native_warning_status"]
        intervals.append(row)
    speakers = []
    sensitivity = []
    for timing in speaker_timing:
        speaker = timing["speaker"]
        group = [f for f in frames if f["speaker"] == speaker]
        selected = [r for r in intervals if r["speaker"] == speaker and r["basic_status"] == "extracted"]
        eligible_seconds = sum(r["eligible_seconds"] for r in selected)
        retained_count = sum(r["retained_asr_word_count"] for r in selected)
        record = {"call_id": "1", "role": roles[speaker], "role_validated": False, **timing,
                  "eligible_acoustic_seconds": eligible_seconds, "retained_asr_word_count": retained_count,
                  "retained_asr_words_per_minute": retained_count * 60 / eligible_seconds if eligible_seconds else None,
                  **summarize_frames(group)}
        for phase, left, right in [("first_third", 0, duration / 3), ("last_third", 2 * duration / 3, duration)]:
            phase_frames = [f for f in group if left <= f["time_seconds"] < right]
            phase_stats = summarize_frames(phase_frames)
            record[phase + "_voiced_seconds"] = phase_stats["voiced_seconds"]
            for name in ["f0_hz_median", "rms_dbfs_median"]:
                record[phase + "_" + name] = phase_stats[name] if phase_stats["voiced_seconds"] >= 2 else None
        span_for = {r["interval_id"]: r for r in timeline}
        interior = [f for f in group if span_for[f["interval_id"]]["start"] + .08 <= f["time_seconds"] <= span_for[f["interval_id"]]["end"] - .08]
        alternative = summarize_frames(interior)
        sensitivity.append({"speaker": speaker, "comparison": "pool primary frames with 80ms rather than 40ms boundary exclusion; not re-tracking",
                            "primary_pitch_median_hz": record["f0_hz_median"], "interior_pitch_median_hz": alternative["f0_hz_median"],
                            "primary_level_median_dbfs": record["rms_dbfs_median"], "interior_level_median_dbfs": alternative["rms_dbfs_median"]})
        speakers.append(record)
    # QA is joined after extraction; never supplied to feature/role functions.
    with paths["qa"].open() as f:
        qa = next(r for r in csv.DictReader(f) if r["call_id"] == "1")
    checks = []
    for utterance in data["reference"]["utterances"]:
        for ref in utterance["words"]:
            matches = [w for w in words if abs(w["start"] - ref["start"]) < 1e-6 and abs(w["end"] - ref["end"]) < 1e-6]
            predicted = matches[0]["nemotron_assignment"]["speaker"] if len(matches) == 1 else None
            checks.append({"start": ref["start"], "end": ref["end"], "expected_role": utterance["role"],
                           "assigned_speaker": predicted, "assigned_role": roles.get(predicted),
                           "matches": roles.get(predicted) == utterance["role"] + "_candidate"})
    unchanged = all(digest(PROJECT / p) == h for p, h in hashes.items())
    if not unchanged:
        raise RuntimeError("An input changed during analysis")
    summary = {"call_id": "1", "audio_sha256": QA1_SHA256, "duration_seconds": duration,
               "native_sample_rate": native_rate, "source_channels": source.shape[1], "downmix": "arithmetic mean; no gain normalization",
               "completed_at_utc": datetime.now(timezone.utc).isoformat(), "config": CONFIG,
               "speaker_roles": roles, "role_evidence": role_evidence,
               "diarization_model": data["model_summary"]["model"], "original_word_count": len(words),
               "alignment_counts": dict(Counter(w["nemotron_assignment"]["status"] for w in words)),
               "original_word_fields_preserved": True, "source_files_unchanged": unchanged, "source_sha256": hashes,
               "code_sha256": {p.name: digest(p) for p in (output / "source").iterdir()},
               "conversation": conversation, "exclusive_interval_count": len(intervals),
               "basic_extracted_intervals": sum(r["basic_status"] == "extracted" for r in intervals),
               "egemaps_extracted_intervals": len(standard), "egemaps_summary_intervals": sum(r["eligible_for_summary"] for r in standard),
               "egemaps_intervals_with_native_warnings": sum(bool(r["native_warnings"]) for r in standard),
               "egemaps_native_diagnostic_counts": dict(Counter(r["native_warning_status"] for r in standard)),
               "egemaps_features_per_interval": len(names), "known_reply_checks": checks,
               "boundary_sensitivity": sensitivity, "qa_labels": {f"qa_4_{i}": qa[f"qa_4_{i}"] for i in range(1, 8)},
               "full_call_accuracy_evaluated": False, "qa_predictions_generated": False,
               "limitations": ["Single development call; operator/caller roles and full timeline unvalidated.",
                               "8 kHz source; 16 kHz resampling does not restore frequency information.",
                               "Many spectral, formant, MFCC and perturbation measures are exploratory on telephone audio.",
                               "No detected speech does not establish inappropriate dead air or an unexplained hold.",
                               "Overlap does not establish an interruption; only unambiguous floor transfers get signed gaps.",
                               "ASR words and their timing are automatic; short/boundary/uncertain words may be excluded from rates.",
                               "eGeMAPS aggregation is a median across eligible intervals, not whole-call functionals."]}
    save(output / "summary.json", summary)
    save(output / "timeline.json", {"call_id": "1", "audio_sha256": QA1_SHA256, "parts": parts, "intervals": timeline, "events": events})
    save(output / "alignment_nemotron.json", {**data["words"], "segments": words,
                                              "nemotron_alignment_counts": summary["alignment_counts"],
                                              "added_assignment_method": "exclusive Nemotron coverage >=0.8; any overlap or competing speaker abstains"})
    save(output / "qa_labels.json", {"call_id": "1", "scope": "original call-level operator QA; not caller ratings", "source_row": qa})
    table(output / "speaker_features.csv", speakers)
    table(output / "operator_candidate_features.csv", [{**s, **summary["qa_labels"]} for s in speakers if s["role"] == "operator_candidate"])
    table(output / "interval_features.csv", intervals)
    table(output / "frames.csv", frames)
    table(output / "timeline_events.csv", [{"call_id": "1", **e} for e in events])
    table(output / "egemaps_intervals.csv", standard)
    table(output / "egemaps_speaker_medians.csv", [{"call_id": "1", "role": roles[r["speaker"]], **r}
                                                  for r in summarize_egemaps(standard, names, list(roles))])
    save(output / "feature_catalog.json", {"config": CONFIG,
         "custom": {"f0_hz": "Praat autocorrelation on continuous exclusive intervals, pooled voiced frames; Hz",
                    "f0_semitones": "12*log2(f0/100 Hz); pooled voiced-frame dispersion in semitones",
                    "rms_dbfs": "20*log10(RMS) on 30ms windows; digital recording level, not calibrated loudness",
                    "hnr_db": "Praat cross-correlation harmonicity on voiced frames; exploratory dB",
                    "retained_asr_words_per_minute": "60*fully-contained assigned ASR words/sum of eligible interval seconds; exclusions can lower estimate",
                    "incoming_signed_gap_seconds": "next speaker onset minus previous speaker offset for unambiguous floor transfers; negative is overlap",
                    "exclusive_bout": "contiguous single-speaker audio interval; not a semantic conversational turn",
                    "no_detected_speech": "complement of diarization activity; internal and recording-boundary gaps separate"},
         "standard": [{"name": name, "interpretation": egemaps_category(name, native_rate)} for name in names],
         "sources": ["https://doi.org/10.1016/j.jvoice.2026.09.067", "https://doi.org/10.1109/TAFFC.2015.2457417",
                     "https://audeering.github.io/opensmile-python/usage.html", "https://www.pnas.org/doi/10.1073/pnas.2116915119"]})
    sf.write(output / "audio_review.wav", audio, native_rate, subtype="PCM_16")
    plot_report(output, timeline, frames, roles, duration)
    report(output, summary, speakers, intervals, words, events)
    print(json.dumps({"report": str(output / "index.html"), "call_id": "1", "speaker_roles": roles,
                      "alignment_counts": summary["alignment_counts"], "egemaps_intervals": len(standard),
                      "inputs_unchanged": unchanged, "qa_predictions": False}))


if __name__ == "__main__":
    main()
