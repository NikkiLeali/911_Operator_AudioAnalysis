"""Read completed QA1 branches and produce a descriptive, audio-linked comparison."""
import argparse
import csv
import html
import itertools
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys

from run import PROJECT, HERE, SHA, digest, save, table
os.environ.setdefault("MPLCONFIGDIR", str(HERE / ".cache/matplotlib"))


def read(p):
    return json.loads(Path(p).read_text())


def rows(p):
    with Path(p).open() as f:
        return list(csv.DictReader(f))


def numeric(v):
    if v in [None, ""]:
        return None
    result = float(v)
    if not math.isfinite(result):
        raise ValueError("Non-finite feature")
    return result


def match_timeline(reference, candidate):
    """Match arbitrary speaker IDs by temporal intersection, not lexical clues.

Returns disagreement with another automatic timeline, NOT error vs ground truth.
"""
    a = sorted({s for r in reference for s in r["speakers"]})
    b = sorted({s for r in candidate for s in r["speakers"]})
    if len(a) != 2 or len(b) != 2:
        raise ValueError("QA1 comparison expects two speakers")
    intersections = {(x, y): sum(max(0, min(r["end"], c["end"]) - max(r["start"], c["start"]))
        for r in reference if x in r["speakers"] for c in candidate if y in c["speakers"])
        for x in a for y in b}
    choices = [(sum(intersections[(x, y)] for y, x in zip(b, perm)), dict(zip(b, perm)))
               for perm in itertools.permutations(a)]
    choices.sort(key=lambda x: x[0], reverse=True)
    mapping = choices[0][1]
    edges = sorted({t for r in reference + candidate for t in [r["start"], r["end"]]})
    disagreements = []
    for start, end in zip(edges, edges[1:]):
        mid = (start + end) / 2
        left = sorted({s for r in reference if r["start"] <= mid < r["end"] for s in r["speakers"]})
        right = sorted({mapping[s] for r in candidate if r["start"] <= mid < r["end"] for s in r["speakers"]})
        if left != right:
            if disagreements and disagreements[-1]["end"] == start and disagreements[-1]["baseline_speakers"] == left and disagreements[-1]["mapped_audio_only_speakers"] == right:
                disagreements[-1]["end"] = end
            else:
                disagreements.append({"start": start, "end": end, "baseline_speakers": left,
                                      "mapped_audio_only_speakers": right})
    for d in disagreements:
        d["duration_seconds"] = d["end"] - d["start"]
    return {"candidate_to_baseline": mapping,
            "mapping_objective": "maximum summed speaker-activity intersection, overlap included",
            "mapping_score_margin_seconds": choices[0][0] - choices[1][0],
            "activity_disagreement_seconds": sum(d["duration_seconds"] for d in disagreements),
            "disagreement_intervals": disagreements, "ground_truth_comparison": False}


def figures(output, timelines, mappings, roles, vectors, duration):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    fig, axes = plt.subplots(3, 1, figsize=(13, 5.5), sharex=True, constrained_layout=True)
    colors = {"0": "#176d9c", "1": "#c46c29"}
    for ax, name in zip(axes, ["baseline", "raw", "denoised"]):
        mapping = mappings[name]
        for r in timelines[name]:
            for s in r["speakers"]:
                target = mapping[s]
                ax.broken_barh([(r["start"], r["end"]-r["start"])], (int(target)-.25, .5), facecolors=colors[target])
            if len(r["speakers"]) > 1:
                ax.axvspan(r["start"], r["end"], alpha=.15, color="#bc5a87")
        ax.set_yticks([0, 1], [roles["0"].replace("_", " "), roles["1"].replace("_", " ")])
        ax.set_title({"baseline": "Existing audio + transcript workflow", "raw": "New audio-only: original audio control",
                      "denoised": "New audio-only: cited noise reduction + new diarization"}[name], loc="left", fontsize=11)
        ax.set_xlim(0, duration)
        ax.grid(axis="x", alpha=.2)
    axes[-1].set_xlabel("Original QA1 recording time (seconds)")
    fig.savefig(output / "timeline_comparison.png", dpi=160)
    fig.savefig(output / "timeline_comparison.svg")
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True, constrained_layout=True)
    for ax, view in zip(axes, ["full_interaction", "speaker_0", "speaker_1"]):
        for variant, color in [("raw", "#176d9c"), ("denoised", "#b04c79")]:
            r = next(r for r in vectors if r["variant"] == variant and r["comparison_view"] == view)
            ax.plot(range(1, 13), [numeric(r[f"mfcc_{i:02}"]) for i in range(1, 13)], "o-", color=color,
                    label="Original audio" if variant == "raw" else "Noise-reduced audio", markersize=3)
        ax.set_title(view.replace("_", " "))
        ax.set_xlabel("MFCC coefficient (C1–C12)")
        ax.set_xticks(range(1, 13))
        ax.grid(alpha=.2)
    axes[0].set_ylabel("Mean coefficient (unscaled)")
    axes[0].legend(fontsize=8)
    fig.savefig(output / "mfcc_comparison.png", dpi=160)
    fig.savefig(output / "mfcc_comparison.svg")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name", default="run_001")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", args.run_name):
        parser.error("Use a simple new folder name")
    os.umask(0o077)
    baseline = PROJECT / "data/09_qa1_features/run_002"
    audio_only = PROJECT / "data/10_qa1_audio_only/run_001"
    sources = [baseline / n for n in ["summary.json", "timeline.json", "speaker_features.csv"]]
    sources += [audio_only / n for n in ["summary.json", "timeline_raw.json", "timeline_denoised.json",
        "common_paper1_speaker_features.csv", "mfcc_12_vectors.csv", "method_audit.json"]]
    hashes = {str(p.relative_to(PROJECT)): digest(p) for p in sources}
    old, new = read(baseline / "summary.json"), read(audio_only / "summary.json")
    for d in [old, new]:
        if d["call_id"] != "1" or d["audio_sha256"] != SHA:
            raise ValueError("Both comparison branches must be confirmed QA1")
    if old["duration_seconds"] != new["duration_seconds"]:
        raise ValueError("Recording durations differ")
    timelines = {"baseline": read(baseline / "timeline.json")["intervals"],
                 **{v: read(audio_only / f"timeline_{v}.json")["intervals"] for v in ["raw", "denoised"]}}
    matches = {v: match_timeline(timelines["baseline"], timelines[v]) for v in ["raw", "denoised"]}
    mapping = {"baseline": {"0": "0", "1": "1"}, **{v: d["candidate_to_baseline"] for v, d in matches.items()}}
    old_features = rows(baseline / "speaker_features.csv")
    new_features = rows(audio_only / "common_paper1_speaker_features.csv")
    differences = []
    for r in new_features:
        target = mapping[r["variant"]][r["speaker"]]
        previous = next(s for s in old_features if s["speaker"] == target)
        for name in sorted(set(previous) & set(r) - {"speaker", "call_id", "variant", "role"}):
            a, b = numeric(previous[name]), numeric(r[name])
            differences.append({"call_id": "1", "variant": r["variant"], "audio_only_speaker": r["speaker"],
                "baseline_speaker": target, "baseline_candidate_role": old["speaker_roles"][target],
                "feature": name, "existing_value": a, "audio_only_value": b,
                "difference": b-a if a is not None and b is not None else None,
                "within_numeric_tolerance": math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9) if a is not None and b is not None else None})
    vectors = rows(audio_only / "mfcc_12_vectors.csv")
    for r in vectors:
        view = r["view"]
        r["comparison_view"] = view if view == "full_interaction" else "speaker_" + mapping[r["variant"]][view.split("_")[1]]
    output = PROJECT / "data/11_qa1_method_comparison" / args.run_name
    output.mkdir(parents=True, exist_ok=False)
    table(output / "shared_feature_comparison.csv", differences)
    table(output / "mfcc_12_vectors.csv", vectors)
    shutil.copy2(audio_only / "method_audit.json", output / "method_audit.json")
    shutil.copy2(Path(__file__), output / "comparison_source.py")
    summary = {"call_id": "1", "audio_sha256": SHA, "timeline_comparison": matches,
        "comparison_kind": "descriptive development-call comparison, not accuracy",
        "source_sha256": hashes, "source_files_unchanged": all(digest(PROJECT / p) == h for p, h in hashes.items()),
        "shared_feature_checks": {v: {"numeric_pairs": sum(d["variant"] == v and d["within_numeric_tolerance"] is not None for d in differences),
            "within_tolerance": sum(d["variant"] == v and d["within_numeric_tolerance"] is True for d in differences)} for v in matches},
        "transcript_in_audio_only_extraction": new["transcript_used"],
        "role_mapping": "Post-extraction temporal matching to unvalidated baseline roles; no human-confirmed full-call roles",
        "causal_attribution": "Denoised branch changes both waveform and diarization; differences cannot be attributed to either alone",
        "not_comparable": ["12 MFCCs vs pitch: different quantities", "12 MFCCs vs eGeMAPS MFCC1-4: different extraction settings and pooling"],
        "full_call_accuracy_evaluated": False, "exact_paper_replication": False}
    if not summary["source_files_unchanged"]:
        raise RuntimeError("A source changed during comparison")
    save(output / "summary.json", summary)
    figures(output, timelines, mapping, old["speaker_roles"], vectors, old["duration_seconds"])
    labels = [("Median pitch, Hz", "f0_hz_median"), ("Pitch SD, semitones", "f0_semitones_sd"),
              ("Recorded level, median dBFS", "rms_dbfs_median"), ("HNR, median dB (exploratory)", "hnr_db_median"),
              ("Exclusive speech, seconds", "exclusive_speech_seconds"), ("Eligible acoustic seconds", "eligible_acoustic_seconds")]
    def fmt(v):
        return "—" if v in [None, ""] else f"{float(v):.3f}"
    feature_rows = []
    for s in ["0", "1"]:
        for title, key in labels:
            cells = [next(d for d in differences if d["baseline_speaker"] == s and d["variant"] == v and d["feature"] == key) for v in ["raw", "denoised"]]
            feature_rows.append(f'<tr><td>{html.escape(old["speaker_roles"][s].replace("_", " "))}</td><td>{title}</td><td>{fmt(cells[0]["existing_value"])}</td><td>{fmt(cells[0]["audio_only_value"])}</td><td>{fmt(cells[1]["audio_only_value"])}</td></tr>')
    def button(start, end):
        return f'<button data-start="{max(0,start):.3f}" data-end="{min(old["duration_seconds"],end):.3f}">Listen {start:.2f}–{end:.2f}s</button>'
    disagreement_rows = "".join(f'<tr><td>{button(max(0,d["start"]-1),d["end"]+1)}</td><td>{d["start"]:.2f}–{d["end"]:.2f}</td><td>{html.escape(str(d["baseline_speakers"]))}</td><td>{html.escape(str(d["mapped_audio_only_speakers"]))}</td></tr>' for d in matches["denoised"]["disagreement_intervals"])
    coverage = "".join(f'<tr><td>{r["variant"]}</td><td>{r["comparison_view"]}</td><td>{r["frame_count"]}</td><td>{fmt(r["frame_union_seconds"])}</td><td>{r["short_intervals_skipped"]}</td></tr>' for r in vectors)
    vector_rows = "".join('<tr><td>'+r["variant"]+'</td><td>'+r["comparison_view"]+'</td>'+''.join(f'<td>{fmt(r[f"mfcc_{i:02}"])}</td>' for i in range(1,13))+'</tr>' for r in vectors)
    source_link = "https://doi.org/10.1016/j.resuscitation.2021.08.032"
    page = f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>QA1 · paper-method comparison</title><style>
body{{font:16px/1.55 system-ui;max-width:1200px;margin:auto;padding:24px;color:#172436;background:#f7f9fb}}h1{{font-size:29px}}
table{{border-collapse:collapse;width:100%;background:white}}th,td{{padding:8px;text-align:left;border-bottom:1px solid #d9e0e7;vertical-align:top}}
img,audio{{width:100%}}.note{{background:#fff0c5;padding:15px;border-radius:8px}}.scroll{{overflow:auto}}a{{color:#176d9c}}
button,select{{padding:8px;cursor:pointer}}.player{{position:sticky;top:0;background:#f7f9fb;padding:10px 0;z-index:2}}details{{margin:20px 0}}summary{{cursor:pointer;font-weight:650}}</style>
<h1>QA1 · audio and transcript workflow versus audio-only features</h1>
<p>One recording · {old["duration_seconds"]:.3f} seconds · no classifier trained · no QA predictions</p>
<p class="note">This compares extraction workflows, not accuracy. The existing branch is an adaptation of the first paper, not its manually verified phonetic workflow. The new branch adapts <a href="{source_link}">Chin et al. (2021)</a> and its cited signal-processing methods. Exact author code/settings were not recovered. <a href="method_audit.json">Every adopted step, substitution and omission is recorded here.</a></p>
<div class="player"><label>Listen to <select id="variant"><option value="raw">original audio</option><option value="denoised">noise-reduced audio</option></select></label><audio id="audio" controls src="../../10_qa1_audio_only/run_001/audio_raw.wav"></audio></div>
<h2>What the two workflows produce</h2><table><tr><th>Existing workflow</th><th>New audio-only branch</th></tr>
<tr><td>Preserved transcript, word timestamps, provisional roles, acoustic/timing features, and eGeMAPS.</td><td>12 MFCC coefficients per frame and mean vector for the full interaction and each anonymous speaker. Original and noise-reduced audio retained.</td></tr>
<tr><td>Word rate depends on ASR and word alignment. Semantic QA decisions are still unimplemented.</td><td>No transcript, word rate, semantic role inference, or content/QA judgment. Speaker timing and overlap remain automatic estimates.</td></tr></table>
<p>The shared pitch/level/HNR measures below are a separate diagnostic drawn from the first-paper adaptation. They are not added to the second paper's 12-dimensional feature vector. Its MFCC values cannot be directly compared with pitch or the differently configured eGeMAPS MFCCs.</p>
<h2>Speaker timing</h2><img src="timeline_comparison.png" alt="Existing, new original-audio, and noise-reduced speaker timelines on original recording time">
<p>Speaker IDs are matched by temporal intersection only after extraction. Displayed operator/caller roles remain the baseline's unvalidated candidates. Shading marks predicted overlap; no source separation of simultaneous voices is claimed.</p>
<p>Activity disagreement with the existing timeline: original-audio branch {matches["raw"]["activity_disagreement_seconds"]:.3f} seconds; noise-reduced branch {matches["denoised"]["activity_disagreement_seconds"]:.3f} seconds. These are disagreements between automatic outputs, not errors against a human reference.</p>
<h2>Shared first-paper measurements</h2><div class="scroll"><table><tr><th>Role candidate</th><th>Measurement</th><th>Existing workflow</th><th>New original audio</th><th>New noise-reduced audio</th></tr>{''.join(feature_rows)}</table></div>
<p>Matching values are expected when audio, diarization, and extractor settings match: these acoustic measures did not require the transcript. Denoised differences combine waveform changes and new speaker boundaries; they do not establish an improvement.</p>
<h2>Second-paper feature family: 12 MFCCs</h2><img src="mfcc_comparison.png" alt="Mean MFCC coefficients C1-C12 for full interaction and two matched speakers, before and after noise reduction">
<p>12 means per view; individual frames and original timestamps are preserved. C0 is excluded, using the second paper's cited reference 31. Frame-mean pooling is an explicit local choice because Chin does not specify it. The recording is 8 kHz; resampling to 16 kHz does not add frequency information.</p>
<details><summary>Feature coverage</summary><table><tr><th>Audio</th><th>View</th><th>Frames</th><th>Union of complete frame windows, s</th><th>Intervals too short</th></tr>{coverage}</table></details>
<details><summary>All 12 mean coefficients</summary><div class="scroll"><table><tr><th>Audio</th><th>View</th>{''.join(f'<th>C{i}</th>' for i in range(1,13))}</tr>{vector_rows}</table></div></details>
<details><summary>Listen around changed speaker boundaries</summary><table><tr><th>Audio with context</th><th>Changed interval</th><th>Existing IDs</th><th>Processed audio IDs, mapped</th></tr>{disagreement_rows}</table></details>
<h2>What still needs validation</h2><p>Human review of roles, speaker boundaries and overlaps; whether predicted non-speech is suitable noise; and whether noise reduction distorts speech. No manual ringtone review has been performed. Almost-constant QA labels still cannot validate seven failure classifiers. A single development call cannot establish generalization.</p>
<p>Downloads: <a href="shared_feature_comparison.csv">shared-feature values and differences</a> · <a href="mfcc_12_vectors.csv">12-MFCC vectors</a> · <a href="../../10_qa1_audio_only/run_001/mfcc_frames.csv">MFCC frames with original timestamps</a> · <a href="summary.json">comparison provenance</a> · <a href="../../09_qa1_features/run_002/index.html">existing QA1 report</a> · <a href="timeline_comparison.svg">timeline SVG</a> · <a href="mfcc_comparison.svg">MFCC SVG</a>.</p>
<script>const p=document.getElementById('audio');let stop=null;document.querySelectorAll('button[data-start]').forEach(b=>b.addEventListener('click',()=>{{p.currentTime=Number(b.dataset.start);stop=Number(b.dataset.end);p.play()}}));p.addEventListener('timeupdate',()=>{{if(stop!==null&&p.currentTime>=stop){{p.pause();stop=null}}}});document.getElementById('variant').addEventListener('change',e=>{{const t=p.currentTime,playing=!p.paused;p.src='../../10_qa1_audio_only/run_001/audio_'+e.target.value+'.wav';p.addEventListener('loadedmetadata',()=>{{p.currentTime=t;if(playing)p.play()}},{{once:true}})}});</script></html>'''
    (output / "index.html").write_text(page)
    print(json.dumps({"report": str(output / "index.html"), "shared_feature_checks": summary["shared_feature_checks"],
                      "timeline_disagreement_seconds": {k: v["activity_disagreement_seconds"] for k,v in matches.items()}}))


if __name__ == "__main__":
    main()
