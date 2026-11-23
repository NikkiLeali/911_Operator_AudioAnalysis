"""Local, post-inference QA1 development check and listening comparison.

Two user-confirmed words are insufficient for full-call accuracy or generalization.
Their ASR timestamps are approximate and were not human-verified boundaries.
"""

import csv
import html
import json
import os
from pathlib import Path
from urllib.parse import quote

PROJECT = Path(__file__).resolve().parents[2]
DATA = PROJECT / "data"
BASE = DATA / "07_diarization_fix/call_1"
ROOT = DATA / "08_remote_qa1"


def read(path):
    return json.loads(path.read_text())


def assigned_during(start, end, segments):
    overlaps = {}
    for s in segments:
        overlap = max(0, min(end, s["end"]) - max(start, s["start"]))
        if overlap > 0 and s["speaker"] is not None:
            overlaps[s["speaker"]] = overlaps.get(s["speaker"], 0) + overlap
    if len(overlaps) != 1:
        return None
    speaker = next(iter(overlaps))
    return speaker if overlaps[speaker] >= 0.5 * (end - start) else None


def role_map(segments, cues):
    speakers = sorted({s["speaker"] for s in segments if s["speaker"] is not None})
    scores = {speaker: sum(max(0, min(c["end"], s["end"]) - max(c["start"], s["start"]))
                           for c in cues for s in segments if s["speaker"] == speaker) for speaker in speakers}
    total = sum(c["end"] - c["start"] for c in cues)
    ranked = sorted(scores, key=scores.get, reverse=True)
    operator = ranked[0] if ranked and scores[ranked[0]] >= 0.6 * total else None
    if len(ranked) > 1 and scores[ranked[1]] >= 0.4 * total:
        operator = None
    roles = {s: "operator_candidate" if s == operator else "caller_candidate" if operator and len(speakers) == 2 else "unknown" for s in speakers}
    return roles, {"operator": operator, "cue_overlap_seconds": scores, "validated": False}


def main():
    output = ROOT / "review"
    output.mkdir(parents=True, exist_ok=True)
    reference = read(BASE / "validation_reference.json")
    baseline = read(BASE / "acoustic_alignment/1_ALIGNED.json")
    bundle = read(BASE / "calls/1.json")
    old_operator = bundle["operator_role_hypothesis"]["operator_candidate"]
    cues = bundle["operator_role_hypothesis"]["evidence"][old_operator]
    models = {"original_acoustic": {"segments": baseline["segments"], "kind": "word_labels"}}
    for name in ["context", "nemotron", "vibevoice"]:
        directory = ROOT / "outputs" / name
        summary_path = directory / "summary.json"
        if not summary_path.exists():
            continue
        summary = read(summary_path)
        assert summary["call_id"] == "1" and summary["audio_sha256"] == reference["audio_sha256"]
        if name == "context":
            segments = read(directory / "alignment.json")["segments"]
            assert [(r["text"], r["start"], r["end"]) for r in segments] == [(r["text"], r["start"], r["end"]) for r in baseline["segments"]]
            segments = [{**r, "speaker": r["llm_speaker"]} for r in segments]
        else:
            path = directory / "diarization.json"
            if not path.exists():
                continue
            segments = read(path)["segments"]
        models[name] = {"segments": segments, "summary": summary,
                        "kind": "word_labels" if name == "context" else "audio_intervals" if name == "nemotron" else "new_transcript_segments"}
    comparisons, overview, sections = [], [], []
    for name, model in models.items():
        segments = model["segments"]
        roles, role_evidence = role_map(segments, cues)
        model["roles"] = roles
        model["role_evidence"] = role_evidence
        checks = []
        for utterance in reference["utterances"]:
            for word in utterance["words"]:
                speaker = assigned_during(word["start"], word["end"], segments)
                role = roles.get(speaker, "unknown")
                checks.append({**word, "expected_role": utterance["role"], "predicted_speaker": speaker,
                               "predicted_role": role, "matches_reference": role == utterance["role"] + "_candidate",
                               "timing_limitation": "Compared at original ASR word intervals; exact boundaries unverified"})
        comparisons.append({"model": name, "reference_checks": checks, "role_evidence": role_evidence})
        matches = sum(c["matches_reference"] for c in checks)
        runtime = model.get("summary", {}).get("elapsed_seconds")
        runtime_text = f"{runtime:.1f} s" if runtime is not None else "Earlier run" if name == "original_acoustic" else "Not recorded"
        note = "New transcript; interval overlap alone does not establish that the same word was recognized." if name == "vibevoice" else ""
        overview.append(f'<tr><td>{html.escape(name)}</td><td>{len(roles)}</td><td>{matches}/{len(checks)} approximate interval matches</td><td>{runtime_text}</td><td>{html.escape(note)}</td></tr>')
        table = []
        for s in segments:
            if name == "nemotron":
                words = [r["text"] for r in baseline["segments"] if s["start"] <= (r["start"] + r["end"]) / 2 < s["end"]]
                text = " ".join(words)
            else:
                text = s.get("text", "")
            table.append(f'<tr><td><button data-start="{s["start"]:.3f}" data-end="{s["end"]:.3f}">{s["start"]:.2f}–{s["end"]:.2f}</button></td><td>{html.escape(roles.get(s["speaker"], "unknown"))} ({html.escape(str(s["speaker"]))})</td><td>{html.escape(text)}</td></tr>')
        sections.append(f'<details><summary>{html.escape(name)} · complete timed output</summary><p>{html.escape(note)}</p><table><tr><th>Seconds</th><th>Proposed speaker role</th><th>Text</th></tr>{"".join(table)}</table></details>')
    report = {"call_id": "1", "audio_sha256": reference["audio_sha256"], "models": comparisons,
              "human_reference_used_for_inference": False, "full_call_accuracy_evaluated": False,
              "independent_test_set": False, "automatic_feature_pipeline_updated": False,
              "limitations": ["QA1 is a development example, not evidence of generalization.",
                              "Reference contains only two caller words with automatically estimated timing.",
                              "Other model changes may introduce errors and require listening review.",
                              "Operator role mapping uses original question intervals; it is not human ground truth.",
                              "VibeVoice creates a different transcript and needs separate word and timing validation."]}
    (ROOT / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    changes = []
    for i, row in enumerate(baseline["segments"]):
        record = {"word_index": i, "start": row["start"], "end": row["end"], "text": row["text"]}
        for name, model in models.items():
            speaker = assigned_during(row["start"], row["end"], model["segments"])
            record[name] = speaker
            record[name + "_role"] = model["roles"].get(speaker, "unknown")
        changes.append(record)
    with (ROOT / "word_comparison.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(changes[0]))
        writer.writeheader(); writer.writerows(changes)
    audio = quote(os.path.relpath(DATA / "01_prepared_audio/1_AUDIO.flac", output), safe="/.")
    page = '''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>QA1 GPU model comparison</title>
<style>body{font:16px/1.5 system-ui;max-width:1100px;margin:auto;padding:24px;color:#172436;background:#f7f9fb}table{border-collapse:collapse;width:100%;background:white}th,td{padding:9px;text-align:left;border-bottom:1px solid #ddd;vertical-align:top}button{white-space:nowrap;cursor:pointer}audio{width:100%}.note{background:#fff0c5;padding:14px}details{margin:20px 0}summary{cursor:pointer;font-weight:bold}.player{position:sticky;top:0;background:#f7f9fb;padding:12px 0}</style>
<h1>QA1 · pretrained model comparison</h1><p>One 128.448-second call. All model inference ran in the isolated Jarvis folder. No task-specific training or hand-written answer patterns were used in these new model runs.</p>
<p class="note">This is a development check, not an accuracy benchmark. You confirmed two repeated “me” replies as caller speech. Their exact audio boundaries and the rest of the call remain unverified. The original acoustic-feature pipeline has not been replaced.</p>
<div class="player"><audio id="full" controls src="AUDIO"></audio><button data-start="33" data-end="50">Play the question/reply exchange · 33–50 s</button></div>
<table><tr><th>Method</th><th>Speakers represented</th><th>Two known caller words</th><th>Inference incl. loading</th><th>Interpretation</th></tr>OVERVIEW</table>
<p>Expand a method and click a time to listen. NVIDIA rows show original ASR words whose midpoints fall inside each predicted audio interval; overlapping rows can repeat words. The Microsoft model supplies its own transcript. Roles are automatic candidates inferred from the operator-question intervals.</p>SECTIONS
<script>const p=document.getElementById('full');let end=null;document.querySelectorAll('button[data-start]').forEach(b=>b.addEventListener('click',()=>{p.currentTime=Number(b.dataset.start);end=Number(b.dataset.end);p.play()}));p.addEventListener('timeupdate',()=>{if(end!==null&&p.currentTime>=end){p.pause();end=null}})</script></html>'''
    page = page.replace("AUDIO", html.escape(audio)).replace("OVERVIEW", "".join(overview)).replace("SECTIONS", "".join(sections))
    (output / "index.html").write_text(page)
    print(json.dumps({"models": list(models), "report": str(output / "index.html")}))
    for comparison in comparisons:
        print(comparison["model"], [(c["start"], c["predicted_role"]) for c in comparison["reference_checks"]])


if __name__ == "__main__":
    main()
