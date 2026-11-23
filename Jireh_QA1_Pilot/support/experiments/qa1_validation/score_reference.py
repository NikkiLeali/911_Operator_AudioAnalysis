"""Score QA1 against an explicitly completed human reference; never fill one in."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
SHA = "fe3d7e4347baefb33b0a3b98a371b975904d1d24d54f7629351c86fab05a30fd"
DURATION = 128.448


def read(p):
    return json.loads(Path(p).read_text())


def validate_reference(data):
    if data.get("call_id") != "1" or data.get("audio_sha256") != SHA:
        raise ValueError("Human reference must identify the confirmed QA1 recording")
    regions = data.get("reviewed_regions", [])
    for r in regions:
        if not 0 <= r["start"] < r["end"] <= DURATION:
            raise ValueError("Invalid reviewed region")
        if r.get("all_speech_annotated") is not True:
            raise ValueError("Every scored region requires explicit complete speech annotation")
    for r in data.get("speaker_segments", []):
        if r.get("speaker") not in ["A", "B"] or not 0 <= r["start"] < r["end"] <= DURATION:
            raise ValueError("Invalid human speaker interval")
    if data.get("transcript_complete") is True and not str(data.get("transcript", "")).strip():
        raise ValueError("Do not mark a blank QA1 transcript complete")
    if regions and not data.get("speaker_segments"):
        raise ValueError("A blank speech annotation cannot be scored for QA1")
    return bool(regions), data.get("transcript_complete") is True


def normalized_text(text):
    # Keep digits and apostrophes; do not silently normalize names or number forms.
    return " ".join(re.sub(r"[^\w\s']", " ", text.lower().replace("’", "'")).split())


def word_scores(reference, hypothesis):
    import jiwer
    result = jiwer.process_words(normalized_text(reference), normalized_text(hypothesis))
    return {"wer": result.wer, "substitutions": result.substitutions,
            "deletions": result.deletions, "insertions": result.insertions,
            "hits": result.hits, "reference_word_count": result.hits+result.substitutions+result.deletions,
            "normalization": "lowercase, punctuation to spaces except apostrophes; no number normalization"}


def as_annotation(segments):
    from pyannote.core import Annotation, Segment
    # Union each speaker's spans so duplicate/overlapping annotations do not
    # create phantom simultaneous voices.
    ann = Annotation(uri="QA1")
    for speaker in sorted({r["speaker"] for r in segments}):
        merged = []
        for row in sorted([r for r in segments if r["speaker"] == speaker], key=lambda r:r["start"]):
            if merged and row["start"] <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], row["end"])
            else:
                merged.append([row["start"], row["end"]])
        for i,(start,end) in enumerate(merged):
            ann[Segment(start,end), f"{speaker}_{i}"] = speaker
    return ann


def activity(segments, minimum_speakers):
    from pyannote.core import Timeline, Segment
    edges = sorted({x for r in segments for x in [r["start"], r["end"]]})
    return Timeline([Segment(a,b) for a,b in zip(edges,edges[1:])
        if len({r["speaker"] for r in segments if r["start"] < b and r["end"] > a}) >= minimum_speakers]).support()


def diarization_scores(reference, hypothesis, regions):
    from pyannote.core import Timeline, Segment
    from pyannote.metrics.diarization import DiarizationErrorRate
    from pyannote.metrics.detection import DetectionPrecisionRecallFMeasure
    uem = Timeline([Segment(r["start"],r["end"]) for r in regions]).support()
    ref, hyp = as_annotation(reference), as_annotation(hypothesis)
    raw = DiarizationErrorRate(collar=0.0, skip_overlap=False)(ref,hyp,uem=uem,detailed=True)
    detail = {k:float(v) for k,v in raw.items()}
    if detail.get("total",0) == 0:
        detail["diarization error rate"] = None
    output = {"der": detail, "collar_seconds": 0.0, "overlap_included": True,
              "reviewed_seconds": float(uem.duration()), "speaker_mapping": "optimal permutation; semantic roles evaluated separately"}
    for name,n in [("speech",1),("overlap",2)]:
        ref_t,hyp_t = activity(reference,n).crop(uem),activity(hypothesis,n).crop(uem)
        if ref_t.duration() == 0 or hyp_t.duration() == 0:
            # Keep denominators visible instead of treating a degenerate score
            # as a perfect result.
            intersection = ref_t.crop(hyp_t).duration()
            precision = intersection/hyp_t.duration() if hyp_t.duration() else None
            recall = intersection/ref_t.duration() if ref_t.duration() else None
            score = {"precision": precision, "recall": recall, "fmeasure": None}
        else:
            metric = DetectionPrecisionRecallFMeasure(collar=0,skip_overlap=False)
            # pyannote.metrics 4 expects Annotation, not bare Timeline.
            ref_activity = as_annotation([{"start":t.start,"end":t.end,"speaker":"activity"} for t in ref_t])
            hyp_activity = as_annotation([{"start":t.start,"end":t.end,"speaker":"activity"} for t in hyp_t])
            metric(ref_activity,hyp_activity,uem=uem)
            p,r,f = metric.compute_metrics()
            score = {"precision": float(p),"recall":float(r),"fmeasure":float(f)}
        output[name] = {**score,"reference_seconds":float(ref_t.duration()),"hypothesis_seconds":float(hyp_t.duration())}
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--run-name", default="review_001")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", args.run_name):
        parser.error("Use a simple new folder name")
    if Path(sys.prefix).resolve() != (HERE/".venv").resolve():
        raise RuntimeError("Use the isolated qa1_validation environment")
    reference = read(args.reference)
    has_timing,has_words = validate_reference(reference)
    if not has_timing and not has_words:
        raise ValueError("No completed human reference; accuracy remains unmeasured")
    paths = {"existing": PROJECT/"data/09_qa1_features/run_002/timeline.json",
             **{v:PROJECT/f"data/10_qa1_audio_only/run_001/timeline_{v}.json" for v in ["raw","denoised"]}}
    scores = {"call_id":"1","audio_sha256":SHA,"evaluated_at_utc":datetime.now(timezone.utc).isoformat(),
              "reference_sha256": hashlib.sha256(args.reference.read_bytes()).hexdigest(),
              "development_call":True,"held_out_evaluation":False,
              "annotation_mode":reference.get("annotation_mode","unspecified"),
              "speaker_accuracy_status":"scored_in_reviewed_regions" if has_timing else "pending",
              "transcript_accuracy_status":"scored" if has_words else "pending"}
    if has_timing:
        scores["timing"] = {}
        for name,path in paths.items():
            d = read(path)
            if d["call_id"] != "1" or d["audio_sha256"] != SHA:
                raise ValueError("Timeline identity mismatch")
            hypothesis = [{"start":r["start"],"end":r["end"],"speaker":s} for r in d["intervals"] for s in r["speakers"]]
            scores["timing"][name] = diarization_scores(reference["speaker_segments"],hypothesis,reference["reviewed_regions"])
    if has_words:
        d = read(PROJECT/"data/09_qa1_features/run_002/alignment_nemotron.json")
        if d["audio_sha256"] != SHA: raise ValueError("Transcript identity mismatch")
        scores["transcript"] = word_scores(reference["transcript"]," ".join(w["text"] for w in d["segments"]))
        scores["transcript"]["scope"] = "existing ASR transcript only; audio-only branch has no transcript"
    output = PROJECT/"data/12_qa1_validation/human_scores"/args.run_name
    output.mkdir(parents=True,exist_ok=False)
    (output/"scores.json").write_text(json.dumps(scores,indent=2,allow_nan=False)+"\n")
    print(json.dumps({"scores":str(output/"scores.json"),"held_out_evaluation":False}))


if __name__ == "__main__":
    main()
