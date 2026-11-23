"""Validate QA1 calculations, triage uncertainty, and prepare final human review."""
import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
sys.path.insert(0,str(PROJECT/"src"))
sys.path.insert(0,str(PROJECT/"experiments/qa1_audio_only"))
os.environ.setdefault("MPLCONFIGDIR",str(HERE/".cache/matplotlib"))
import numpy as np
import soundfile as sf
from signal_methods import resample_audio, spectral_subtraction
from checks import check_partition,direct_mfcc,pitch_comparison,pitch_summary,synthetic_benchmark,rms_checks
from acoustic_pilot import egemaps_category

SHA = "fe3d7e4347baefb33b0a3b98a371b975904d1d24d54f7629351c86fab05a30fd"


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read(p):
    return json.loads(Path(p).read_text())


def save(p,d):
    Path(p).write_text(json.dumps(d,indent=2,allow_nan=False)+"\n")


def rows(p):
    with Path(p).open() as f: return list(csv.DictReader(f))


def table(p,data):
    with Path(p).open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in data for k in r)))
        writer.writeheader()
        writer.writerows({k:json.dumps(v) if isinstance(v,(list,dict)) else v for k,v in r.items()} for r in data)


def plot_pitch(output,comparisons):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,1,figsize=(13,5),sharex=True,constrained_layout=True)
    for ax,s in zip(axes,["0","1"]):
        selected=[r for r in comparisons if r["variant"]=="raw" and r["speaker"]==s]
        for key,label,color in [("autocorrelation_hz","Existing autocorrelation","#777777"),("cross_correlation_hz","Cross-correlation check","#176d9c")]:
            chosen=[r for r in selected if r[key] is not None]
            ax.scatter([r["time_seconds"] for r in chosen],[r[key] for r in chosen],s=3,alpha=.5,label=label,color=color)
        bad=[r for r in selected if r["relative_difference_gt_20pct"]]
        ax.scatter([r["time_seconds"] for r in bad],[r["autocorrelation_hz"] for r in bad],s=12,color="#c03949",label=">20% disagreement")
        ax.set_ylabel(f"Voice {s} pitch (Hz)")
        ax.set_ylim(60,520)
        ax.grid(alpha=.15)
    axes[0].legend(fontsize=8,loc="upper right")
    axes[-1].set_xlabel("Original QA1 time (seconds); two algorithms, neither is a human reference")
    axes[-1].set_xlim(0,128.448)
    fig.savefig(output/"pitch_crosscheck.png",dpi=160)
    fig.savefig(output/"pitch_crosscheck.svg")
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name",default="run_001")
    args=parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*",args.run_name): parser.error("Use a simple new folder name")
    if Path(sys.prefix).resolve() != (HERE/".venv").resolve(): raise RuntimeError("Use the qa1_validation environment")
    os.umask(0o077)
    old=PROJECT/"data/09_qa1_features/run_002"
    new=PROJECT/"data/10_qa1_audio_only/run_001"
    remote=PROJECT/"data/10_qa1_audio_only/remote/run_001"
    comparison=PROJECT/"data/11_qa1_method_comparison/run_001"
    source=PROJECT/"data/01_prepared_audio/1_AUDIO.flac"
    original_words=PROJECT/"data/07_diarization_fix/call_1/acoustic_alignment/1_ALIGNED.json"
    files=[source,original_words,*[old/n for n in ["summary.json","timeline.json","frames.csv","interval_features.csv","alignment_nemotron.json","egemaps_intervals.csv","egemaps_speaker_medians.csv"]],
           *[new/n for n in ["summary.json","timeline_raw.json","timeline_denoised.json","common_paper1_frames.csv","common_paper1_intervals.csv","mfcc_frames.csv","mfcc_12_vectors.csv"]],
           *[remote/n for n in ["denoised.wav","summary.json","noise_reduction.json"]],comparison/"summary.json"]
    hashes={str(p.relative_to(PROJECT)):digest(p) for p in files}
    if digest(source)!=SHA: raise ValueError("Only the confirmed QA1 recording is accepted")
    for path in [old/"summary.json",new/"summary.json",remote/"summary.json",comparison/"summary.json"]:
        d=read(path)
        if d["call_id"]!="1" or d["audio_sha256"]!=SHA: raise ValueError("Artifact identity mismatch")
        for name,h in d.get("source_sha256",{}).items():
            if digest(PROJECT/name)!=h: raise ValueError(f"Prior input changed: {name}")
    output=PROJECT/"data/12_qa1_validation"/args.run_name
    output.mkdir(parents=True,exist_ok=False)
    (output/"source").mkdir()
    for p in HERE.glob("*.py"): shutil.copy2(p,output/"source"/p.name)
    shutil.copy2(HERE/"requirements.txt",output/"source"/"requirements.txt")
    if (HERE/"review.html").is_file():
        shutil.copy2(HERE/"review.html",output/"source"/"review.html")
    (output/"requirements.lock.txt").write_text(subprocess.check_output([sys.executable,"-m","pip","freeze"],text=True))
    wave,rate=sf.read(source,dtype="float64",always_2d=True)
    raw=wave.mean(axis=1)
    clean,clean_rate=sf.read(remote/"denoised.wav",dtype="float64")
    if clean_rate!=rate or raw.shape!=clean.shape: raise ValueError("Audio coordinates changed")
    duration=len(raw)/rate
    # Browser-friendly review copies; analysis uses the unchanged floating samples.
    for variant,signal in [("raw",raw),("denoised",clean)]:
        sf.write(output/f"review_{variant}.wav",signal,rate,subtype="PCM_16")
    timelines={"existing":read(old/"timeline.json")["intervals"],
               **{v:read(new/f"timeline_{v}.json")["intervals"] for v in ["raw","denoised"]}}
    for timeline in timelines.values(): check_partition(timeline,duration)
    checks=[{"check":"Input identity and previously recorded hashes","status":"PASS","scope":"File integrity, not acoustic accuracy"},
            {"check":"Complete timelines and original recording length","status":"PASS","scope":"All three timelines cover QA1 without partition gaps"}]
    words=read(old/"alignment_nemotron.json")["segments"]
    prior=read(original_words)["segments"]
    preserved=len(prior)==len(words) and all(all(w[k]==v for k,v in p.items()) for p,w in zip(prior,words))
    if not preserved: raise ValueError("Original transcript fields changed")
    checks.append({"check":"Original transcript fields preserved","status":"PASS","scope":f"{len(words)} records; preservation does not establish correctness"})
    issues=[]
    for i,w in enumerate(words):
        flags=[]
        if not 0<=w["start"]<=w["end"]<=duration: raise ValueError("Word outside original recording")
        if w["end"]<=w["start"]: flags.append("zero-duration word")
        if w.get("asr_flagged"): flags.append("ASR diagnostic flag")
        if w.get("probability") is not None and w["probability"]<.5: flags.append("ASR probability below 0.5; uncalibrated")
        if w["nemotron_assignment"]["speaker"] is None: flags.append("speaker assignment unresolved: "+w["nemotron_assignment"]["status"])
        if flags: issues.append({"word_index":i,"start":w["start"],"end":w["end"],"text":w["text"],"flags":flags})
    table(output/"word_review_flags.csv",issues)
    # Compare autocorrelation and cross-correlation on precisely the same intervals.
    all_frames=rows(new/"common_paper1_frames.csv")
    original_frames=rows(old/"frames.csv")
    raw_frames=[r for r in all_frames if r["variant"]=="raw"]
    shared_frames_identical=(len(original_frames)==len(raw_frames) and
        all(all(a[k]==b[k] for k in set(a)&set(b)) for a,b in zip(original_frames,raw_frames)))
    if not shared_frames_identical: raise ValueError("Shared raw-frame outputs differ between workflows")
    checks.append({"check":"Shared acoustic frame values across both workflows","status":"PASS",
                   "scope":f"{len(raw_frames)} identical frame rows; transcript independence, not accuracy"})
    intervals=rows(new/"common_paper1_intervals.csv")
    grouped=defaultdict(list)
    for f in all_frames: grouped[(f["variant"],f["interval_id"])].append(f)
    pitch_rows,pitch_intervals=[],[]
    rms_audits=[]
    for r in intervals:
        if r["basic_status"]!="extracted": continue
        a,b=round(float(r["analysis_start"])*rate),round(float(r["analysis_end"])*rate)
        signal=raw if r["variant"]=="raw" else clean
        saved=grouped[(r["variant"],r["interval_id"])]
        compared=pitch_comparison(signal[a:b],rate,a,saved)
        pitch_rows.extend({"variant":r["variant"],"speaker":r["speaker"],"interval_id":r["interval_id"],**x} for x in compared)
        pitch_intervals.append({"variant":r["variant"],"speaker":r["speaker"],"start":float(r["start"]),"end":float(r["end"]),**pitch_summary(compared)})
        rms_audits.append({"variant":r["variant"],"interval_id":r["interval_id"],**rms_checks(signal[a:b],rate,a,saved)})
    table(output/"pitch_crosscheck_frames.csv",pitch_rows)
    table(output/"pitch_crosscheck_intervals.csv",pitch_intervals)
    table(output/"rms_reconstruction_checks.csv",rms_audits)
    rms_error=max(r["maximum_original_grid_error_db"] for r in rms_audits)
    checks.append({"check":"RMS arithmetic recomputed from original local frame grids","status":"PASS" if rms_error<1e-8 else "FAIL","scope":f"Maximum dB difference {rms_error:.3g}; absolute-time round-trip ties audited separately"})
    pitch_stats={v:pitch_summary([r for r in pitch_rows if r["variant"]==v]) for v in ["raw","denoised"]}
    # Equation-level MFCC audit and fixed-time raw/processed sensitivity.
    mfcc=rows(new/"mfcc_frames.csv")
    resampled={"raw":resample_audio(raw,rate),"denoised":resample_audio(clean,rate)}
    validation=[]
    fixed_differences=defaultdict(list)
    for variant in ["raw","denoised"]:
        selected=[r for r in mfcc if r["variant"]==variant]
        maximum=0.
        for offset in range(0,len(selected),512):
            batch=selected[offset:offset+512]
            starts=[round(float(r["start"])*16000) for r in batch]
            for row,a in zip(batch,starts):
                if row["call_id"]!="1" or abs(float(row["end"])-float(row["start"])-.03)>1e-8:
                    raise ValueError("Invalid MFCC frame coordinates")
                if row["view"]!="full_interaction":
                    s=row["view"].split("_")[1]
                    if not any(t["speakers"]==[s] and t["start"]<=float(row["start"])+1e-8 and float(row["end"])<=t["end"]+1e-8 for t in timelines[variant]):
                        raise ValueError("MFCC single-speaker frame crosses an excluded interval")
            matrix=np.stack([resampled[variant][a:a+480] for a in starts])
            equation=direct_mfcc(matrix)
            stored=np.array([[float(r[f"mfcc_{i:02}"]) for i in range(1,13)] for r in batch])
            if not np.all(np.isfinite(stored)): raise ValueError("Non-finite MFCC value")
            maximum=max(maximum,float(np.max(abs(equation-stored))))
            if variant=="raw":
                processed=direct_mfcc(np.stack([resampled["denoised"][a:a+480] for a in starts]))
                for row,delta in zip(batch,processed-equation): fixed_differences[row["view"]].append(delta)
        validation.append({"variant":variant,"frames":len(selected),"coefficients_per_frame":12,"maximum_absolute_equation_difference":maximum,
                           "within_tolerance":maximum<1e-8,"tolerance":1e-8,"scope":"Independent equations with identical conventions; not semantic validity"})
    vectors=rows(new/"mfcc_12_vectors.csv")
    pooling_max=0.
    for vector in vectors:
        group=[r for r in mfcc if (r["variant"],r["view"])==(vector["variant"],vector["view"])]
        if len(group)!=int(vector["frame_count"]): raise ValueError("MFCC denominator mismatch")
        for i in range(1,13): pooling_max=max(pooling_max,abs(np.mean([float(r[f"mfcc_{i:02}"]) for r in group])-float(vector[f"mfcc_{i:02}"])))
    table(output/"mfcc_equation_checks.csv",validation)
    sensitivity=[{"view":view,"frames":len(deltas),"coefficient":i+1,
                  "mean_absolute_change":float(np.mean(abs(np.asarray(deltas)[:,i]))),
                  "mean_signed_change":float(np.mean(np.asarray(deltas)[:,i])),
                  "scope":"Same original frame windows in both waveforms; change, not quality"}
                 for view,deltas in fixed_differences.items() for i in range(12)]
    table(output/"mfcc_fixed_window_sensitivity.csv",sensitivity)
    checks.append({"check":"12 MFCCs independently recomputed from equations","status":"PASS" if all(r["within_tolerance"] for r in validation) else "FAIL","scope":f"{len(mfcc)} frames; max coefficient difference {max(r['maximum_absolute_equation_difference'] for r in validation):.3g}"})
    checks.append({"check":"MFCC means and frame denominators","status":"PASS" if pooling_max<1e-8 else "FAIL","scope":f"Six 12-value vectors; max pooling difference {pooling_max:.3g}"})
    # eGeMAPS: warnings and narrow-band restrictions remain visible.
    standard=rows(old/"egemaps_intervals.csv")
    names=[name for name in standard[0] if name.startswith(("F0","loudness","spectral","mfcc","jitter","shimmer","HNR","logRel","F1","F2","F3","alpha","hammarberg","slope","Voiced","Mean","Stddev","equivalent"))]
    if len(names)!=88: raise ValueError(f"Unexpected standard-feature schema: {len(names)}")
    finite=all(math.isfinite(float(r[n])) for r in standard for n in names)
    median_rows=rows(old/"egemaps_speaker_medians.csv")
    median_error=0.
    for s in median_rows:
        eligible=[r for r in standard if r["speaker"]==s["speaker"] and r["eligible_for_summary"]=="True"]
        for n in names:
            if int(s["valid_segments__"+n])!=len(eligible): raise ValueError("eGeMAPS aggregation denominator mismatch")
            median_error=max(median_error,abs(float(s["segment_median__"+n])-np.median([float(r[n]) for r in eligible])))
    warnings=sum(bool(json.loads(r["native_warnings"])) for r in standard)
    checks.append({"check":"eGeMAPS dimensions, finite values and aggregation","status":"PASS" if finite and median_error<1e-8 else "FAIL","scope":f"88 values × {len(standard)} intervals; {warnings} native-warning intervals remain provisional"})
    checks.append({"check":"eGeMAPS applicability to 8 kHz telephone audio","status":"REVIEW","scope":"Finite outputs do not validate bandwidth-sensitive or voice-quality descriptors"})
    synthetic,synthetic_status=synthetic_benchmark(spectral_subtraction)
    table(output/"synthetic_signal_benchmark.csv",synthetic)
    checks.append({"check":"Known harmonic pitch and silence controls","status":"PASS" if synthetic_status["clean_signal_sanity_pass"] else "FAIL","scope":"Synthetic 120/240/350 Hz and stationary-noise diagnostics; not QA1 speech accuracy"})
    # A fixed, exhaustive review grid prevents only inspecting model disagreements.
    changed=read(comparison/"summary.json")["timeline_comparison"]["denoised"]["disagreement_intervals"]
    noise_meta=read(remote/"noise_reduction.json")
    blocks=[]
    for i,start in enumerate(np.arange(0,duration,10)):
        end=min(start+10,duration)
        a,b=round(start*rate),round(end*rate)
        raw_rms=float(np.sqrt(np.mean(raw[a:b]**2)))
        clean_rms=float(np.sqrt(np.mean(clean[a:b]**2)))
        flags=[]
        flagged_words=[w for w in issues if w["start"]<end and w["end"]>=start]
        relevant_pitch=[r for r in pitch_rows if r["variant"]=="raw" and start<=r["time_seconds"]<end]
        bad_pitch=sum(r["relative_difference_gt_20pct"] or r["voicing_disagreement"] for r in relevant_pitch)
        overlap=sum(max(0,min(end,r["end"])-max(start,r["start"])) for r in timelines["raw"] if len(r["speakers"])>1)
        change=sum(max(0,min(end,r["end"])-max(start,r["start"])) for r in changed)
        if flagged_words: flags.append(f"{len(flagged_words)} word/assignment flags")
        if bad_pitch: flags.append(f"{bad_pitch} pitch-method disagreement frames")
        if overlap: flags.append(f"{overlap:.2f} s predicted overlap")
        if change: flags.append(f"{change:.2f} s speaker activity changes after processing")
        if any(r["start"]<end and r["end"]>start for r in noise_meta["noise_reference_spans"]): flags.append("Includes predicted non-speech used for noise estimation")
        text=" ".join(w["text"] for w in words if start <= (w["start"]+w["end"])/2 < end)
        blocks.append({"id":f"qa1_{i:02}","start":float(start),"end":float(end),"flags":flags,
            "priority":len(flagged_words)*2+bad_pitch/20+change*5+overlap,
            "model_text":text,"flagged_words":flagged_words,
            "recorded_level_change_db":20*math.log10(max(clean_rms,1e-12)/max(raw_rms,1e-12)),
            "removed_signal_rms":float(np.sqrt(np.mean((raw[a:b]-clean[a:b])**2))),
            "review_status":"unreviewed"})
    table(output/"review_queue.csv",[{k:v for k,v in b.items() if k not in ["model_text","flagged_words"]} for b in blocks])
    checks.extend([{"check":"Transcript word accuracy (WER)","status":"PENDING HUMAN REFERENCE","scope":"No corrected reference transcript supplied"},
                   {"check":"Speaker accuracy (DER), speech and overlap precision/recall","status":"PENDING HUMAN REFERENCE","scope":"No complete human timing annotation; raw/processed agreement is not accuracy"},
                   {"check":"Noise reduction preserves speech and removes noise","status":"REVIEW","scope":"No clean real-call reference; synthetic SNR does not establish QA1 improvement"},
                   {"check":"Seven QA outcomes","status":"NOT EVALUATED","scope":"No classifier; almost-constant target labels cannot establish failure detection"}])
    template={"call_id":"1","audio_sha256":SHA,"annotation_mode":"unreviewed","reviewer":"",
              "voice_roles":{"A":"unreviewed","B":"unreviewed"},"reviewed_regions":[],"speaker_segments":[],
              "transcript_complete":False,"transcript":"","review_blocks":[],"notes":""}
    save(output/"human_reference_template.json",template)
    summary={"call_id":"1","audio_sha256":SHA,"duration_seconds":duration,
        "completed_at_utc":datetime.now(timezone.utc).isoformat(),"checks":checks,
        "numerical_checks_pass":all(r["status"]!="FAIL" for r in checks),
        "word_count":len(words),"flagged_word_count":len(issues),"pitch_crosscheck":pitch_stats,
        "mfcc_equation_checks":validation,"synthetic_controls":synthetic_status,
        "rms_reconstruction":{"maximum_original_grid_error_db":rms_error,
            "absolute_time_rounding_affected_centers":sum(r["absolute_time_rounding_affected_centers"] for r in rms_audits),
            "maximum_error_using_naive_absolute_time_reconstruction_db":max(r["maximum_absolute_time_reconstruction_error_db"] for r in rms_audits),
            "interpretation":"Validator reconstructs original local grid to avoid a one-sample floating-rounding ambiguity; feature outputs unchanged"},
        "egemaps_warning_intervals":warnings,"review_blocks":len(blocks),"exhaustive_review_seconds":duration,
        "actual_wer":None,"actual_der":None,"validated_qa_predictions":False,
        "model_agreement_is_accuracy":False,"full_call_human_reference_available":False,
        "source_sha256":hashes,"source_files_unchanged":all(digest(PROJECT/p)==h for p,h in hashes.items()),
        "validation_approach":"Integrity + equation checks + known signals + algorithm comparison + sensitivity + pending human reference",
        "sources":["https://pyannote.github.io/pyannote-metrics/reference.html","https://jitsi.github.io/jiwer/",
                   "https://www.nist.gov/system/files/documents/2021/08/03/OpenASR20_EvalPlan_v1_5.pdf",
                   "https://www.fon.hum.uva.nl/praat/manual/pitch_analysis_by_raw_cross-correlation.html",
                   "https://www.isca-archive.org/interspeech_2017/graf17_interspeech.pdf",
                   "https://python-speech-features.readthedocs.io/en/latest/",
                   "https://www.scirp.org/pdf/JSIP_2014051615300944.pdf"]}
    if not summary["source_files_unchanged"]: raise RuntimeError("An input changed during validation")
    save(output/"summary.json",summary)
    plot_pitch(output,pitch_rows)
    data={"summary":summary,"blocks":blocks,"template":template,"validation_report_path":str(output.relative_to(PROJECT)),
          "suggested_segments":[{"start":r["start"],"end":r["end"],"speaker":"A" if s=="0" else "B"} for r in timelines["raw"] for s in r["speakers"]],
          "full_model_transcript":" ".join(w["text"] for w in words)}
    serialized=json.dumps(data,allow_nan=False).replace("<","\\u003c")
    report = None
    if (HERE/"review.html").is_file():
        report = output/"index.html"
        report.write_text((HERE/"review.html").read_text().replace("__VALIDATION_DATA__",serialized))
    print(json.dumps({"output":str(output),"report":str(report) if report else None,"numerical_checks_pass":summary["numerical_checks_pass"],
                      "flagged_word_count":len(issues),"review_blocks":len(blocks),"human_accuracy":"pending"}))


if __name__=="__main__": main()
