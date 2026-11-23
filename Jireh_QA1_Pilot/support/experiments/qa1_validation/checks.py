"""Numerical checks and diagnostic comparisons, separate from human accuracy."""
import math
import numpy as np
import parselmouth


def check_partition(rows, duration):
    if not rows or abs(rows[0]["start"]) > 1e-8 or abs(rows[-1]["end"] - duration) > 1e-8:
        raise ValueError("Timeline does not cover the complete recording")
    for i, r in enumerate(rows):
        if not 0 <= r["start"] < r["end"] <= duration + 1e-8:
            raise ValueError("Invalid timeline bounds")
        if len(r["speakers"]) != len(set(r["speakers"])):
            raise ValueError("Duplicate speaker in activity set")
        if i and abs(rows[i-1]["end"] - r["start"]) > 1e-8:
            raise ValueError("Timeline gap or overlapping partition")
    return True


def direct_mfcc(frames):
    """Independent vectorized equation check of declared C1-C12 configuration.

Uses no python_speech_features routines or scipy DCT. This validates numerical
implementation consistency, not the suitability of this feature set for QA.
HTK mel spacing; 29 triangular filters; orthonormal DCT-II; 512-point power FFT.
"""
    if frames.ndim != 2 or frames.shape[1] != 480:
        raise ValueError("Expected complete 30 ms frames at 16 kHz")
    hamming = .54 - .46 * np.cos(2 * np.pi * np.arange(480) / 479)
    spectrum = np.abs(np.fft.rfft(frames * hamming, n=512, axis=1)) ** 2 / 512
    mel_edges = np.linspace(0, 2595 * np.log10(1 + 8000 / 700), 31)
    bins = np.floor(513 * (700 * (10 ** (mel_edges / 2595) - 1)) / 16000).astype(int)
    k = np.arange(257)[None, :]
    left, center, right = bins[:-2, None], bins[1:-1, None], bins[2:, None]
    filters = np.maximum(0, np.minimum((k-left)/(center-left), (right-k)/(right-center)))
    energies = spectrum @ filters.T
    logs = np.log(np.where(energies == 0, np.finfo(float).eps, energies))
    basis = np.sqrt(2/29) * np.cos(np.pi * (np.arange(29)[None, :] + .5) * np.arange(1,13)[:, None] / 29)
    return logs @ basis.T


def pitch_comparison(signal, rate, first_sample, saved_frames):
    """Compare saved autocorrelation with Praat cross-correlation at nearest time.

Time grids differ by ~5 ms. Retain the offset, and do not interpolate across
unvoiced gaps. Neither tracker is a real-call ground-truth reference.
"""
    sound = parselmouth.Sound(signal, sampling_frequency=rate)
    cc = sound.to_pitch_cc(time_step=.01, pitch_floor=75, pitch_ceiling=500)
    times = cc.xs() + first_sample / rate
    f0 = cc.selected_array["frequency"]
    result = []
    for f in saved_frames:
        t = float(f["time_seconds"])
        i = int(np.argmin(abs(times-t)))
        offset = abs(times[i]-t)
        if offset > .005001:
            continue
        a = float(f["f0_hz"]) if f["f0_hz"] not in [None, ""] else None
        b = float(f0[i]) if f0[i] > 0 else None
        cents = abs(1200 * np.log2(a/b)) if a and b else None
        result.append({"time_seconds": t, "time_offset_seconds": float(offset),
            "autocorrelation_hz": a, "cross_correlation_hz": b,
            "both_voiced": a is not None and b is not None,
            "voicing_disagreement": (a is None) != (b is None),
            "absolute_cents_difference": float(cents) if cents is not None else None,
            "relative_difference_gt_20pct": abs(a-b)/b > .2 if a and b else False})
    return result


def pitch_summary(rows):
    voiced = [r for r in rows if r["both_voiced"]]
    cents = [r["absolute_cents_difference"] for r in voiced]
    return {"compared_frames": len(rows), "jointly_voiced_frames": len(voiced),
        "voicing_disagreement_fraction": sum(r["voicing_disagreement"] for r in rows)/len(rows) if rows else None,
        "median_absolute_cents_difference": float(np.median(cents)) if cents else None,
        "p95_absolute_cents_difference": float(np.percentile(cents,95)) if cents else None,
        "fraction_joint_voiced_gt_20pct_difference": sum(r["relative_difference_gt_20pct"] for r in voiced)/len(voiced) if voiced else None,
        "ground_truth_accuracy": False}


def rms_checks(signal,rate,first_sample,saved_frames):
    """Recover the original local frame grid before integer-sample rounding.

Subtracting an absolute timestamp can move a half-sample value across a floating
rounding tie. Recreate the local Praat grid, verify every saved absolute time,
then independently recompute RMS on the exact original sample windows.
"""
    pitch=parselmouth.Sound(signal,sampling_frequency=rate).to_pitch_ac(time_step=.01,pitch_floor=75,pitch_ceiling=500)
    times=pitch.xs()
    if len(times)!=len(saved_frames): raise ValueError("Original acoustic grid length changed")
    exact_errors,absolute_errors,shifts=[],[],[]
    half=round(rate*.015)
    for t,f in zip(times,saved_frames):
        absolute=float(f["time_seconds"])
        if abs(first_sample/rate+t-absolute)>1e-9: raise ValueError("Saved acoustic time differs from original frame grid")
        exact_center=round(t*rate)
        reconstructed_center=round((absolute-first_sample/rate)*rate)
        def level(center):
            section=signal[max(0,center-half):min(len(signal),center+half)]
            return 20*np.log10(max(np.sqrt(np.mean(section**2)),1e-10))
        exact_errors.append(abs(level(exact_center)-float(f["rms_dbfs"])))
        absolute_errors.append(abs(level(reconstructed_center)-float(f["rms_dbfs"])))
        shifts.append(abs(exact_center-reconstructed_center))
    return {"frames":len(times),"maximum_original_grid_error_db":max(exact_errors,default=0),
            "maximum_absolute_time_reconstruction_error_db":max(absolute_errors,default=0),
            "absolute_time_rounding_affected_centers":sum(x!=0 for x in shifts),
            "maximum_sample_center_shift":max(shifts,default=0)}


def synthetic_benchmark(spectral_subtraction):
    """Known harmonic sources and stationary noise; cannot validate real speech."""
    rate = 8000
    t = np.arange(24000)/rate
    mask = (t >= 1) & (t < 3)
    rows = []
    rng = np.random.default_rng(20261122)
    for frequency in [120.,240.,350.]:
        clean = sum(.08/h*np.sin(2*np.pi*frequency*h*t) for h in [1,2,3,4]) * mask
        for snr in [None,20.,10.,0.]:
            noise = rng.normal(size=len(t))
            if snr is None:
                noisy = clean.copy()
            else:
                noise *= np.sqrt(np.mean(clean[mask]**2)/10**(snr/10)/np.mean(noise[mask]**2))
                noisy = clean + noise
            denoised, _ = spectral_subtraction(noisy, rate, [{"start": 0, "end": 1}])
            for variant, signal in [("input", noisy),("processed",denoised)]:
                pitch = parselmouth.Sound(signal, sampling_frequency=rate).to_pitch_ac(
                    time_step=.01,pitch_floor=75,pitch_ceiling=500)
                measured = pitch.selected_array["frequency"][(pitch.xs() >= 1.2) & (pitch.xs() <= 2.8)]
                voiced = measured[measured > 0]
                cents = abs(1200*np.log2(voiced/frequency))
                error = np.mean((signal[mask]-clean[mask])**2)
                output_snr = 10*np.log10(np.mean(clean[mask]**2)/error) if error > 1e-24 else None
                rows.append({"reference_hz": frequency, "input_snr_db": snr, "variant": variant,
                    "voiced_frame_recall": len(voiced)/len(measured),
                    "median_absolute_cents_error": float(np.median(cents)) if len(cents) else None,
                    "gross_pitch_error_fraction_joint_voiced": float(np.mean(abs(voiced-frequency)/frequency > .2)) if len(voiced) else None,
                    "known_clean_signal_snr_db": float(output_snr) if output_snr is not None else None,
                    "scope": "synthetic harmonic source only; not QA1 accuracy"})
    silent = parselmouth.Sound(np.zeros(8000),sampling_frequency=8000).to_pitch_ac(
        time_step=.01,pitch_floor=75,pitch_ceiling=500)
    silence_false_voiced = int(np.count_nonzero(silent.selected_array["frequency"]))
    clean_cases = [r for r in rows if r["input_snr_db"] is None]
    sanity_pass = all(r["voiced_frame_recall"] >= .99 and r["median_absolute_cents_error"] < 20 for r in clean_cases) and silence_false_voiced == 0
    return rows, {"clean_signal_sanity_pass": sanity_pass,
                  "silence_false_voiced_frames": silence_false_voiced,
                  "noisy_cases_are_diagnostics_not_acceptance_thresholds": True}
