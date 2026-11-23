"""Audio-only adaptations of Chin et al. (2021), references 30 and 31.

These are declared adaptations, not recovered author code. See method_audit.json.
No text, word alignment, human labels, or speaker-role guesses enter this module.
"""
import math
import numpy as np
from scipy.signal import resample_poly, stft, istft

MFCC_CONFIG = {
    "sample_rate": 16000, "frame_seconds": 0.030, "hop_seconds": 0.015,
    "mel_filters": 29, "coefficients": list(range(1, 13)), "window": "hamming",
    "nfft": 512, "preemphasis": 0.0, "cepstral_lifter": 0,
    "low_frequency_hz": 0, "high_frequency_hz": 8000,
    "pooling": "arithmetic mean of complete analysis frames; declared implementation choice",
    "normalization": "none; no training data available to fit a scaler",
}
NOISE_CONFIG = {"window": "hann", "frame_samples": 256, "hop_samples": 128,
                "magnitude_subtraction_factor": 1.0, "negative_magnitudes": "clip_to_zero",
                "phase": "original", "frame_averaging": 1,
                "noise_reference": "mean spectrum of raw-diarization non-speech frames",
                "noise_boundary_margin_seconds": 0.04}


def nonspeech_intervals(segments, duration):
    """Complement of speech union; overlap must not create a false noise span."""
    merged = []
    for s in sorted(segments, key=lambda r: r["start"]):
        a, b = float(s["start"]), float(s["end"])
        if not 0 <= a < b <= duration + 1e-6:
            raise ValueError("Diarization exceeds recording bounds")
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(b, merged[-1][1])
        else:
            merged.append([a, b])
    output, previous = [], 0.0
    for a, b in merged:
        if a > previous:
            output.append({"start": previous, "end": a})
        previous = b
    if previous < duration:
        output.append({"start": previous, "end": duration})
    return output


def spectral_subtraction(audio, rate, noise_spans):
    """Karam et al. magnitude subtraction + original phase and overlap-add.

The noise reference is an automatic local adaptation; it is not verified clean
noise. Preserve a raw control. No SNR improvement is asserted on real calls.
"""
    if len(audio) < 256 or not np.all(np.isfinite(audio)):
        raise ValueError("Need finite audio of at least one noise-analysis window")
    _, times, z = stft(audio, fs=rate, window="hann", nperseg=256, noverlap=128,
                       nfft=256, boundary="zeros", padded=True)
    half = 128 / rate
    selected = np.zeros(len(times), dtype=bool)
    for span in noise_spans:
        selected |= ((times - half >= span["start"] + .04) &
                     (times + half <= span["end"] - .04))
    if not selected.any():
        raise ValueError("No complete non-speech frames for noise estimation")
    profile = np.abs(z[:, selected]).mean(axis=1)
    magnitude = np.maximum(np.abs(z) - profile[:, None], 0)
    cleaned_z = magnitude * np.exp(1j * np.angle(z))
    _, cleaned = istft(cleaned_z, fs=rate, window="hann", nperseg=256,
                       noverlap=128, nfft=256, input_onesided=True, boundary=True)
    cleaned = cleaned[:len(audio)]
    if len(cleaned) != len(audio) or not np.all(np.isfinite(cleaned)):
        raise RuntimeError("Noise reduction did not preserve recording length")
    return cleaned, {"config": NOISE_CONFIG, "reference_frame_count": int(selected.sum()),
                     "noise_reference_spans": noise_spans,
                     "noise_reference_human_validated": False,
                     "reference_frame_centers_seconds": times[selected].tolist(),
                     "mean_magnitude_spectrum": profile.tolist(),
                     "original_sample_count": len(audio), "output_sample_count": len(cleaned),
                     "noise_reduction_quality_validated": False}


def resample_audio(audio, source_rate):
    rate = MFCC_CONFIG["sample_rate"]
    common = math.gcd(source_rate, rate)
    return resample_poly(audio, rate // common, source_rate // common) if source_rate != rate else audio


def mfcc_frames(audio_16k, start, end):
    """C1-C12, complete windows only, on original time; never span artificial joins."""
    from python_speech_features import mfcc
    rate = MFCC_CONFIG["sample_rate"]
    first, last = math.ceil(start * rate), math.floor(end * rate)
    frame, hop = 480, 240
    count = 1 + (last - first - frame) // hop
    if count <= 0:
        return np.empty((0, 12)), np.empty((0, 3))
    stop = first + (count - 1) * hop + frame
    values = mfcc(audio_16k[first:stop], samplerate=rate, winlen=.030, winstep=.015,
                  numcep=13, nfilt=29, nfft=512, lowfreq=0, highfreq=8000,
                  preemph=0, ceplifter=0, appendEnergy=False, winfunc=np.hamming)[:, 1:13]
    if values.shape != (count, 12) or not np.all(np.isfinite(values)):
        raise RuntimeError("Unexpected MFCC dimensions or non-finite output")
    starts = (first + np.arange(count) * hop) / rate
    times = np.column_stack([starts, starts + .030, starts + .015])
    return values, times
