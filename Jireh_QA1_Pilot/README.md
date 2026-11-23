# QA1 speaker separation and feature extraction: decisions and findings

Nikki's starting pipeline provided the foundation for **transcription, speaker diarization, and alignment of the transcript with speaker times**. That established the structure needed to work with the calls. The next challenge was to obtain reliable operator-only speech for feature extraction: a caller segment assigned to the operator would change the operator's pitch, speaking rate, and other measurements.

This folder contains the experiments I ran on **QA1** to improve speaker separation and compare two feature-extraction approaches adapted from published research. This document explains what I tried, the problems I encountered, the decisions I made, and the results available for the team.

## Speaker separation

Nikki's original workflow used Whisper transcription, pyannote Community-1 diarization, and timestamp alignment. Building on that starting point, I ran speaker-separation experiments on QA1 using sherpa-onnx.

My initial QA1 run with sherpa-onnx produced **10 speaker IDs**, although the call had one operator and one caller. I updated the diarization library and set the speaker count to two, which addressed the extra IDs. Short replies still caused problems: two repeated **“me” replies around 38–39 seconds** were assigned to the operator. I confirmed by listening that the caller said both replies.

That example showed why getting two speaker labels was only part of the problem. Each label also had to cover the correct portions of the recording. I kept further experiments focused on QA1 to examine speaker attribution before applying the extraction process to more calls.

## Model selection

To address these speaker-label errors, I searched online for existing models that could identify who was speaking or correct speaker assignments. I found three pretrained approaches and ran them on QA1 using an NVIDIA RTX 6000 Ada GPU:

| Approach | What happened on QA1 | Decision |
| --- | --- | --- |
| **NVIDIA Nemotron-3-Diarization** | Detected two speakers and assigned both known caller replies to the caller-labeled voice. Returned speaker intervals and overlap directly from audio. | Selected to supply the timing used for acoustic extraction. |
| **DiarizationLM-Gemma-4-E4B-v1** | Used the transcript and existing speaker labels to propose corrections. Preserved all 271 input words, changed 13 assigned labels, and filled 26 previously unknown labels. | Retained as a context-based comparison; the additional changes still need confirmation. |
| **Microsoft VibeVoice-ASR-HF** | Produced a new transcript and speaker labels, but combined a long stretch containing both people and omitted the repeated replies. | The combined interval made this output unsuitable for individual-speaker feature extraction on QA1. |

**I selected Nemotron because acoustic measurements require usable boundaries in the audio.** Its output provided those intervals and handled the specific short-reply problem that prompted the comparison. I'm still working to validate the accuracy of the speaker labels across the full call.

## Audio and timestamps

I use the sections where each person speaks alone to measure their voice. Overlapping speech mixes both voices, so I leave it out of these measurements and record when it occurs in the call.

I keep the original timestamps for all sections so I can study pauses and speaker changes and check each result against the recording. I also save the new speaker labels alongside the original transcript and timestamps for comparison.

## Acoustic features: Dantas et al.

**Dantas et al. (2026), [Prosodic-Acoustic and Perceptual Analyses of Vocal Expressiveness in Emergency Call Center Operators: A Pilot Study](https://doi.org/10.1016/j.jvoice.2026.09.067)** was a useful starting point because it examined operators' vocal delivery alongside human impressions of their communication. That connects to the team's interest in tone, calmness, reassurance, and related QA items.

The study manually removed caller speech, corrected annotations, and selected calls without overlapping speech. I adapted the extraction process to use automatic speaker intervals so it could be repeated across calls. Praat supplies pitch, pitch variation, recorded level, and harmonics-to-noise ratio. Saved Whisper words supply approximate word rate and retain language context. This implements a selected set of acoustic measurements; detailed settings and departures from the published method are recorded in the [acoustic-method documentation](support/experiments/qa1_features/README.md).

**I added eGeMAPS from separate literature.** [Eyben et al.'s standardized feature set](https://sail.usc.edu/publications/files/eyben-preprinttaffc-2015.pdf), implemented through openSMILE, provides a broader, consistently defined set of voice measurements. It adds 88 summary values per eligible speech interval, including pitch, loudness, voice-quality, and spectral descriptors. Its purpose is to give the team additional features to examine alongside the selected Dantas et al. measurements.

## Audio-only features: Chin et al.

**Chin et al. (2021), [Early recognition of a caller's emotion in out-of-hospital cardiac arrest dispatching: An artificial intelligence approach](https://doi.org/10.1016/j.resuscitation.2021.08.032)** extracted 12 MFCCs directly from audio and used them to classify caller emotional stability. MFCCs describe the distribution of sound energy across frequencies.

This offered a way to examine feature extraction with less dependence on transcription. I adapted the feature-extraction stage to **operator speech**, which also requires speaker separation. I retained original and noise-reduced versions to examine how preprocessing changes the features and speaker boundaries.

Some preprocessing and MFCC settings come from studies cited by Chin et al.; other settings, including mean pooling, are explicit implementation choices. The [method audit](support/experiments/qa1_audio_only/method_audit.json) records these decisions so the team can distinguish the published method from the adaptation.

Keeping both approaches allows comparison between interpretable voice measurements and a compact spectral representation. The transcript remains useful for wording, context, and word rate, while many acoustic measurements can be calculated directly from the waveform.

## QA labels

The local QA metadata contains **644 matched calls**, with only **one NO for item 4.1**, **zero NOs for items 4.2–4.6**, and **four NOs for item 4.7**. Evaluating a model's ability to detect failures across these targets would require more negative examples.

These measurements give us a starting point for analyzing the calls and exploring which voice features relate to the QA ratings.

## What the QA1 pilot produced

QA1 lasts **128.448 seconds**. The following results use the software's current operator/caller labels.

| Output | QA1 result | Significance |
| --- | --- | --- |
| Speaker timeline | Two detected voices; both known caller replies assigned to the caller-labeled voice | Supports the choice of Nemotron for the next extraction stage |
| Operator speech | 56.26 seconds of speech labeled as operator-only | Provides the intervals used for operator-specific analysis, before feature eligibility filters |
| Overlap | 2.74 seconds | Retained as an interaction measurement and excluded from individual voice features |
| Word alignment | 241 of 271 words assigned to a speaker | Preserves usable word/speaker links; 30 remain unresolved or ineligible |
| eGeMAPS | 88 values from each of 23 intervals across both voices | Adds a standardized feature table; all 23 intervals carry processing warnings that need investigation |
| MFCCs | Six sets of 12 values: original/processed audio for each voice and the whole call | Supports comparison of preprocessing and speaker selection |

The original-audio approaches produced the same shared acoustic measurements using the same functions and matching speaker timelines. This demonstrated that those measurements could be obtained directly from audio in this implementation. Noise processing changed speaker activity over **3.00 seconds**; the benefit of those changes remains uncertain.

I still need to check that the speaker labels are correct throughout the call and that the voice measurements are reliable with this telephone audio. These checks will help determine which measurements to use when analyzing more calls.

## Saved implementation and outputs

| Material | Location |
| --- | --- |
| Model-comparison rationale and saved observations | [Remote experiment notes](support/experiments/remote_qa1/README.md) |
| Acoustic feature extraction | [Method and implementation](support/experiments/qa1_features/README.md) |
| Audio-only MFCC extraction | [Method and implementation](support/experiments/qa1_audio_only/README.md) |
| Speaker-level acoustic measurements | Local output: `support/data/09_qa1_features/run_002/speaker_features.csv` |
| eGeMAPS speaker summaries | Local output: `support/data/09_qa1_features/run_002/egemaps_speaker_medians.csv` |
| MFCC summaries | Local output: `support/data/10_qa1_audio_only/run_001/mfcc_12_vectors.csv` |
| Environment setup and execution | [Pipeline setup](support/docs/PIPELINE_SETUP.md) |

The team's separate statistics notebook uses 642 calls. The difference from the local 644-call metadata is recorded in the [cohort notes](support/docs/COHORT_NOTES.md) for reconciliation before combining results.
