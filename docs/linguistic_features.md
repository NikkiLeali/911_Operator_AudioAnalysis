# Linguistic Features

`notebooks/linguistic_semantic_features.ipynb` covers linguistic feature extraction

It uses operator speech through the call (operator sections from aligned transcripts  (data/04...)with the operator identified by the finalized speaker roles (data/07...). 

Text is processed locally with spaCy (POS tags, lemmas, sentence boundaries) and the NRC VAD Lexicon.

## Features

| Feature | What it measures | How |
|---|---|---|
| `mattr` | lexical diversity | moving-average type-token ratio over 50-word windows (Covington and McFall, 2010) |
| `utterance_length_mean`, `utterance_length_std` | utterance length | words per utterance (spaCy sentence) |
| `lexical_density` | information density | share of content words (nouns, verbs, adjectives, adverbs) from spaCy POS tags (Ure, 1971) |
| `valence_mean`, `valence_std` | emotional valence (unpleasant to pleasant) | NRC VAD ratings of content words (Mohammad, 2018) |
| `arousal_mean`, `arousal_std` | emotional arousal (calm to excited) | NRC VAD ratings of content words |

Features are empty when min requirements aren't met:
- MATTR and lexical density: 50 operator words
- Utterance length: 5 utterances
- Valence and arousal: 20 lexicon-matched content words

## Outputs

Saved to `data/05_descriptive_stats/` (pilot runs add `_pilot` to the file names).

There are two output files
1. `linguistic_features.csv` contains the eight linguistic and semantic features extracted for each eligible call
2. `linguistic_diagnostics.csv` contains supporting information, such as word counts, lexicon coverage, and extraction status, for feature quality
