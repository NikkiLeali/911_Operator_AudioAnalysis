"""Whole-call acoustic profiles. Only aggregate results are displayed by the notebooks."""
from itertools import combinations
from pathlib import Path
import re

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "data"
ITEMS = [f"qa_4_{i}" for i in range(1, 8)]
FLAGS = ["speaker_assignment_error", "general_error_flag", "validation_error_flag"]
DESCRIPTORS = ["f0", "loudness", "jitter", "shimmer", "hnr"]
FAMILIES = {"Pitch": [], "Loudness": [], "Voice quality": []}

# Order matters. A pooled median takes precedence over a range or a turn summary.
for prefix, group, descriptor in [
    ("f0", "Pitch", "F0semitoneFrom27.5Hz_sma3nz"),
    ("loudness", "Loudness", "loudness_sma3"),
]:
    FAMILIES[group] = [
        f"{prefix}_pooled_median", f"{prefix}_pooled_p90_p10",
        f"{prefix}_within_turn_p90_p10_duration_weighted",
        f"turn_functional_{descriptor}_meanRisingSlope_duration_weighted",
        f"turn_functional_{descriptor}_meanFallingSlope_duration_weighted",
    ]
for prefix in DESCRIPTORS[2:]:
    FAMILIES["Voice quality"].extend([f"{prefix}_pooled_median", f"{prefix}_pooled_p90_p10"])

CANDIDATES = [name for names in FAMILIES.values() for name in names]
MINIMUM = {"speech_duration_sec": 10}
for prefix in DESCRIPTORS:
    MINIMUM[f"{prefix}_valid_frames"] = 200
    MINIMUM[f"{prefix}_valid_turns"] = 2
for name in CANDIDATES:
    if name.startswith("turn_functional_"):
        MINIMUM[name.removesuffix("_duration_weighted") + "_valid_turns"] = 2


def supported(rows):
    """Require valid operator speech and enough observations for all 16 measures."""
    values = rows[CANDIDATES].apply(pd.to_numeric, errors="coerce")
    counts = rows[list(MINIMUM)].apply(pd.to_numeric, errors="coerce")
    return np.isfinite(values).all(axis=1) & counts.ge(pd.Series(MINIMUM)).all(axis=1)


def _read(path, columns):
    frame = pd.read_csv(path, usecols=lambda c: c in columns or c == "call_id",
                        dtype=str, keep_default_na=False)
    frame["call_id"] = frame["call_id"].str.strip()
    if frame.call_id.eq("").any() or frame.call_id.duplicated().any():
        raise ValueError("Expected one record per nonempty call ID")
    return frame.set_index("call_id")


def eligible_calls(path):
    fields = {"operator_id", "assignment_source", "diarization_label_check",
              *FLAGS, *CANDIDATES, *MINIMUM}
    frame = _read(path, fields)
    errors = pd.concat([~frame[c].str.strip().str.lower().isin(["", "no", "false", "0"])
                        for c in FLAGS], axis=1).any(axis=1)
    valid = (~errors & frame.operator_id.str.strip().ne("")
             & frame.assignment_source.isin(["manual", "automatic"])
             & frame.diarization_label_check.eq("label_present") & supported(frame))
    result = frame.loc[valid, ["operator_id", *CANDIDATES]].copy()
    result[CANDIDATES] = result[CANDIDATES].astype(float)
    return result


def read_types(folder, ids):
    """Extract just item 1.2 locally when the team's QA export omits it."""
    import pdfplumber

    wanted = set(ids)
    codes = {}
    for path in Path(folder).glob("*.[pP][dD][fF]"):
        name = re.fullmatch(r"(?:QA\s*)?(\d+)(?:_QA)?", path.stem, re.I)
        if not name or name[1] not in wanted:
            continue
        if name[1] in codes:
            raise ValueError("More than one QA form for a call")
        with pdfplumber.open(path) as pdf:
            page = pdf.pages[0].extract_text(x_tolerance=1) or ""
        match = re.search(r"(?im)^[ \t]*1\.2[ \t]+Call[ \t]*Type[ \t]*([^\n]*)", page)
        if match:
            codes[name[1]] = match[1].strip()
    return pd.Series(codes, dtype=str)


def read_qa(path, ids, forms=None):
    """Accept qa_data.csv or the compact QA table. Discard all unrelated fields."""
    aliases = {f"q4_{i}_answer": f"qa_4_{i}" for i in range(1, 8)}
    aliases.update(points_earned="total_score", points_possible="total_maximum",
                   total_score_pct="score_percent")
    table = _read(path, {*aliases, *aliases.values(), "call_type"})
    table = table.rename(columns={k: v for k, v in aliases.items() if v not in table})
    table = table.reindex(ids)
    if not set(ITEMS).issubset(table):
        raise ValueError("QA items 4.1 through 4.7 are required")
    if "call_type" not in table:
        if forms is None or not Path(forms).is_dir():
            raise ValueError("Provide item 1.2 as call_type or supply the local QA forms folder")
        table["call_type"] = read_types(forms, ids)
    for name in [*ITEMS, "call_type"]:
        table[name] = table[name].fillna("").str.strip().str.upper()
    table.loc[table.call_type.isin(["N/A", "UNKNOWN", "NAN"]), "call_type"] = ""
    if not table.call_type.ne("").any():
        raise ValueError("No recorded call types found. Check item 1.2 and the call IDs.")
    numeric = table.reindex(columns=["total_score", "total_maximum", "score_percent"]).apply(
        pd.to_numeric, errors="coerce")
    score = 100 * numeric.total_score / numeric.total_maximum.where(numeric.total_maximum > 0)
    table["percent"] = score.fillna(numeric.score_percent)
    if not table.percent.notna().any():
        raise ValueError("No usable QA scores. Check points or total_score_pct.")
    return table[["call_type", "percent", *ITEMS]]


def select_features(frame, threshold=0.90):
    """Screen only within families. Both cutoffs must hold against the same retained feature."""
    x = frame[CANDIDATES]
    if not np.isfinite(x).all().all() or not x.std().gt(0).all():
        raise ValueError("All candidate columns must be finite and vary across calls")
    linear, ranked = x.corr(), x.rank().corr()  # Pearson and Spearman with average ranks for ties
    audit = []
    for family, names in FAMILIES.items():
        kept = []
        for name in names:
            other = next((k for k in kept if abs(linear.at[name, k]) >= threshold
                          and abs(ranked.at[name, k]) >= threshold), None)
            if other is None:
                kept.append(name)
            audit.append({"feature": name, "family": family, "keep": other is None,
                          "represented_by": other,
                          "pearson": linear.at[name, other] if other else np.nan,
                          "spearman": ranked.at[name, other] if other else np.nan})
    return pd.DataFrame(audit).set_index("feature")


def fit_reference(calls, audit):
    x = calls[audit.index[audit.keep]]
    return pd.DataFrame({"reference_mean": x.mean(), "reference_sd": x.std(ddof=1),
                         "n_reference_calls": len(calls)})


def standardize(rows, reference):
    if not reference.index.is_unique or not reference.reference_sd.gt(0).all():
        raise ValueError("Expected one positive scale per measurement")
    z = (rows[reference.index] - reference.reference_mean) / reference.reference_sd
    if not np.isfinite(z).all().all():
        raise ValueError("Invalid profile or reference values")
    return z


def matched_pairs(calls, qa, z):
    """One row per unordered pair. Keep QA-only matches for the first comparison."""
    if not calls.index.equals(z.index) or not calls.index.is_unique:
        raise ValueError("Profiles must align with the call index")
    meta = qa.reindex(calls.index)
    valid = meta[ITEMS].isin(["YES", "NO", "N/A"]).all(axis=1) & meta.percent.between(0, 100)
    indices = [pair for _, group in meta.loc[valid].groupby(ITEMS)
               for pair in combinations(group.index, 2)]
    pairs = pd.DataFrame(indices, columns=["a", "b"])
    delta = pairs.a.map(meta.percent) - pairs.b.map(meta.percent)
    pairs = pairs.loc[delta.abs() <= 1 + 1e-10].reset_index(drop=True)
    a, b = pairs.a, pairs.b
    code = a.map(meta.call_type)
    pairs["type"] = code.where(code.ne("") & code.eq(b.map(meta.call_type)), "")
    pairs["same"] = a.map(calls.operator_id).eq(b.map(calls.operator_id))
    pairs["distance"] = np.linalg.norm(z.loc[a].to_numpy() - z.loc[b].to_numpy(), axis=1)
    return pairs


def summary(pairs):
    result = []
    for rule, group in [("QA", pairs), ("QA and call type", pairs[pairs.type.ne("")])]:
        for same in (True, False):
            distances = group.loc[group.same.eq(same), "distance"]
            q1, median, q3 = distances.quantile([.25, .50, .75])
            result.append([rule, "Same" if same else "Different", len(distances),
                           median, q1, q3, q3 - q1])
    return pd.DataFrame(result, columns=["Matched on", "Operator", "Pairs", "Median", "Q1", "Q3", "IQR"])


def type_check(pairs):
    by_type = pairs[pairs.type.ne("")].groupby(["type", "same"]).distance
    medians = by_type.median().unstack().reindex(columns=[True, False]).dropna()
    counts = by_type.size().unstack().reindex(index=medians.index, columns=[True, False])
    return {"Shared types": len(medians),
            "Lower median for same operator": int((medians[True] < medians[False]).sum()),
            "One same-operator pair": int(counts[True].eq(1).sum())}


def cohort(features=DATA / "06_acoustic_features/call_level_features.csv",
           qa_path=DATA / "05_descriptive_stats/qa_data.csv", forms=DATA / "00_qa"):
    calls = eligible_calls(features)
    qa = read_qa(qa_path, calls.index, forms)
    audit = select_features(calls)
    reference = fit_reference(calls, audit)
    z = standardize(calls, reference)
    return calls, qa, audit, reference, z, matched_pairs(calls, qa, z)
