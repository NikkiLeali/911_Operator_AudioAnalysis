# Dataset counts

The local QA preprocessing table contains 644 matched calls. The team's
[descriptive statistics notebook](https://github.com/NikkiLeali/911_Operator_AudioAnalysis/blob/d8d7cbde4cf36d0eb12276fc452b09dcd19ec806/notebooks/descriptive_stats.ipynb)
uses 642 calls. The included call IDs and parsing decisions need reconciliation
before combining these results.

The notebook's saved outputs report 75 operators, a mean overall QA score of
95.65%, a median of 100%, and 456 perfect scores (71.0%). These are saved team
results; the source CSV was not included in the inspected commit, so they have
not been independently recomputed here.

The notebook's final cell prints a different value labeled “Call-weighted mean.”
At that point, its `scores` variable contains question 4.8 scores from the
preceding loop. The 95.65% overall mean above comes from the earlier calculation
that explicitly uses `total_score_pct`.

Counts of full-credit scores can differ from counts of categorical YES/NO
answers. The seven target items in the local metadata have one NO for 4.1,
zero NOs for 4.2–4.6, and four NOs for 4.7.
