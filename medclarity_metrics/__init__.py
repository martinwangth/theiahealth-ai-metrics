"""HSA segmentation/scoring evaluation metrics library.

Modules
-------
agaston         : vendored authoritative Agatston scoring (calcium_metrics.py).
agatston_eval   : drives agaston.py to compute per-case GT/pred Agatston scores.
segmentation    : mask-based metrics (CAC multiclass/binary Dice, EAT volume).
stats           : shared statistics (Dice, ICC(2,1), Cohen's kappa, CIs).
strata          : stratification + ID/category helpers and constants.
dataio          : meta.csv loading and the series-UID <-> PD link.
cac, eat        : the two end-to-end evaluation pipelines (run via ../run.py).
dataset_csv     : submission-ready stratified / demographics / confusion CSVs.
sample_size     : pre-trial sample-size calculations reproducing CIP T15-T19.
acceptance      : post-trial PASS/FAIL evaluation against CIP P615-P623.
"""
