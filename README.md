# medclarity-metrics

Evaluation metrics for the MedClarity **CAC** (coronary artery calcium) and
**EAT** (epicardial adipose tissue) segmentation models.

## Data layout

```
Data/<modality>/                 # modality = cac | eat
    image_dcm/<series_uid>/*.dcm  # DICOM CT series (CAC Agatston only)
    gt_nrrd/<series_uid>.nrrd     # Slicer NRRD ground-truth masks
    gt_nii/<series_uid>.nii.gz    # NIfTI ground-truth masks
    pred_dcmseg/<series_uid>.dcm     # raw DICOM-SEG prediction
    pred_dcmseg/<series_uid>.nii.gz  # or DICOM-SEG-derived NIfTI mask
    pred_niigz/<series_uid>.nii.gz
    meta.csv                      # demographics + GT_*/PRED_* + SeriesUID column
    mapping.json                  # AUXILIARY (map_dcm.py output); not read by the pipelines
```

Files/folders are named by **SeriesInstanceUID**. The pipelines derive everything
from the canonical inputs — `meta.csv`, `image_dcm/`, one GT mask folder, and
one prediction mask folder — joining metadata to the masks on the `SeriesUID`
column. If not specified, GT resolves in priority order `gt_nrrd`, then
`gt_nii`; prediction resolves in priority order `pred_dcmseg`, then
`pred_niigz`. Raw DICOM-SEG masks in `pred_dcmseg/` are decoded against the
matching `image_dcm/<series_uid>/` CT series at load time. `mapping.json` is an
auxiliary artifact of `map_dcm.py`; it can be deleted without affecting the
metrics.

## Run

```bash
uv run python run.py all --prepare-data --medclarity-dir /path/to/medclarity/export
uv run python run.py          # both pipelines
uv run python run.py cac      # CAC only
uv run python run.py eat      # EAT only
uv run python run.py --data-root Data2 --out-root Output2
```

Outputs are written to `Output/<modality>/` (`data/*.csv`, `plots/*.png`,
`md/<modality>_report.md`, `dataset/*.csv` for submission-ready tables) plus a
top-level `Output/acceptance_summary.csv` produced when both pipelines are run.
Per-pipeline path overrides (`--gt-dir`, `--pred-dir`, `--dcm-root`,
`--info-csv`, `--out-dir`) require selecting a single pipeline.

### Submission helpers

```bash
uv run python -m medclarity_metrics.sample_size   # reproduces CIP Tables T15-T19
cat Output/acceptance_summary.csv      # one row per primary endpoint after run.py
```

See `CHANGES.md` for the change log and
`../hsa-submission-original-office-md-edits/` for the staged edits to the
Clinical Investigation Plan and dataset spreadsheet.

## Library (`medclarity_metrics/`)

| Module | Responsibility |
| --- | --- |
| `agaston.py` | **Authoritative** Agatston scoring, vendored verbatim from `theiahealth-compute` (`calcium_metrics.py`). Single source of truth for calcium scores. |
| `agatston_eval.py` | Drives `agaston.py` to score GT and predicted masks against the DICOM CT. |
| `segmentation.py` | Mask-based metrics: CAC multiclass/binary Dice + voxel kappa; EAT volume/Dice. |
| `stats.py` | Dice, Cohen's kappa, ICC(2,1), t-based CIs, bootstrap kappa CI. |
| `strata.py` | Age/Race/Sex/CAC-DRS binning + constants. |
| `dataio.py` | `meta.csv` loading and the series-UID ↔ PD link. |
| `cac.py`, `eat.py` | End-to-end pipelines (metrics + plots + markdown report). |
| `dataset_csv.py` | Submission-ready stratified, totals, demographics, and confusion CSVs that mirror the dataset spreadsheet. |
| `sample_size.py` | Pre-specified sample-size calculations from CIP Tables T15-T19. |
| `acceptance.py` | Acceptance criterion PASS/FAIL evaluation per CIP P615-P623. |

### Agatston scoring (CAC)

CAC Agatston scores are **computed from the DICOM CT + masks** via `medclarity_metrics/agaston.py`
(2D slice-by-slice, 8-connectivity, density weighting factor, per-slice 3 mm thickness
correction) for **both** the GT and predicted masks — the CSV `GT_*/PRED_*` columns are
not used as the score source.

> **Orientation:** these nnU-Net masks align to the DICOM CT with `np.transpose(mask,
> (1, 0, 2))` (validated: reproduces the reference totals to corr > 0.999).
> `agaston.align_nifti_to_dicom()` was fixed locally to this transform — the upstream
> version additionally flipped axes 0 and 1 for its DICOM-SEG (R,A,S) masks, which
> zeroes these masks.
