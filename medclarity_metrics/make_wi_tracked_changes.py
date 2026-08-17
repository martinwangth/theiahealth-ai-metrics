"""Apply the new Work Instruction content into the company WI template as
Word track-changes (w:ins / w:del). The placeholder text under each template
section is replaced with the corresponding section body from the staged WI
markdown.

Multi-paragraph section bodies are inserted as a sequence of tracked
insertions after the placeholder; the placeholder paragraph itself becomes a
tracked deletion.

Author: Tan Yuan Yu David.
"""

from __future__ import annotations

import copy
from datetime import datetime, timezone
from pathlib import Path

import docx
from docx.oxml.ns import qn
from lxml import etree

AUTHOR = "Tan Yuan Yu David"
DATE = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"

_rev = [2000]


def _next_id() -> str:
    _rev[0] += 1
    return str(_rev[0])


def _new_run(text: str) -> etree._Element:
    r = etree.Element(qn("w:r"))
    t = etree.SubElement(r, qn("w:t"))
    t.set(qn("xml:space"), "preserve")
    t.text = text
    return r


def _wrap_ins(*children) -> etree._Element:
    el = etree.Element(qn("w:ins"))
    el.set(qn("w:id"), _next_id())
    el.set(qn("w:author"), AUTHOR)
    el.set(qn("w:date"), DATE)
    for c in children:
        el.append(c)
    return el


def _wrap_del(*children) -> etree._Element:
    el = etree.Element(qn("w:del"))
    el.set(qn("w:id"), _next_id())
    el.set(qn("w:author"), AUTHOR)
    el.set(qn("w:date"), DATE)
    for c in children:
        el.append(c)
    return el


def _paragraph_runs(p) -> list[etree._Element]:
    return [c for c in p._p.iterchildren() if c.tag == qn("w:r")]


def replace_paragraph_text(p, new_text: str) -> None:
    """In-paragraph tracked replacement (delete every run, insert new text)."""
    for r in _paragraph_runs(p):
        for t in r.findall(qn("w:t")):
            dt = etree.SubElement(r, qn("w:delText"))
            dt.set(qn("xml:space"), "preserve")
            dt.text = t.text
            r.remove(t)
        wdel = etree.Element(qn("w:del"))
        wdel.set(qn("w:id"), _next_id())
        wdel.set(qn("w:author"), AUTHOR)
        wdel.set(qn("w:date"), DATE)
        r.addprevious(wdel)
        wdel.append(r)
    p._p.append(_wrap_ins(_new_run(new_text)))


def insert_paragraph_after(anchor_p, new_text: str) -> None:
    """Insert a new paragraph after anchor_p with the paragraph mark + runs
    marked as tracked insertions."""
    new_p = etree.Element(qn("w:p"))
    ppr = etree.SubElement(new_p, qn("w:pPr"))
    rpr = etree.SubElement(ppr, qn("w:rPr"))
    ins_mark = etree.SubElement(rpr, qn("w:ins"))
    ins_mark.set(qn("w:id"), _next_id())
    ins_mark.set(qn("w:author"), AUTHOR)
    ins_mark.set(qn("w:date"), DATE)
    new_p.append(_wrap_ins(_new_run(new_text)))
    anchor_p._p.addnext(new_p)
    return new_p


# --------------------------------------------------------------------------- #
# Section bodies; each is a list of paragraphs that should replace the
# placeholder under the matching template heading.
# --------------------------------------------------------------------------- #
SECTIONS: dict[str, tuple[str, list[str]]] = {
    # placeholder text -> (heading_anchor, list of replacement paragraphs)
    "The purpose of this document is to describe:-": (
        "PURPOSE",
        [
            "The purpose of this document is to describe the reproducible procedure a qualified "
            "analyst must follow to produce the statistical results referenced in Section 6.10 of "
            "FM-PR-73000-042 rev00 Clinical Investigation Plan (CIP) for the MedClarity software's "
            "CAC and EAT AI models, using the validated medclarity-metrics analysis package.",
        ],
    ),
    "This procedure is applicable to": (
        "SCOPE",
        [
            "This procedure is applicable to the analytical-validation and reader-study Phase-1 "
            "datasets for the MedClarity software, covering the Coronary Artery Calcium (CAC) "
            "multi-class segmentation, total Agatston score and CAC-DRS category endpoints; and "
            "the Epicardial Adipose Tissue (EAT) binary segmentation and volume (cm³) endpoints. "
            "The instruction applies to every analyst performing primary or secondary endpoint "
            "analysis listed in CIP Section 6.10.",
        ],
    ),
}

# Each placeholder paragraph that is the FIRST 'Example…' under a specific
# preceding heading. We disambiguate by the heading-before-it.
EXAMPLES_BY_PRECEDING_HEADING: dict[str, list[str]] = {
    "ABBREVIATIONS/DEFINITIONS": [
        "Abbreviations used in this document: AI = Artificial Intelligence (MedClarity software "
        "output); CAC = Coronary Artery Calcium; CAC-DRS = SCCT 4-level total-Agatston category "
        "(0 / 1–99 / 100–299 / ≥ 300); CI = Confidence Interval; CIP = Clinical Investigation Plan; "
        "CIR = Clinical Investigation Report; EAT = Epicardial Adipose Tissue; GT = ground-truth "
        "annotation (consensus of trained readers); ICC(2,1) = two-way random-effects, "
        "absolute-agreement, single-rater intraclass correlation (≡ ICC(A,1), McGraw & Wong 1996); "
        "LB = Lower Bound of a confidence interval; LM / LAD / LCX / RCA = Left Main / Left "
        "Anterior Descending / Left Circumflex / Right Coronary Artery; Per-case statistic = "
        "scalar computed independently per case, then summarised across cases (mean ± t-CI, SD); "
        "Per-lesion statistic = scalar computed per labelled connected component of the binary "
        "GT foreground; Pooled statistic = scalar computed once from the union of all voxels / "
        "paired scores; Pred = MedClarity prediction (NIfTI mask + derived Agatston); "
        "WI = Work Instruction.",
    ],
    "REFERENCE DOCUMENTS": [
        "Reference documents: FM-PR-73000-042 rev00; Clinical Investigation Plan (CIP), §6.3 "
        "(Sample size), §6.10 (Analytical Procedures), Table T12 (Equipment & Software). "
        "medclarity-metrics/CHANGES.md; change log of the analysis package supporting this WI. "
        "medclarity-metrics/README.md; package overview and data-layout requirements. "
        "CIP_corrections_full_diff.md; staged CIP edits backing this WI. "
        "DATASE_4_xls_edits.md; dataset spreadsheet regeneration instructions. "
        "McGraw & Wong (1996); Forming Inferences About Some Intraclass Correlation Coefficients, "
        "Psychological Methods. Walter, Eliasziw & Donner (1998); Sample-size and optimal designs "
        "for reliability studies, Statistics in Medicine. Donner & Eliasziw (1992); A "
        "goodness-of-fit approach to inference procedures for the kappa statistic, Statistics in "
        "Medicine. Cantor (1996); Sample-size calculations for Cohen's kappa, Psychological "
        "Methods (cross-check / Wald-variance alternative to Donner & Eliasziw).",
    ],
    "EQUIPMENT & MATERIAL USE": [
        "Software and configuration required to execute this WI: Python 3.13+ interpreter; uv "
        "package manager (latest stable, used to enforce uv.lock pinning); medclarity-metrics analysis "
        "package (tagged release, e.g. hsa-submission-v1, source-controlled in git with the rev "
        "recorded in Output/run_manifest.json); Python dependencies pinned by uv.lock; numpy, "
        "pandas, scipy, scikit-learn, pingouin, matplotlib, nibabel, pydicom, tqdm (versions "
        "captured per run in Output/run_manifest.json); the vendored Agatston scorer "
        "medclarity_metrics/agaston.py, verbatim from theiahealth-compute/calcium_metrics.py and regression-"
        "tested in upstream theiahealth-compute/tests/.",
        "Input data layout (populated by map_dcm.py before running this WI): "
        "Data/<modality>/image_dcm/<series_uid>/*.dcm (CAC Agatston only); "
        "Data/<modality>/gt_nrrd/<series_uid>.nrrd or "
        "Data/<modality>/gt_nii/<series_uid>.nii.gz (ground-truth masks); "
        "Data/<modality>/pred_dcmseg/<series_uid>.dcm or .nii.gz, or "
        "Data/<modality>/pred_niigz/<series_uid>.nii.gz; "
        "Data/<modality>/meta.csv (demographics + GT_*/PRED_* + SeriesUID). meta.csv must contain "
        "ID, SeriesUID, Sex, Age, Race, Center, Scanner, GT_*, PRED_*. The pipeline aborts with a "
        "clear error if SeriesUID is missing or non-unique.",
    ],
    "WORKPLACE SAFETY & HEALTH": [
        "This is a desk-based data-analysis activity performed on a standard workstation. No "
        "physical hazards. The analyst shall comply with the organisation's data-handling, "
        "patient-privacy and screen-time policies. De-identification of CT data is the "
        "responsibility of the upstream provider (NHCS / DxD Hub) and is verified at the "
        "data-ingest step, not in this WI.",
    ],
    "PROCEDURE / INSTRUCTIONS": [
        "Step 1 - Bootstrap the environment: change directory into the medclarity-metrics repository "
        "and run 'uv sync' (idempotent; pins per uv.lock).",
        "Step 2 - Run the regression test suite. Fifty-six tests pin the CIP-anchored sample "
        "sizes, the acceptance thresholds, the dataset CSV schemas, the per-lesion "
        "vessel-label kappa behaviour, and the vendored Agatston scorer: 'uv run pytest "
        "tests/' must report 56 / 56 passing. Any failure means a CIP-anchored value has "
        "drifted; reconcile before continuing.",
        "Step 3 - Reproduce the CIP sample-size table (pre-trial): 'uv run python -m "
        "medclarity_metrics.sample_size'. Cross-check the per-endpoint n against CIP Tables T15–T19. The "
        "current build reproduces the acceptance-aligned endpoint values (CAC DICE 335, CAC vessel-label "
        "Kappa 280, Total Agatston ICC 83, EAT DICE 5, EAT volume ICC 83). The CAC vessel-label "
        "kappa uses the Donner & Eliasziw (1992) χ² goodness-of-fit framework "
        "(sample_size_kappa(..., method=\"donner_eliasziw\")); Cantor (1996) Wald variance is "
        "preserved as method=\"cantor\" and returns 363 as a conservative cross-check.",
        "Step 4 - Run both pipelines end-to-end: 'uv run python run.py' (CAC + EAT), or per "
        "modality 'uv run python run.py cac' or 'uv run python run.py eat'.",
        "Step 5 - Inspect the outputs in Output/: run_manifest.json (UTC timestamp, git rev, "
        "package versions); acceptance_summary.csv (one row per primary endpoint with PASS/FAIL); "
        "per-modality data/ (raw per-case + stratified CSVs including per_case_segmentation, "
        "per_case_agatston, per_case_lesions, stratified_metrics, confusion_matrix, "
        "multiclass_prf, lesion_confusion_matrix, lesion_kappa_summary, "
        "severity_confusion_matrix, severity_prf, agatston_icc and agatston_bland_altman); "
        "plots/ (Agatston scatter and Bland-Altman for CAC; EAT regression, Bland-Altman and "
        "volume distribution); EAT data/ includes regression_summary and bland_altman; "
        "md/<modality>_report.md (human-readable summary); dataset/ "
        "(submission-ready stratified, study_totals, demographics, voxel_confusion and "
        "severity_confusion CSVs).",
        "Step 6 - Map outputs to CIP endpoints. CAC segmentation DICE (CIP P258); per-case mean "
        "Dice + 95% t-CI via medclarity_metrics/stats.py::mean_ci_t. CAC vessel-label Kappa per-lesion (CIP "
        "P259); pooled categorical kappa + bootstrap 95% CI/SE and p-value via medclarity_metrics/lesions.py::lesion_vessel_kappa_summary. "
        "Total Agatston ICC (CIP P270); ICC(2,1) absolute agreement via medclarity_metrics/stats.py::icc_2_1. "
        "EAT segmentation DICE (CIP P277) and EAT volume ICC (CIP P278); analogous to the CAC "
        "equivalents. Secondary endpoints (CIP P282–P292) are computed in cac.py / eat.py "
        "reporting helpers, including multiclass_prf, bland_altman and regression_summary outputs.",
        "Step 7 - Acceptance evaluation. run.py writes Output/acceptance_summary.csv with one "
        "row per primary endpoint (endpoint, point, lo, hi, threshold, passed, rationale) and "
        "prints a PASS / FAIL line per endpoint plus a study-level 'Study PASS: True|False' "
        "(CIP P224: study passes only if all primary endpoints pass). If any row is "
        "passed = False, raise a deviation per CIP §8 before proceeding to reporting.",
        "Step 8 - Verification checks (sign-off prerequisites): (1) Pipeline exit status is "
        "success with 'processed N cases (skipped 0)' for both CAC segmentation and EAT. "
        "(2) per-case CSV row counts equal meta.csv row counts. (3) No NaN in the Total row of "
        "any dataset_*_stratified.csv. (4) Headline values match across study_totals.csv, "
        "stratified.csv ALL/Total row, and md/<modality>_report.md. (5) Voxel confusion matrix "
        "rows sum to per-class GT voxel totals. (6) CAC-DRS severity confusion total equals the "
        "number of CAC cases with finite GT and Pred severity. (7) All plot artefacts present. "
        "(8) Deterministic re-run: two consecutive run.py invocations produce byte-identical "
        "dataset_*.csv (bootstrap kappa CI uses a fixed seed). (9) uv run pytest tests/ reports "
        "56 / 56 passing. (10) Output/run_manifest.json exists and its git_rev matches the "
        "tagged release used for the submission.",
        "Step 9 - Reporting. (1) Paste each dataset_*.csv (no hand edits) into the matching "
        "sheet of the submission spreadsheet; see DATASE_4_xls_edits.md for the sheet-to-CSV "
        "mapping. (2) Copy dataset_<modality>_demographics.csv into the Subjects section of the "
        "CIR (CIP §5.6 readout). (3) Quote headline ICC / Dice / Kappa figures into CIR §7 "
        "directly from Output/acceptance_summary.csv; do not round again. (4) Reproduce the "
        "study-PASS / FAIL verdict from Output/acceptance_summary.csv.",
    ],
    "APPENDICES": [
        "Appendix A; Sample-size justification (CIP §6.3, Tables T15–T19). Five primary "
        "endpoints with pre-specified acceptance hypotheses: CAC DICE mean > 0.85 and LB > 0.80 "
        "(medclarity_metrics/stats.py::mean_ci_t); CAC vessel-label Kappa point > 0.80 and LB > 0.75 "
        "(medclarity_metrics/lesions.py::lesion_vessel_kappa); Total Agatston ICC point > 0.95 and LB > 0.90 "
        "(medclarity_metrics/stats.py::icc_2_1); EAT DICE mean > 0.85 and LB > 0.80; EAT volume ICC point > 0.95 and LB > 0.90. The study "
        "passes only if all five endpoints pass (CIP P224); the combined verdict is computed "
        "automatically by medclarity_metrics/acceptance.py::study_passed. Reproducing the CIP n by formula: "
        "CAC DICE n = 335 (exactly matches CIP T15); CAC Kappa n = 280 via the Donner & "
        "Eliasziw (1992) χ² goodness-of-fit framework, method=\"donner_eliasziw\" (exactly "
        "matches CIP T16 / P188 to ⌈λ*/Δ²⌉ rounding); the Cantor (1996) Wald variance is "
        "preserved as method=\"cantor\" and returns 363 as a conservative cross-check; Total "
        "Agatston ICC n = 83 (exactly matches CIP T17 via Walter-Eliasziw-Donner 1998 "
        "Fisher-z); EAT DICE n = 5 (acceptance-null design for CIP T18); EAT volume ICC n = 83 (matches CIP "
        "T19).",
        "Appendix B; Code-audit findings (status against the implemented code). All Bug and "
        "Risk items have been fixed in the repository; see medclarity-metrics/CHANGES.md for the diff. "
        "F1 (Risk, strata.py::normalize_race collapsed missing race into 'Others'); Fixed: now "
        "returns NaN for missing values. F2 (Bug, cac.py::stratified_metrics gated kappa on "
        "n ≥ 1); Fixed: gate tightened to ≥ 2 non-null severities. F3 (Risk, t-CI exceeds "
        "[0, 1] for bounded statistics); Open, needs a CIP wording change. F6 (Risk, load_meta "
        "did not validate SeriesUID uniqueness); Fixed. F7 (Risk, NaN PRF formatting in CAC "
        "report); Fixed. F8 (Style, eat.py mutated meta in place); Fixed via .copy(). F10 "
        "(Risk, eat_per_case_metrics used GT zooms only); Fixed: raises a hard QC failure for "
        "mismatched GT vs Pred voxel zooms. F11 (Bug, vessel-label kappa was per-voxel not per-lesion per "
        "CIP P79/P183); Fixed: new medclarity_metrics/lesions.py implements per-lesion categorical kappa "
        "with bootstrap 95% CI, bootstrap SE and p-value; cohort kappa moved from 0.8705 (FAIL) to 0.9275 (PASS). "
        "Audit A1-A5 secondary-reporting gaps are fixed by regression_summary, bland_altman, "
        "multiclass_prf, lesion_kappa_summary and Unknown demographic output rows.",
    ],
    "RECORDS STORAGE LOCATION": [
        "Records produced by this procedure are version-controlled in git and retained as "
        "follows: source code and tests in the medclarity-metrics repository (tagged release captured "
        "in Output/run_manifest.json per run); per-run statistical artefacts in "
        "medclarity-metrics/Output/ (CSVs, plots, JSON manifest, markdown report), archived alongside "
        "the Clinical Investigation Report; the submission-spreadsheet workbook per QMS document "
        "control.",
    ],
}


def find_paragraph_with(doc, needle: str, after_heading: str | None = None):
    """Locate the paragraph whose stripped text contains `needle`. If
    `after_heading` is given, prefer the first match whose preceding non-empty
    paragraph contains that heading text.
    """
    paragraphs = doc.paragraphs
    if after_heading is None:
        for p in paragraphs:
            if needle in p.text:
                return p
        return None
    # Walk paragraphs; track the most recent heading-like text seen.
    last_heading = ""
    for p in paragraphs:
        try:
            t = (p.text or "").strip()
        except Exception:
            continue
        if t and t.upper() == t and len(t) < 80:
            last_heading = t
        if needle in (p.text or "") and after_heading in last_heading:
            return p
    return None


def main():
    src = Path(
        "/home/davidtyy/src/src-projects/theiahealth/hsa-submission-original/"
        "WI template - unlocked.docx"
    )
    out = Path(
        "/home/davidtyy/src/src-projects/theiahealth/hsa-submission-original-edited/"
        "WI - medclarity-metrics analysis (from template).docx"
    )
    out.parent.mkdir(parents=True, exist_ok=True)

    doc = docx.Document(str(src))

    # First pass: replace the two unambiguous placeholders.
    applied = 0
    for placeholder, (_heading, body) in SECTIONS.items():
        p = find_paragraph_with(doc, placeholder)
        if p is None:
            print(f"  ! placeholder not found: {placeholder!r}")
            continue
        # Replace the first paragraph in-place with the first body line; insert
        # additional body lines as new paragraphs after.
        replace_paragraph_text(p, body[0])
        anchor_el = p._p
        for extra in body[1:]:
            new_p = etree.Element(qn("w:p"))
            ppr = etree.SubElement(new_p, qn("w:pPr"))
            rpr = etree.SubElement(ppr, qn("w:rPr"))
            ins_mark = etree.SubElement(rpr, qn("w:ins"))
            ins_mark.set(qn("w:id"), _next_id())
            ins_mark.set(qn("w:author"), AUTHOR)
            ins_mark.set(qn("w:date"), DATE)
            new_p.append(_wrap_ins(_new_run(extra)))
            anchor_el.addnext(new_p)
            anchor_el = new_p
        applied += 1

    # Second pass: each "Example…" placeholder, disambiguated by its preceding
    # heading.
    for heading, body in EXAMPLES_BY_PRECEDING_HEADING.items():
        p = find_paragraph_with(doc, "Example", after_heading=heading)
        if p is None:
            print(f"  ! example placeholder not found under heading: {heading!r}")
            continue
        replace_paragraph_text(p, body[0])
        anchor_el = p._p
        for extra in body[1:]:
            new_p = etree.Element(qn("w:p"))
            ppr = etree.SubElement(new_p, qn("w:pPr"))
            rpr = etree.SubElement(ppr, qn("w:rPr"))
            ins_mark = etree.SubElement(rpr, qn("w:ins"))
            ins_mark.set(qn("w:id"), _next_id())
            ins_mark.set(qn("w:author"), AUTHOR)
            ins_mark.set(qn("w:date"), DATE)
            new_p.append(_wrap_ins(_new_run(extra)))
            anchor_el.addnext(new_p)
            anchor_el = new_p
        applied += 1

    doc.save(str(out))
    print(f"Applied {applied} section replacements.")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
