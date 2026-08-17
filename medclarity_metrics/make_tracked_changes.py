"""Apply CIP corrections as Word track-changes (w:ins / w:del).

Source corrections live in `hsa-submission-original-office-md-edits/
CIP_corrections_full_diff.md`. This script translates them into Word
revision markup so the regulator sees a clean diff in Review mode.

Author: Tan Yuan Yu David.
"""

from __future__ import annotations

import copy
import re
from datetime import datetime, timezone
from pathlib import Path

import docx
from docx.oxml.ns import qn
from lxml import etree

AUTHOR = "Tan Yuan Yu David"
DATE = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
NSMAP = {"w": W_NS}


_rev_id = [1000]


def next_id() -> str:
    _rev_id[0] += 1
    return str(_rev_id[0])


def _make_run(text: str, rpr=None) -> etree._Element:
    r = etree.SubElement(etree.Element(qn("w:placeholder")), qn("w:r"))
    if rpr is not None:
        r.append(copy.deepcopy(rpr))
    t = etree.SubElement(r, qn("w:t"))
    t.set(qn("xml:space"), "preserve")
    t.text = text
    return r


def _make_del_run(text: str, rpr=None) -> etree._Element:
    """A <w:r> whose <w:t> has been turned into <w:delText> for deletion."""
    r = etree.SubElement(etree.Element(qn("w:placeholder")), qn("w:r"))
    if rpr is not None:
        r.append(copy.deepcopy(rpr))
    t = etree.SubElement(r, qn("w:delText"))
    t.set(qn("xml:space"), "preserve")
    t.text = text
    return r


def _wrap_ins(*children) -> etree._Element:
    el = etree.Element(qn("w:ins"))
    el.set(qn("w:id"), next_id())
    el.set(qn("w:author"), AUTHOR)
    el.set(qn("w:date"), DATE)
    for c in children:
        el.append(c)
    return el


def _wrap_del(*children) -> etree._Element:
    el = etree.Element(qn("w:del"))
    el.set(qn("w:id"), next_id())
    el.set(qn("w:author"), AUTHOR)
    el.set(qn("w:date"), DATE)
    for c in children:
        el.append(c)
    return el


def _paragraph_text_runs(p) -> list[etree._Element]:
    """Return the <w:r> children of the paragraph, in document order."""
    return [child for child in p._p.iterchildren() if child.tag == qn("w:r")]


def _paragraph_first_rpr(p):
    """Return a copy of the rPr of the first run in the paragraph (or None)."""
    for r in _paragraph_text_runs(p):
        rpr = r.find(qn("w:rPr"))
        if rpr is not None:
            return rpr
    return None


def replace_paragraph_text(p, new_text: str) -> None:
    """Convert every run in `p` to a tracked deletion, then append a tracked
    insertion of `new_text` in the same paragraph.

    The paragraph mark is kept so existing numbering / list continuity is
    preserved; this is suitable for *in-paragraph* replacements (one
    paragraph in, one paragraph out).
    """
    rpr = _paragraph_first_rpr(p)
    # Step 1: wrap each run in <w:del> with its <w:t> converted to <w:delText>.
    original_runs = _paragraph_text_runs(p)
    for r in original_runs:
        # Convert <w:t> -> <w:delText>
        for t in r.findall(qn("w:t")):
            dt = etree.SubElement(r, qn("w:delText"))
            dt.set(qn("xml:space"), "preserve")
            dt.text = t.text
            r.remove(t)
        # Wrap this single run in a <w:del>
        wdel = etree.Element(qn("w:del"))
        wdel.set(qn("w:id"), next_id())
        wdel.set(qn("w:author"), AUTHOR)
        wdel.set(qn("w:date"), DATE)
        r.addprevious(wdel)
        wdel.append(r)
    # Step 2: append a new <w:ins> with the new text, preserving formatting.
    ins = _wrap_ins(_make_run(new_text, rpr=rpr))
    p._p.append(ins)


def insert_paragraph_after(anchor_p, new_text: str, style=None) -> None:
    """Add a new paragraph after `anchor_p` and mark it as a tracked insertion."""
    new_p = etree.SubElement(anchor_p._p.getparent(), qn("w:p"))
    # Move the new element to right after anchor_p
    anchor_p._p.addnext(new_p)
    if style is not None:
        ppr = etree.SubElement(new_p, qn("w:pPr"))
        pstyle = etree.SubElement(ppr, qn("w:pStyle"))
        pstyle.set(qn("w:val"), style)
    # Mark paragraph mark as inserted via pPr/rPr/w:ins
    ppr = new_p.find(qn("w:pPr"))
    if ppr is None:
        ppr = etree.SubElement(new_p, qn("w:pPr"))
        new_p.insert(0, ppr)
    rpr = etree.SubElement(ppr, qn("w:rPr"))
    ins_mark = etree.SubElement(rpr, qn("w:ins"))
    ins_mark.set(qn("w:id"), next_id())
    ins_mark.set(qn("w:author"), AUTHOR)
    ins_mark.set(qn("w:date"), DATE)
    # Append the inserted text
    ins = _wrap_ins(_make_run(new_text))
    new_p.append(ins)


# --------------------------------------------------------------------------- #
# Corrections list; derived verbatim from CIP_corrections_full_diff.md
# --------------------------------------------------------------------------- #
# Each entry: (substring_match, new_text). The script finds the paragraph
# whose stripped text starts with / contains the substring and applies an
# in-place tracked replacement.
CORRECTIONS: list[tuple[str, str]] = [
    # C1 - P175 CAC DICE analytical-validation values
    (
        "The known DICE agreement from model testing during analytical validation was 0.89 (95% CI: 0.84, 0.95)",
        "The known DICE agreement from model testing during analytical validation was 0.8927 "
        "(95% CI: 0.8374, 0.9481; SD across cases = 0.2488; n = 92). The following assumptions "
        "were used (the rounded values 0.89, [0.84, 0.95] and SD = 0.25 are the inputs to the "
        "sample-size formula and remain unchanged):",
    ),
    # C4 - P185 Kappa expected & analytical-validation values
    (
        "The expected Kappa was set to 0.90, based on the analytical validation performance of the MedClarity",
        "The expected Kappa was set to 0.90; a conservative target above the analytical-validation "
        "foreground-voxel kappa on the n = 92 single-centre cohort (0.8705, 95% t-CI "
        "[0.7959, 0.9450]). The reader-study cohort is expected to recover the higher kappa once "
        "the full inter-rater consensus is in place. The following assumptions were used. The "
        "sample-size formula is the Donner & Eliasziw (1992) χ² goodness-of-fit framework for "
        "two-rater categorical agreement (see §6.3 P186/P187):",
    ),
    # C7 - P188 Kappa headline n (confirms 280 via Donner & Eliasziw 1992)
    (
        "When there are 2 raters, with n = 280",
        "Under the Donner & Eliasziw (1992) χ² goodness-of-fit framework (see formula above), "
        "n = 280 cases yields ≥ 90% power (α = 0.05) to show non-inferiority of the AI "
        "vessel-label kappa to the pre-specified minimum acceptable threshold of 0.80, assuming "
        "an expected kappa of 0.90 and the category proportions LM / LAD / LCX / RCA of "
        "0.05 / 0.45 / 0.15 / 0.35. Worked numerator λ* ≈ 10.5074 and denominator ≈ 0.037593 give "
        "n = ⌈10.5074 / 0.037593⌉ = 280.",
    ),
    # C8 - P192 Agatston ICC analytical-validation values
    (
        "Based on the analytical validation performance of MedClarity (0.99, 95% CI 1.00,1.00)",
        "Based on the analytical validation performance of MedClarity on the n = 92 cohort "
        "(ICC(2,1) = 0.9995, two-sided 95% CI [1.0000, 1.0000]) and to ensure a conservative "
        "estimate for sample-size calculation that accounts for the wider variability anticipated "
        "under reader-study conditions, the expected ICC was set to 0.95.",
    ),
    # C10 - P203 EAT DICE analytical-validation values
    (
        "The known DICE agreement from model testing during analytical validation was 0.89 (95% CI: 0.88, 0.89)",
        "The known DICE agreement from model testing during analytical validation was 0.8928 "
        "(95% t-CI [0.8882, 0.8974]; SD across cases = 0.0267; n = 130). The following "
        "assumptions were used:",
    ),
    # C11 - P213 EAT volume ICC analytical-validation values
    (
        "Based on the analytical validation performance of MedClarity (0.98, 95% CI 0.97,0.99)",
        "Based on the analytical validation performance of MedClarity on the n = 130 cohort "
        "(ICC(2,1) = 0.9826, two-sided 95% CI [0.98, 0.99]) and to ensure a conservative "
        "estimate for sample-size calculation that accounts for variability under reader-study "
        "conditions, the expected ICC was set to 0.95.",
    ),
    # C13 - P222 Total study size (WITHDRAWN; original CIP figures stand).
    # Once C7 reverts the kappa endpoint to n = 280 (Donner & Eliasziw 1992),
    # the CAC DICE endpoint at n = 335 is the driving endpoint and the
    # original CIP buffer 380 is internally consistent. No tracked-change
    # tuple is emitted for C13.
    # C14 - P248 §6.10 opener (de-SPSS)
    (
        "All statistical analyses will be performed using IBM SPSS Statistical software",
        "All statistical analyses will be performed using validated open-source statistical "
        "software, driven by the version-controlled analysis package referenced in Section 5.7 "
        "(Equipment and Software Used, T12R7). Software versions are pinned for reproducibility, "
        "and run logs are retained per the equipment-and-software qualification process. The "
        "analysis will be conducted in accordance with this Clinical Investigation Plan (CIP), "
        "applicable regulatory requirements, and recognised statistical standards.",
    ),
    # C15 - P260 vessel-label kappa procedure (per-lesion methodology)
    (
        "Analysis will be conducted in SPSS via cross-tabulation procedures",
        "Analysis will be conducted per calcified lesion, not per voxel. For each case, calcified "
        "lesions are extracted as connected components of the binary ground-truth foreground "
        "(6-connectivity). Each lesion is assigned a single vessel label (LM / LAD / LCX / RCA) "
        "by majority voxel vote in the ground truth and, separately, in the MedClarity "
        "prediction; lesions where MedClarity produced no foreground voxel are recorded as "
        "\"missed\" and excluded from the kappa pair list (those count toward sensitivity, not "
        "vessel-label accuracy). Cohen's unweighted kappa is then computed on the resulting "
        "paired lesion labels pooled across cases, with the 95% confidence interval obtained by "
        "non-parametric bootstrap percentile method (2 000 resamples, fixed seed for "
        "reproducibility).",
    ),
    # C16 - P267 H₁ kappa typo fix
    (
        "H₁: κ > 0.90",
        "H₁: κ > 0.80",
    ),
    # C17a; P271 ICC model + outlier rule + CI numerical-floor note
    (
        "A two-way random-effects model with absolute agreement definition (ICC(2,1)) will be applied",
        "A two-way random-effects model with absolute agreement definition (ICC(2,1), equivalent "
        "to ICC(A,1) in McGraw & Wong 1996) will be applied, with the reference standard and the "
        "MedClarity prediction treated as the two raters and each case as a target. A "
        "pre-specified consistency outlier rule is applied before fitting: pairs whose absolute "
        "GT − prediction difference exceeds mean(|Δ|) + 2 × SD(|Δ|) are flagged as outliers, and "
        "the number of outliers removed is reported alongside the point estimate. Where the "
        "analytical 95% confidence interval bounds round to 1.0000 (i.e., when the F statistic "
        "is sufficiently large), the bound is reported verbatim and noted as a numerical floor "
        "of the F-distribution quantile.",
    ),
    # C17b; P276 ICC acceptance criterion phrasing
    (
        "ICC > 0.90",
        "The lower bound of the two-sided 95% confidence interval for ICC(2,1) must exceed 0.90.",
    ),
    # C18 - P280 secondary analyses opener
    (
        "All secondary analyses will be considered supportive and calculated using SPSS",
        "All secondary analyses are considered supportive. They are calculated by the same "
        "validated analysis package; outputs are exported as plain CSVs, which are then "
        "collated into the Clinical Investigation Report and the dataset reporting workbook. "
        "The PASS / FAIL evaluation of each primary endpoint against the acceptance thresholds "
        "in Section 6.6 is computed automatically by the analysis package and quoted verbatim "
        "in the Clinical Investigation Report. No re-keying of values is performed between "
        "calculation and reporting.",
    ),
    # C19 - P287 CAC Bland-Altman
    (
        "Overall continuous Agatston score as assessed by Bland-Altman plots",
        "Overall continuous Agatston score will be assessed by Bland–Altman analysis. The mean "
        "bias (Pred − GT), its standard deviation and the 95% limits of agreement "
        "(bias ± 1.96 × SD) will be reported, with the corresponding plot included in the "
        "Clinical Investigation Report. The Pearson correlation coefficient r on the same "
        "paired values is reported as a supporting statistic.",
    ),
    # C20 - P289 EAT Bland-Altman
    (
        "Accuracy of EAT volume calculation as assessed by Bland-Altman plots",
        "Accuracy of EAT volume calculation will be assessed by Bland–Altman analysis on "
        "per-case EAT volumes (cm³). The bias, SD of bias and 95% limits of agreement "
        "(bias ± 1.96 × SD) will be reported, with the corresponding plot included in the "
        "Clinical Investigation Report.",
    ),
    # C21a; P291 Linear regression
    (
        "Linear regression analysis",
        "Ordinary-least-squares linear regression of MedClarity volume on the reference volume, "
        "reporting slope, intercept and residual standard error.",
    ),
    # C21b; P292 R²
    (
        "Coefficient of determination (R²)",
        "Coefficient of determination R² computed as the squared Pearson correlation between "
        "paired AI and reference volumes.",
    ),
    # C22 - P294 Significance of Results
    (
        "The significance of results and statistical power are covered in Section 6.3",
        "Significance and statistical power for each primary endpoint are covered in Section "
        "6.3 (sample-size justification) and Section 6.10.2 (Primary Endpoint Analyses). The "
        "PASS / FAIL verdict per endpoint is computed automatically by the analysis package and "
        "quoted verbatim in the Clinical Investigation Report; the study passes only when all "
        "primary endpoints pass (CIP P224).",
    ),
]


def apply_corrections(doc, corrections):
    paragraphs = doc.paragraphs
    applied = 0
    skipped: list[str] = []
    for needle, new_text in corrections:
        match = None
        for p in paragraphs:
            if needle in p.text:
                match = p
                break
        if match is None:
            skipped.append(needle[:80])
            continue
        replace_paragraph_text(match, new_text)
        applied += 1
    return applied, skipped


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
def main():
    src = Path(
        "/home/davidtyy/src/src-projects/theiahealth/hsa-submission-original/"
        "FM-PR-73000-042 rev00 Clinical Investigation Plan_May 26 Version 2.docx"
    )
    out = Path(
        "/home/davidtyy/src/src-projects/theiahealth/hsa-submission-original-edited/"
        "FM-PR-73000-042 rev00 Clinical Investigation Plan_May 26 Version 2.docx"
    )
    out.parent.mkdir(parents=True, exist_ok=True)

    doc = docx.Document(str(src))
    applied, skipped = apply_corrections(doc, CORRECTIONS)
    doc.save(str(out))

    print(f"Applied {applied}/{len(CORRECTIONS)} corrections.")
    if skipped:
        print(f"Skipped (no match): {len(skipped)}")
        for s in skipped:
            print(f"  - {s}")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
