# Independent Verification & Human Audit Protocol

Every literature panel collected under `curation_rules.md` undergoes independent cross-model verification against the full PMC article text, figure caption, cropped image, and license record before entering BioMedTaxonomy-Bench, followed by a blind human end-to-end audit.

---

## 1. Independent Cross-Model Verification Protocol

An independent verifier (a fresh Claude Opus instance with read-only access to the source article text, whole figure, and cropped panel, and no involvement in data collection) inspects every row in batches using a strict *"when in doubt, FAIL"* bar.

### 1.1 Four-Stage Verification Checklist

For each candidate row (`row_key`, `axis`, `diagnosis`, whole figure, crop, crop dimensions):

1. **Full-Text Label & Reference-Standard Check**:
   - Read the article full text around the figure caption and case/results narrative directly (do not trust extracted summary cells).
   - Verify the diagnosis is the **final, firm diagnosis** for the specific patient in the figure and maps unambiguously to the controlled vocabulary.
   - Confirm the stated reference standard meets the diagnosis-specific gate in `curation_rules.md` §3.2 (reject pooled histology not tied to the pictured lesion, hedged wording such as *"consistent with"* / *"suggestive of"* / *"favoring"*, category-only scores, and pictorial examples).
   - Enforce the **single-answer rule**: fail if the caption or text names a second visible finding or a plausible co-existing option-level look-alike in the same view.
   - Verify **site and laterality consistency** between caption, body text, and image.
2. **License & Deduplication Check**:
   - Confirm the article's Europe PMC license and full-text license are both derivative-permitting (no `ND`, no missing license).
   - Verify $\le 2$ rows per article, $\le 1$ row per patient, and zero reused figures across all datasets and prior blocklists.
3. **Panel Choice Check**:
   - Open the uncropped whole figure and verify the chosen panel is the best (or tied-best) view of the lesion in the target axis modality.
   - If another panel is clearly superior and passes all modality/resolution/text rules, issue `FIX_PANEL` specifying the replacement panel and estimated short-side resolution.
4. **Crop Hygiene & Overlay Inventory**:
   - Open the cropped panel and verify: single view, zero neighbouring-panel slivers or gutters, correct modality, lesion clearly visible, short side $\ge 224$ px, pre-treatment state (no drain, clip, band, injection, tattoo ink, or instrument pressing on the lesion), and no burned-in diagnosis words or identifying text over the field of view.
   - Log all visual marks and text in a structured note:
     - `arrows: none | at lesion | elsewhere (<what>) | mixed` (adding `arrow over lesion` if a mark overlaps lesion tissue)
     - `text: <words and location>`
     - `id_text: <location on black frame>` (if corner frame metadata requires black-fill masking)

---

## 2. Verifier Prompt Template (Sanitized)

```text
You are an independent label and image verifier. You did not collect these rows; do not trust the
extracted table cells or the collector's panel choices.

For each assigned row_key, inspect:
  - the extracted cells (axis, diagnosis, panel, reference standard, overlay),
  - the source article's full text and figure caption,
  - the full uncropped figure image, and
  - the cropped panel image and its pixel dimensions.

Execute all four checks strictly:
1. LABEL & REFERENCE STANDARD: Confirm from the article full text that the diagnosis is the firm
   final diagnosis for the exact patient and lesion pictured, satisfies the diagnosis-specific
   reference-standard rule, agrees on anatomical site and laterality, and obeys the single-answer
   rule (no second visible option-level finding or co-existing look-alike). Reject hedged wording
   ("consistent with", "suggestive of", "favoring"), pooled histology not tied to the pictured
   lesion, category-only scores (LI-RADS/TI-RADS/BI-RADS), and unstated bases.
2. LICENSE & DUPLICATES: Confirm derivative-permitting open-access license (no ND) and verify at
   most 2 rows per paper, 1 row per patient, and no reused figures.
3. PANEL CHOICE: Judge from the full figure whether the chosen panel shows the lesion best in the
   axis modality. Issue FIX_PANEL if a clearly better valid panel (>=224 px) exists.
4. CROP & OVERLAYS: Verify one clean view, >=224 px short side, no gutters or neighbouring slivers,
   pre-treatment view (no drain, clip, band, injection, tattoo ink, or instrument on the lesion),
   and no burned-in diagnosis or identifying text over the imaging field of view. Record every
   mark and text string in the note using `arrows: ...`, `text: ...`, and `id_text: ...`.

Verdict rules:
- PASS only if all checks pass with high confidence.
- FIX_PANEL if only the panel choice is suboptimal and a valid better panel exists.
- FAIL otherwise. When in doubt, FAIL.

Output CSV columns:
row_key,axis,diagnosis,verdict,better_panel,reason_category,reference_standard,note,evidence_lines
```

### 2.1 Reason Taxonomy (`reason_category`)

| Category | Definition |
|---|---|
| `ok` | All label, license, panel, and crop checks pass |
| `wrong_dx` | Extracted diagnosis does not match article text/caption |
| `not_final_dx` | Differential-only, provisional, or pictorial-example label |
| `hedged_dx` | Only hedged confirmation (*"consistent with"*, *"suggestive of"*, *"likely"*) |
| `imaging_only_dx` | Lacks required pathology/microbiology/surgery reference standard |
| `not_single_answer` | Second visible finding or co-existing option-level diagnosis in the same view |
| `wrong_axis` / `wrong_modality` | Chosen panel belongs to wrong anatomical axis or excluded modality |
| `panel_not_best` / `panel_uncertain` | Better panel exists (`FIX_PANEL`) or panel-to-caption mapping ambiguous |
| `crop_wrong` / `too_small` / `several_views` | Neighbouring sliver/gutter (re-cut if fixable), short side $<224$ px, or multi-view panel |
| `lesion_not_visible` | Target finding not clearly visible in the cropped panel |
| `burned_in_dx_text` / `identifying_text` | Diagnosis label or patient-identifying text burned over imaging field of view |
| `other` | Laterality conflict, post-treatment intervention in view, ND license, or duplicate |

---

## 3. Acceptance Gates & Curation Funnel Yield

- Rows receiving `FAIL` are **deleted** and added to the cross-dataset figure blocklist.
- Rows receiving `FIX_PANEL` (or `crop_wrong` with corrected coordinates) are **re-cropped** and re-verified.
- Across the three later Paperclip builder sets with structured verification logs, **346 rows were flagged** (304 label/reference-standard deletions, 22 license deletions, 8 duplicate deletions, and 12 wrong-panel rewrites), yielding **967 packaged panels $\to$ 888 multi-turn panels** from **859 PMC articles** in the final benchmark after single-turn pruning.

---

## 4. Human & Expert Validation Protocol

In addition to automated cross-model verification, human validation covered all benchmark components:

1. **Taxonomy & sibling audit (all 51 trees / 225 answer sets)**: Every tree, synonym alias list, and sibling group was manually reviewed against NCI Thesaurus (NCIt), UBERON, and clinical standards (WHO tumour classifications, ICDR retinopathy) to enforce mutual exclusivity and $\ge 2$ valid siblings per turn.
2. **Flagged overlay review**: All 14 crops flagged by the blind overlay checker as potential residual traces were manually inspected; crops where the flagged feature was confirmed anatomical were retained, while any residual artifact was excluded or reverted.
3. **Blind 200-item end-to-end author audit**:
   - A uniform random sample of **200 items** was audited blind to model outputs and BioMed-Jev verdicts:
     - **Label fidelity**: Tracing every gold label to its source dataset annotation or PMC article full text found **0 / 200 (0.0%, Wilson 95% CI [0.0, 1.9%])** label errors.
     - **Question & answer-set clarity**: Manual inspection of stems and sibling menus flagged **1 / 200 (0.5%)** ambiguous question.
     - **BioMed-Jev agreement**: Blind human granularity-class grading agreed with BioMed-Jev on **196 / 200 (98.0%, Wilson 95% CI [95.0, 99.2%])** items (4 class disagreements).
   - *Scope note*: This audit verifies taxonomy soundness, source-label fidelity, image hygiene, question clarity, and judge accuracy; it does not constitute independent multi-clinician re-reading of all 2,231 images blind to original pathology reports.
