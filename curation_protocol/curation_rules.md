# Open-Access Literature Curation Rules (BioMedTaxonomy-Bench)

This document specifies the collection protocol used to curate **888 verified clinical panels from 859 open-access PubMed Central (PMC) articles** across **10 clinical taxonomies** (8 core radiology/ultrasound axes + 2 chest X-ray and GI endoscopy expansion axes, yielding 2,191 multi-turn items in BioMedTaxonomy-Bench).

---

## 1. Overview of the Four-Step Pipeline

1. **Author-approved schema & reference-standard gating** (`paperclip_schema.json`): Every extracted row records 17 structured fields together with verbatim source sentences and line references from the article full text and figure caption.
2. **Taxonomy-first targeted collection**: Full-text and figure queries target under-filled taxonomy leaves while enforcing per-article, per-patient, resolution, and open-license caps.
3. **Independent cross-model verification** (`verification_protocol.md`): Every cropped panel is independently re-read against the full article text, caption, and license metadata; failing rows are deleted and wrong-panel rows are re-cropped.
4. **Blind-verified overlay removal** (`overlay_removal_protocol.md`): Author-drawn arrows, circles, calipers, and context text are removed via windowed inpainting and audited blind for residual visual traces.

---

## 2. License Eligibility & Attribution Rules

- Every candidate article's reuse license is looked up via its Europe PMC record (`https://europepmc.org/article/PMC/<PMCID>`) **and** verified against the article's full-text license statement, applying the **stricter** of the two.
- **Eligible licenses**: Derivative-permitting open-access licenses (`CC BY`, `CC BY-NC`, `CC BY-SA`, `CC BY-NC-SA`, `CC0`, Public Domain).
- **Excluded**: Any license carrying a No-Derivatives clause (`ND`, e.g., `CC BY-ND`, `CC BY-NC-ND`) and any article with no explicit open-access reuse license, because panel cropping and burned-in annotation removal constitute adaptations.

---

## 3. Single-Answer & Reference-Standard Eligibility

### 3.1 Single-Answer Rule
- Each row must correspond to **exactly one firm final diagnosis** from the dataset's controlled vocabulary (at most 50 options per builder dataset).
- Bilateral or multifocal presentations of one disease (e.g., miliary tuberculosis, sarcoidosis, pulmonary metastases) count as one diagnosis.
- **Excluded**:
  - Panels whose caption or body text names a second visible finding in the chosen panel (e.g., *"mass with pleural effusion"*, *"consolidation and effusion"*, *"hydropneumothorax"*).
  - Patients with a co-existing diagnosis from the same option vocabulary that could explain the pictured finding (e.g., Barrett's oesophagus with oesophageal adenocarcinoma in the same view).

### 3.2 Diagnosis-Specific Reference-Standard Gate
Only definitive, primary-case diagnoses for the specific patient shown in the figure are accepted. Review articles, pictorial-essay examples without a stated patient-level basis, hedged wording (*"suspected"*, *"probable"*, *"consistent with"*, *"suggestive of"*, *"most likely"*, *"favoured"*), differential-only impressions, category-only imaging scores (`LI-RADS`, `TI-RADS`, `BI-RADS`), and `not stated` bases are **always rejected**.

| Diagnosis family | Required clinical reference standard |
|---|---|
| Tumours, polyps, Barrett's oesophagus, eosinophilic oesophagitis, sarcoidosis, CMV colitis | Histopathology, cytology, or surgery |
| Infections (pneumonia, TB, lung abscess, aspergilloma, *Pneumocystis*, COVID-19, *Candida*, empyema, pseudomembranous colitis) | Microbiology/laboratory (culture, smear, PCR, toxin, serology, fluid analysis) or histopathology |
| Pulmonary hydatid cyst, pulmonary sequestration, CPAM | Surgery or pathology |
| Pneumothorax, pleural/pericardial effusion, cardiogenic pulmonary oedema, hydronephrosis, renal calculus, simple cysts | Explicit patient-level diagnosis confirmed on CT, echocardiography, follow-up imaging, or drainage |
| Oesophageal varices, angiodysplasia, GAVE, Dieulafoy lesion, peptic ulcer | Explicit endoscopic diagnosis for the patient (gastric ulcers additionally require benign biopsy confirmation) |
| Ulcerative colitis, Crohn's disease | Histopathology or explicit clinical diagnosis with stated criteria |

Across the 888 released literature panels, **707 (79.6%)** are confirmed by histopathology (+50 by surgery = **85.2%** pathology/surgery confirmed).

---

## 4. Image Quality, Multi-Panel, & Modality Rules

- **In-vivo human images only**: Ex-vivo specimens, surgical resections on a tray, phantoms, and animal images in the chosen panel are excluded.
- **Resolution floor**: The chosen panel's short side must be **$\ge$ 224 px** in the stored figure file. Where higher-resolution journal PDFs were available, panels were re-extracted up to 2,048 px (386 literature panels upgraded, verified to maintain pixel correlation $\ge 0.97$ after downscaling and zero size-to-label shortcuts).
- **Single clean view per panel**: Multi-panel composite figures are allowed (and preferred when a clean diagnostic view is paired with CT/histology), provided:
  1. Only the single best panel in the target modality is cropped (never defaulting blindly to Panel A).
  2. The chosen panel contains a single view (no split-screen ultrasound, no insets, no neighbouring-panel slivers or gutters).
  3. The finding is shown **pre-treatment** (e.g., no chest drain already placed for a pneumothorax/effusion; no endoscopic clip, band, injection, tattoo ink, or forceps pressing on the lesion).
- **Modality-specific panel preferences**:
  - *Brain MRI*: post-contrast T1 > T2/FLAIR > pre-contrast T1 (avoid DWI/ADC/SWI/perfusion/spectroscopy unless defining).
  - *Liver CT*: phase showing the defining feature (arterial for HCC/FNH/adenoma; arterial/portal for haemangioma; portal-venous/delayed for metastasis/cholangiocarcinoma/cyst). Avoid non-contrast unless no contrast view exists.
  - *Ultrasound (breast, thyroid, adnexal, kidney)*: grayscale B-mode panel with fewest overlays (no Doppler, elastography, or CEUS).
  - *Plain X-ray (chest, bone, jaw)*: frontal PA/AP plain radiograph unless lateral is defining; no CT, CT scout/topogram, fluoroscopy, or CBCT.
  - *GI endoscopy*: white-light endoscopy only (no NBI, chromoendoscopy, magnifying endoscopy, EUS, or capsule endoscopy).
- **Burned-in text & privacy**:
  - Panels with burned-in text naming the diagnosis or patient-identifying text (name, ID, date/time, hospital) over the imaging field of view are **excluded**.
  - Corner metadata on the black endoscopy frame outside the field of view is logged (`id_text`) and filled cleanly during post-processing (`overlay_removal_protocol.md`).

---

## 5. Taxonomy-First Sampling & Deduplication Caps

- **Leaf-level target**: Up to **15 rows per diagnosis leaf** (capped around 400 rows per major axis); collection stops on a leaf once it reaches 15 rows or two consecutive synonym-varied search rounds yield no new eligible cases.
- **No date cutoffs**: Search queries span the full open-access PMC archive (e.g., 2000–2026) with no artificial publication-year exclusion, enabling downstream temporal recency audits (Section 5 / Appendix C.3).
- **Per-figure, per-patient, & per-article caps**:
  - At most **1 row per figure** (all panels in one figure belong to the same patient).
  - At most **1 row per patient** across the entire benchmark.
  - At most **2 rows per PMC article** across all builder datasets (enforced via cross-dataset blocklists).
- **Cross-source deduplication**: Perceptual hashing and thumbnail correlation deduplicate across all public datasets and literature panels, dropping any conflicting-gold clusters.
