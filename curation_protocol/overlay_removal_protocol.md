# Overlay Removal & Dual-View Protocol

BioMedTaxonomy-Bench prevents models from exploiting author-drawn lesion pointers as spatial shortcuts while never occluding or distorting clinically relevant pathology. We handle image annotations through two complementary mechanisms:

1. **Blind-verified inpainting for literature panels** (381 / 888 PMC panels cleaned of author-drawn arrows, circles, calipers, and context text).
2. **Dual-view marked + unmarked presentation for public ROI datasets** (248 primary images / 443 items; 2,479 total image files including overlay-free pairs).

---

## 1. Literature Panel Overlay Removal (381 Cleaned Panels)

### 1.1 What Is Removed vs. Retained
- **Removed**: Author-drawn arrows, arrowheads, circles, ellipses, rectangles/boxes, asterisks, stars, lesion calipers, radiographer context words that leak clinical acuity (*"PORTABLE"*, *"SUPINE"*, *"ERECT"*), compression stamps, and corner endoscopy frame text (`date`, scope settings, patient/hospital header text sitting on the black border outside the imaging field of view).
- **Retained**: Anatomical structures, neutral side markers (`R`/`L`), scale bars, and non-diagnostic panel markers outside the lesion.

### 1.2 Windowed Inpainting Procedure
1. **Mark localization & masking**:
   - Inspect each accepted crop and record bounding boxes (or hand polylines for thin marks sitting on similar-intensity anatomy such as white arrows over bone/cortex) with a margin preserving barbs and outlines.
   - Generate binary masks inside each box via colour thresholding (red/orange/yellow/blue/green marks), brightness thresholding (white/black monochrome marks), or explicit polyline masks, dilated by 3 px (up to ~9 px for dark-outlined marks).
   - Black-border endoscopy frame text is masked strictly on the black frame outside the circular/octagonal optical field of view.
2. **Modality-appropriate inpainting**:
   - **Grayscale radiology & ultrasound**: Windowed LaMa (`big-lama`, `PAD=56`, minimum 200 px context window). Where LaMa invents synthetic bright/dark structure (e.g., on MRI), fall back to OpenCV `TELEA` (`r=5`) plus high-frequency noise matched to a surrounding ring.
   - **Colour GI endoscopy**:
     - Black-frame text: clean black `TELEA` (`r=5`, zero noise) fill over the frame rectangle.
     - Mucosa arrows/markers: windowed LaMa without global colour re-matching (which otherwise leaves flat-saturation arrow ghosts) or texture-matched spectral fill (`smooth base + surround-matched colour/spatial-spectrum noise`, robust MAD high-pass SD ratio $\approx 1.0$, 2 px feathering, with lesion interior protected).
3. **Grayscale normalization & pixel preservation**:
   - Pixels outside the dilated mask are preserved **byte-for-byte** from the original crop; image dimensions remain unchanged.
   - Effectively grayscale scans ($\ge 97\%$ of non-mark pixels with RGB chroma $\le 6$, or negligible channel cast $|\overline{B-R}| < 5$ and $|\overline{G-(R+B)/2}| < 5$) are normalized and saved in 8-bit grayscale (`L` mode) to eliminate residual JPEG chroma halos around removed coloured arrows.
4. **Automatic leftover detector**:
   - Re-run the colour/brightness mark detector inside every recorded mark bounding box; any leftover trigger is corrected before blind review.

### 1.3 Independent Blind Readability Verification
Every cleaned panel is audited by a fresh, independent Claude Opus verifier in two strict stages:

1. **Stage A (Blind inspection — cleaned image only)**:
   - Inspect the cleaned image alone (plus high-pass and gamma-enhanced diagnostic views) without seeing the original.
   - Judge whether any visual artifact (colour tint, bright/dark speck, overly smooth or grainy patch, halo, or box outline) reveals where a mark used to sit or directs attention toward a region.
2. **Stage B (Side-by-side comparison — cleaned vs. original)**:
   - Confirm all targeted marks are gone, no unintended region changed, and the lesion margin and interior texture remain intact.
   - Where a mark touched or overlapped the lesion margin, inspect zoomed crops closely; if the lesion appearance was visibly altered, re-inpaint with a tighter mask or alternate method.

### 1.4 Acceptance Verdicts & Logged Yield

Output CSV schema: `row_key,had_marks,verdict,trace_blind,lesion_changed,note`

| Verdict | Definition | Action |
|---|---|---|
| `CLEAN` | Zero visible trace blind; lesion intact | Accepted |
| `TRACE` | Faint artifact detectable only under extreme zoom/high-pass; does not point to lesion | Accepted |
| `POINTS` | Residual patch/halo visibly points to or frames the lesion | Redone once; if still failing, excluded or reverted |
| `FAIL` | Incomplete removal, synthetic artifact, or altered lesion morphology | Redone once; if still failing, excluded or reverted |

Across the 888 released literature panels, **381 panels** had burned-in marks removed: **272 / 286** automatically passed blind verification as `CLEAN`/`TRACE` across the three structured-log builder sets, **14** flagged crops were manually audited and confirmed anatomical, and **95** cleaned panels came from the two pilot sets prior to structured blind-verdict logging.

---

## 2. Dual-View Presentation for Public ROI Datasets (248 Images / 443 Items)

For public classification/detection benchmarks whose questions refer to a specific marked region of interest (e.g., *"boxed region"*, *"marked region"*, *"outlined region"* on ChestX-Det, NIH ChestX-ray8, or surgical/dermoscopy overlays), removing the box entirely would make multi-finding images ambiguous, whereas showing *only* the marked image risks box lines occluding subtle margins.

BioMedTaxonomy-Bench resolves this via **paired dual-view evaluation** on all **248 ROI-marked primary images (443 items)**, bringing the released dataset to **2,479 total image files** (2,231 primary images + 248 overlay-free pairs):

- **Image 1 (`image_id`)**: The primary image showing the region of interest marked with a uniform standardized overlay.
- **Image 2 (`image2_id`)**: The exact same underlying image **without** the overlay.
- **Prompt convention**: Both images are passed in order `[image1, image2, prompt]` to every open-weight VLM (via vLLM `limit_mm_per_prompt={"image": 2}`) and every frontier API runner (`eval/run_vllm.py`, `eval/run_batch_*.py`), accompanied by the dual-image ROI instruction:
  > *"Two images are provided. Image 1 shows the region of interest marked with an overlay. Image 2 is the same image without the overlay."*
- **Shortcut hygiene**: All ROI overlays were redrawn with uniform style/colour/line-width so box rendering properties cannot leak class labels.
