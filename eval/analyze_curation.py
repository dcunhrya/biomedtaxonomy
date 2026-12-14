#!/usr/bin/env python3
"""Literature curation & contamination diagnostic: Paperclip PMC panels vs. public datasets.

Evaluates three complementary views with image-clustered bootstrap 95% CIs:
  1. Overall `lit` (PMC case reports) vs. `bench` (public classification datasets), overall and by level.
  2. Same-domain matched contrasts on Chest X-ray (L0+L1) and Brain MRI (L0+L1), including per-model
     breakdowns to expose public-benchmark overfitting.
  3. Temporal PMC recency buckets (<2020, 2020-2023, 2024, 2025-2026) and within-(taxonomy, level)
     demeaned OLS slope per decade (2007-2026).

Example:
  python -m eval.analyze_curation --data-dir ./data --raw-dir ./work/raw --out-dir ./work/curation_audit
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.analyze_sec5 import (
    MODELS_14,
    boot_mean_ci,
    boot_vision_gain,
    compute_label_priors,
    extract_letter,
    load_jsonl,
)


def diff_two_slices(
    img_ids: list[str],
    mask_a: np.ndarray,
    mask_b: np.ndarray,
    grp_img: dict[str, np.ndarray],
    grp_txt: dict[str, np.ndarray],
    prior: np.ndarray,
    B: int = 2000,
    seed: int = 20261021,
) -> dict[str, Any]:
    """Independent image-clustered bootstrap difference (A - B) for img, text, and vision gain."""
    rng = np.random.default_rng(seed)
    groups = sorted(grp_img.keys())

    def boot_draws(mask: np.ndarray) -> tuple[dict[str, float], dict[str, np.ndarray]]:
        ix = np.where(mask)[0]
        by_img: dict[str, list[int]] = collections.defaultdict(list)
        for i in ix:
            by_img[img_ids[i]].append(int(i))
        clusters = [by_img[k] for k in sorted(by_img)]
        names = ["pr"] + [f"{g}_1" for g in groups] + [f"{g}_2" for g in groups]
        vecs = [prior] + [grp_img[g] for g in groups] + [grp_txt[g] for g in groups]
        mat = np.zeros((len(clusters), len(vecs) + 1), dtype=np.float64)
        for ci, idxs in enumerate(clusters):
            for vi, arr in enumerate(vecs):
                mat[ci, vi] = float(arr[idxs].sum())
            mat[ci, -1] = float(len(idxs))
        c_n = len(clusters)
        w = rng.multinomial(c_n, np.full(c_n, 1.0 / c_n), size=B)
        sd = w @ mat
        tot = mat.sum(axis=0)
        draws = {nm: sd[:, i] / sd[:, -1] for i, nm in enumerate(names)}
        est = {nm: float(tot[i] / tot[-1]) for i, nm in enumerate(names)}
        for g in groups:
            draws[f"{g}_gain"] = draws[f"{g}_1"] - draws[f"{g}_2"]
            est[f"{g}_gain"] = est[f"{g}_1"] - est[f"{g}_2"]
        return est, draws

    ea, da = boot_draws(mask_a)
    eb, db = boot_draws(mask_b)
    out: dict[str, Any] = {"prior_diff_pp": round(100.0 * (ea["pr"] - eb["pr"]), 2), "groups": {}}
    for g in groups:
        out["groups"][g] = {}
        for suf, nm in [("_1", "img"), ("_2", "text"), ("_gain", "gain")]:
            est = 100.0 * (ea[f"{g}{suf}"] - eb[f"{g}{suf}"])
            dr = 100.0 * (da[f"{g}{suf}"] - db[f"{g}{suf}"])
            lo, hi = np.percentile(dr, [2.5, 97.5])
            out["groups"][g][nm] = {"diff": round(float(est), 2), "lo": round(float(lo), 2), "hi": round(float(hi), 2)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Run Paperclip literature vs. public dataset curation audit.")
    ap.add_argument("--data-dir", type=Path, default=Path("data"), help="Directory containing items.jsonl and lit_metadata.csv")
    ap.add_argument("--raw-dir", type=Path, default=Path("work/raw"), help="Directory containing closed_v72_{img,text}__<model>.jsonl")
    ap.add_argument("--out-dir", type=Path, default=Path("work/curation_audit"), help="Output directory for JSON audit summary")
    ap.add_argument("--bootstrap", type=int, default=2000, help="Bootstrap resamples (default: 2000)")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    items = [it for it in load_jsonl(args.data_dir / "items.jsonl") if it.get("granularity_role", "level") == "level"]
    n_items = len(items)
    by_id = {it["item_id"]: idx for idx, it in enumerate(items)}
    img_ids = [it["image_id"] for it in items]
    lev = np.array([int(it["level"]) for it in items])
    prior_map = compute_label_priors(items)
    prior_arr = np.array([prior_map[it["item_id"]] for it in items], dtype=np.float64)
    is_lit = np.array([it["source_group"] != "bench" for it in items], dtype=bool)
    is_bench = ~is_lit

    # Publication years from lit_metadata.csv
    pub_year = np.full(n_items, -1, dtype=int)
    lit_meta_path = args.data_dir / "lit_metadata.csv"
    if lit_meta_path.exists():
        meta_by_img: dict[str, int] = {}
        with lit_meta_path.open(encoding="utf-8") as f:
            for r in csv.DictReader(f):
                im = (r.get("image_id") or "").strip()
                m_yr = re.search(r"(19\d{2}|20\d{2})", r.get("publication date") or r.get("publication_date") or "")
                if im and m_yr:
                    meta_by_img[im] = int(m_yr.group(1))
        for k, it in enumerate(items):
            if is_lit[k] and it["image_id"] in meta_by_img:
                pub_year[k] = meta_by_img[it["image_id"]]

    # Load model predictions
    corr_img: dict[str, np.ndarray] = {}
    corr_txt: dict[str, np.ndarray] = {}
    group_members: dict[str, list[str]] = collections.defaultdict(list)
    for disp, cstem, oid, grp in MODELS_14:
        p_img = args.raw_dir / f"closed_v72_img__{cstem}.jsonl"
        p_txt = args.raw_dir / f"closed_v72_text__{cstem}.jsonl"
        if not (p_img.exists() and p_txt.exists()):
            p_img = args.raw_dir / f"closed_v72_img__{oid}.jsonl"
            p_txt = args.raw_dir / f"closed_v72_text__{oid}.jsonl"
        if not (p_img.exists() and p_txt.exists()):
            continue
        ai = np.zeros(n_items, dtype=np.float64)
        at = np.zeros(n_items, dtype=np.float64)
        for r in load_jsonl(p_img):
            idx = by_id.get(r["item_id"])
            if idx is not None:
                it = items[idx]
                pred = extract_letter(r.get("text"), int(it.get("n_options") or len(it["options"])))
                ai[idx] = float(pred == it["answer"])
        for r in load_jsonl(p_txt):
            idx = by_id.get(r["item_id"])
            if idx is not None:
                it = items[idx]
                pred = extract_letter(r.get("text"), int(it.get("n_options") or len(it["options"])))
                at[idx] = float(pred == it["answer"])
        corr_img[disp] = ai
        corr_txt[disp] = at
        group_members[grp].append(disp)

    if not corr_img:
        raise SystemExit(f"No model prediction files found in {args.raw_dir}")

    grp_img = {g: np.mean([corr_img[m] for m in ms], axis=0) for g, ms in group_members.items()}
    grp_txt = {g: np.mean([corr_txt[m] for m in ms], axis=0) for g, ms in group_members.items()}

    def summarize(mask: np.ndarray) -> dict[str, Any]:
        ix = np.where(mask)[0]
        bp = collections.defaultdict(list)
        for i in ix:
            bp[img_ids[i]].append(float(prior_arr[i]))
        out: dict[str, Any] = {
            "n_items": int(len(ix)),
            "n_images": len(bp),
            "prior": boot_mean_ci(bp, B=500)["pt"],
            "groups": {},
        }
        for g in sorted(grp_img):
            bi, bt = collections.defaultdict(list), collections.defaultdict(list)
            for i in ix:
                bi[img_ids[i]].append(float(grp_img[g][i]))
                bt[img_ids[i]].append(float(grp_txt[g][i]))
            out["groups"][g] = {
                "img": boot_mean_ci(bi, B=args.bootstrap),
                "text": boot_mean_ci(bt, B=args.bootstrap),
                "gain": boot_vision_gain(bi, bt, B=args.bootstrap),
            }
        return out

    mt_norm = lambda s: s.replace("optical imaging: ", "")
    cxr_lit = np.array(
        [is_lit[k] and mt_norm(it["modality"]) == "x-ray imaging" and "chest" in it["hierarchy_key"].lower() for k, it in enumerate(items)]
    )
    cxr_bench = np.array(
        [is_bench[k] and mt_norm(it["modality"]) == "x-ray imaging" and any(x in it["hierarchy_key"].lower() for x in ("chestx", "nih-chest")) for k, it in enumerate(items)]
    )
    mri_lit = np.array([is_lit[k] and mt_norm(it["modality"]) == "magnetic resonance imaging" for k, it in enumerate(items)])
    mri_bench = np.array([is_bench[k] and mt_norm(it["modality"]) == "magnetic resonance imaging" for k, it in enumerate(items)])

    report: dict[str, Any] = {
        "n_models": len(corr_img),
        "groups": dict(group_members),
        "overall": {
            "lit": summarize(is_lit),
            "bench": summarize(is_bench),
            "diff_lit_minus_bench": diff_two_slices(img_ids, is_lit, is_bench, grp_img, grp_txt, prior_arr, B=args.bootstrap),
        },
        "matched_cxr_L0L1": {
            "lit": summarize(cxr_lit & (lev <= 1)),
            "bench": summarize(cxr_bench & (lev <= 1)),
            "diff": diff_two_slices(img_ids, cxr_lit & (lev <= 1), cxr_bench & (lev <= 1), grp_img, grp_txt, prior_arr, B=args.bootstrap),
        },
        "matched_brain_mri_L0L1": {
            "lit": summarize(mri_lit & (lev <= 1)),
            "bench": summarize(mri_bench & (lev <= 1)),
            "diff": diff_two_slices(img_ids, mri_lit & (lev <= 1), mri_bench & (lev <= 1), grp_img, grp_txt, prior_arr, B=args.bootstrap),
        },
        "recency": {},
        "recency_slopes_per_decade": {},
    }

    has_yr = is_lit & (pub_year > 0)
    if has_yr.any():
        for bname, bmask in [
            ("<2020", has_yr & (pub_year <= 2019)),
            ("2020-2023", has_yr & (pub_year >= 2020) & (pub_year <= 2023)),
            ("2024", has_yr & (pub_year == 2024)),
            ("2025-2026", has_yr & (pub_year >= 2025)),
        ]:
            if bmask.any():
                report["recency"][bname] = summarize(bmask)

        cell_keys = [(it["hierarchy_key"], int(it["level"])) for it in items]
        ix = np.where(has_yr)[0]
        yr_c = (pub_year[ix] - pub_year[ix].mean()) / 10.0
        by_im = collections.defaultdict(list)
        for pos, k in enumerate(ix):
            by_im[img_ids[k]].append(pos)
        im_list = list(by_im.values())

        for g in sorted(grp_img):
            y_raw = grp_img[g]
            cell_means = collections.defaultdict(list)
            for k in ix:
                cell_means[cell_keys[k]].append(float(y_raw[k]))
            cmean = {c: float(np.mean(v)) for c, v in cell_means.items()}
            r_ix = np.array([float(y_raw[k]) - cmean[cell_keys[k]] for k in ix])
            slope = float(np.dot(yr_c, r_ix) / max(1e-9, np.dot(yr_c, yr_c))) * 100.0
            rng = np.random.default_rng(20261021)
            slopes = []
            for _ in range(args.bootstrap):
                draw = rng.integers(0, len(im_list), size=len(im_list))
                sel = [p for idx_im in draw for p in im_list[idx_im]]
                x = yr_c[sel] - yr_c[sel].mean()
                y = r_ix[sel]
                slopes.append(float(np.dot(x, y) / max(1e-9, np.dot(x, x))) * 100.0)
            lo, hi = np.percentile(slopes, [2.5, 97.5])
            report["recency_slopes_per_decade"][g] = {
                "slope_per_decade": round(slope, 2),
                "lo": round(float(lo), 2),
                "hi": round(float(hi), 2),
                "n_dated_items": int(len(ix)),
                "n_dated_images": len(im_list),
            }

    out_p = args.out_dir / "curation_audit_report.json"
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved curation audit report -> {out_p}")


if __name__ == "__main__":
    main()
