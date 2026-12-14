#!/usr/bin/env python3
"""Score BioMedTaxonomy-Bench Closed MCQ (5,381 items across 2,231 multi-turn ladders).

Computes:
  - Per-level image and text-only accuracy (L0, L1, L2) with 95% image-clustered bootstrap CIs
  - Multi-turn ladder metrics across all 2,231 ladders:
      * Ladder HCA (all turns correct), plus 2-level (n=1,312) and 3-level (n=919) breakdowns
      * Partial (mean per-ladder fraction correct)
      * Depth (mean deepest contiguous correct prefix fraction)
  - Paired vision gain (`img - text`) and excess over non-visual floor (`img - max(text, label_prior)`)

Example:
  python -m eval.score_closed --data-dir ./data --raw-dir ./work/raw --out-dir ./work/scored --models gemini-4-neon
"""
from __future__ import annotations

import argparse
import collections
import json
import re
from pathlib import Path
from typing import Any

import numpy as np

LETTER_RE_EXACT = re.compile(r"^\s*\(?([A-Z])\)?[\.\):]?\s*$")
LETTER_RE_PREFIX = re.compile(r"^\s*(?:answer\s*[:\-]?\s*)?\(?([A-Z])\)?[\.\):\s]")
LETTER_RE_FINAL = re.compile(r"(?:answer(?:\s+is)?\s*[:\-]?\s*)\(?([A-Z])\)?\b", re.I)


def parse_letter(text: str | None, n_options: int) -> str | None:
    """Parse a single option letter A..E from a closed-MCQ model response."""
    if not text:
        return None
    valid = {chr(ord("A") + i) for i in range(n_options)}
    s = re.sub(r"<think>.*?</think>", "", str(text), flags=re.S | re.I).strip()
    if "</think>" in s.lower():
        s = re.split(r"</think>", s, flags=re.I)[-1].strip()
    s = re.sub(r"\*+", "", s).strip()
    m = LETTER_RE_EXACT.match(s)
    if m and m.group(1) in valid:
        return m.group(1)
    m = LETTER_RE_FINAL.search(s)
    if m and m.group(1).upper() in valid:
        return m.group(1).upper()
    m = LETTER_RE_PREFIX.match(s)
    if m and m.group(1) in valid:
        return m.group(1)
    toks = re.findall(r"\b([A-Z])\b", s)
    for t in reversed(toks):
        if t in valid:
            return t
    return None


def cluster_boot(
    img_ids: list[str],
    vals: np.ndarray,
    B: int = 2000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Image-clustered bootstrap estimate and 95% percentile CI (percentage points)."""
    by_img: dict[str, list[float]] = collections.defaultdict(list)
    for iid, v in zip(img_ids, vals):
        by_img[iid].append(float(v))
    sums = np.array([sum(vs) for vs in by_img.values()], dtype=np.float64)
    cnts = np.array([len(vs) for vs in by_img.values()], dtype=np.float64)
    est = float(sums.sum() / cnts.sum())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(sums), size=(B, len(sums)))
    boots = sums[idx].sum(axis=1) / cnts[idx].sum(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return 100.0 * est, 100.0 * float(lo), 100.0 * float(hi)


def compute_label_prior(items: dict[str, dict[str, Any]], turn_of: dict[str, int]) -> dict[str, float]:
    """Empirical majority gold per `(hierarchy_key, turn)` among offered options."""
    counts: dict[tuple[str, int], collections.Counter[str]] = collections.defaultdict(collections.Counter)
    for iid, it in items.items():
        counts[(it["hierarchy_key"], turn_of[iid])][it["gold"]] += 1
    prior = {}
    for iid, it in items.items():
        cnt = counts[(it["hierarchy_key"], turn_of[iid])]
        offered = list(it["options"])
        best = max(offered, key=lambda o: (cnt[o], -offered.index(o)))
        prior[iid] = float(best == it["gold"])
    return prior


def _turn_item_ids(ladder: dict[str, Any]) -> list[str]:
    turns = ladder.get("turns")
    if turns:
        if isinstance(turns[0], dict):
            return [t["item_id"] for t in sorted(turns, key=lambda x: int(x.get("turn", 0)))]
        return list(turns)
    return list(ladder["item_ids"])


def score_model(
    model: str,
    raw_dir: Path,
    items: dict[str, dict[str, Any]],
    ladders: list[dict[str, Any]],
    turn_of: dict[str, int],
    prior: dict[str, float],
    *,
    img_stem: str = "closed_v72_img",
    text_stem: str = "closed_v72_text",
    B: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    p_img = raw_dir / f"{img_stem}__{model}.jsonl"
    p_txt = raw_dir / f"{text_stem}__{model}.jsonl"
    assert p_img.exists(), f"Missing closed image predictions: {p_img}"
    img_rows = {json.loads(l)["item_id"]: json.loads(l) for l in p_img.open(encoding="utf-8") if l.strip()}
    txt_rows = (
        {json.loads(l)["item_id"]: json.loads(l) for l in p_txt.open(encoding="utf-8") if l.strip()}
        if p_txt.exists()
        else {}
    )

    img_ok: dict[str, float] = {}
    txt_ok: dict[str, float] = {}
    unparsed_img = unparsed_txt = 0

    for iid, it in items.items():
        nopt = len(it["options"])
        gold = it["answer"]
        r_i = img_rows.get(iid)
        if r_i is not None:
            pred = parse_letter(r_i.get("text") or r_i.get("response") or "", nopt)
            if pred is None:
                unparsed_img += 1
            img_ok[iid] = float(pred == gold)
        r_t = txt_rows.get(iid)
        if r_t is not None:
            pred = parse_letter(r_t.get("text") or r_t.get("response") or "", nopt)
            if pred is None:
                unparsed_txt += 1
            txt_ok[iid] = float(pred == gold)

    out: dict[str, Any] = {
        "model": model,
        "n_img": len(img_ok),
        "n_text": len(txt_ok),
        "unparsed_img": unparsed_img,
        "unparsed_text": unparsed_txt,
        "levels": {},
    }

    for lv in (0, 1, 2):
        iids = [iid for iid in items if turn_of[iid] == lv and iid in img_ok]
        if not iids:
            continue
        im_ids = [items[iid]["image_id"] for iid in iids]
        v_img = np.array([img_ok[iid] for iid in iids])
        v_pri = np.array([prior[iid] for iid in iids])
        est_i, lo_i, hi_i = cluster_boot(im_ids, v_img, B=B, seed=seed)
        rec: dict[str, Any] = {"n": len(iids), "img": round(est_i, 2), "img_ci": [round(lo_i, 2), round(hi_i, 2)]}
        if all(iid in txt_ok for iid in iids):
            v_txt = np.array([txt_ok[iid] for iid in iids])
            est_t, lo_t, hi_t = cluster_boot(im_ids, v_txt, B=B, seed=seed)
            g_t, g_lo, g_hi = cluster_boot(im_ids, v_img - v_txt, B=B, seed=seed)
            v_floor = v_pri if v_pri.mean() > v_txt.mean() else v_txt
            gf, gf_lo, gf_hi = cluster_boot(im_ids, v_img - v_floor, B=B, seed=seed)
            rec.update(
                {
                    "text": round(est_t, 2),
                    "text_ci": [round(lo_t, 2), round(hi_t, 2)],
                    "gain_vs_text": round(g_t, 2),
                    "gain_vs_text_ci": [round(g_lo, 2), round(g_hi, 2)],
                    "gain_vs_floor": round(gf, 2),
                    "gain_vs_floor_ci": [round(gf_lo, 2), round(gf_hi, 2)],
                    "floor_source": "prior" if v_pri.mean() > v_txt.mean() else "text",
                }
            )
        out["levels"][f"L{lv}"] = rec

    lad_full, lad_part, lad_depth, lad_imgs = [], [], [], []
    hca_2, hca_3 = [], []
    for lad in ladders:
        tids = _turn_item_ids(lad)
        if not all(iid in img_ok for iid in tids):
            continue
        cs = [img_ok[iid] for iid in tids]
        depth = len(cs)
        full = float(all(c == 1.0 for c in cs))
        part = sum(cs) / depth
        pref = 0
        for c in cs:
            if c == 1.0:
                pref += 1
            else:
                break
        lad_full.append(full)
        lad_part.append(part)
        lad_depth.append(pref / depth)
        lad_imgs.append(items[tids[0]]["image_id"])
        if depth == 2:
            hca_2.append(full)
        elif depth == 3:
            hca_3.append(full)

    out["ladders"] = {
        "n_ladders": len(lad_full),
        "ladder_hca": round(100.0 * float(np.mean(lad_full)), 2) if lad_full else 0.0,
        "partial": round(100.0 * float(np.mean(lad_part)), 2) if lad_part else 0.0,
        "depth": round(100.0 * float(np.mean(lad_depth)), 2) if lad_depth else 0.0,
        "hca_2lev": round(100.0 * float(np.mean(hca_2)), 2) if hca_2 else None,
        "hca_3lev": round(100.0 * float(np.mean(hca_3)), 2) if hca_3 else None,
        "ladder_hca_ci": [round(x, 2) for x in cluster_boot(lad_imgs, np.array(lad_full), B=B, seed=seed)[1:]]
        if lad_full
        else [0.0, 0.0],
    }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Score BioMedTaxonomy-Bench Closed MCQ runs.")
    ap.add_argument("--data-dir", type=Path, default=Path("data"), help="Directory containing items.jsonl and ladders.jsonl")
    ap.add_argument("--raw-dir", type=Path, default=Path("work/raw"), help="Directory containing closed_v72_{img,text}__<model>.jsonl")
    ap.add_argument("--out-dir", type=Path, default=Path("work/scored"), help="Output directory for JSON score summary")
    ap.add_argument("--models", required=True, help="Comma-separated model names to score")
    ap.add_argument("--img-stem", default="closed_v72_img", help="Filename prefix for image condition")
    ap.add_argument("--text-stem", default="closed_v72_text", help="Filename prefix for text-only condition")
    ap.add_argument("--bootstrap", type=int, default=2000, help="Number of image-clustered bootstrap resamples")
    ap.add_argument("--seed", type=int, default=42, help="Bootstrap RNG seed")
    args = ap.parse_args()

    items = {
        r["item_id"]: r
        for r in (json.loads(line) for line in (args.data_dir / "items.jsonl").open(encoding="utf-8") if line.strip())
    }
    ladders = [
        json.loads(line)
        for line in (args.data_dir / "ladders.jsonl").open(encoding="utf-8")
        if line.strip()
    ]
    turn_of: dict[str, int] = {}
    for lad in ladders:
        for idx, iid in enumerate(_turn_item_ids(lad)):
            turn_of[iid] = idx
    prior = compute_label_prior(items, turn_of)
    for lv in (0, 1, 2):
        l_iids = [iid for iid in items if turn_of.get(iid) == lv]
        if l_iids:
            p_lv = 100.0 * float(np.mean([prior[iid] for iid in l_iids]))
            print(f"  [prior_h] L{lv} (n={len(l_iids)}): {p_lv:.1f}%")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    for m in [x.strip() for x in args.models.split(",") if x.strip()]:
        res = score_model(
            m,
            args.raw_dir,
            items,
            ladders,
            turn_of,
            prior,
            img_stem=args.img_stem,
            text_stem=args.text_stem,
            B=args.bootstrap,
            seed=args.seed,
        )
        results[m] = res
        lv = res["levels"]
        ld = res["ladders"]
        print(
            f"\n=== Closed MCQ: {m} (unparsed img={res['unparsed_img']}, text={res['unparsed_text']}) ==="
        )
        print(
            f"  L0={lv['L0']['img']:.1f}  L1={lv['L1']['img']:.1f}  "
            f"L2={lv.get('L2', {}).get('img', float('nan')):.1f} | "
            f"Ladder={ld['ladder_hca']:.1f}  Partial={ld['partial']:.1f}  Depth={ld['depth']:.1f}"
        )
        if "text" in lv["L0"]:
            print(
                f"  Text-only: L0={lv['L0']['text']:.1f} (gain={lv['L0']['gain_vs_text']:+.1f}) | "
                f"L1={lv['L1']['text']:.1f} (gain={lv['L1']['gain_vs_text']:+.1f}) | "
                f"L2={lv.get('L2', {}).get('text', float('nan')):.1f} (gain={lv.get('L2', {}).get('gain_vs_text', 0.0):+.1f})"
            )

    out_p = args.out_dir / "closed_scores.json"
    out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out_p}")


if __name__ == "__main__":
    main()
