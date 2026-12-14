#!/usr/bin/env python3
"""Compute all Section 5 analyses (Exp. 1, Exp. 2, Exp. 3) with image-clustered bootstrap CIs.

Unifies:
  - Closed-form MCQ outputs across the 14-model suite (`closed_v72_{img,text}__<model>.jsonl`)
  - Single-turn unconditioned hierarchical open-ended scored outputs (`scored_img.jsonl`)

Outputs in `--out-dir`:
  - `sec5_analyses.json`       (Exp. 1 depth survival & overconfidence, Exp. 2 open-vs-closed
                                decomposition, Exp. 3 controlled medical-vs-base pairs,
                                PMC recency slopes, and 14-model curation audit)
  - `patterns_v72_3api.json`   (Coarsest vs. finest imaging-type vision gain + Holm-corrected p-values)

Example:
  python -m eval.analyze_sec5 --data-dir ./data --work-dir ./work --out-dir ./work/sec5
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np

GEMMA4_THOUGHT_RE = re.compile(r"<\|channel>thought.*?<channel\|>", re.S)
THINK_OPEN = re.compile(r"<think>.*$", re.S | re.I)
ANS_TAG = re.compile(r"<answer>(.*?)</answer>", re.S | re.I)
BOXED_RE = re.compile(r"\\boxed\{([A-E])\}", re.I)
FINAL_ANS_RE = re.compile(
    r"(?:final\s+answer|the\s+answer|answer|option|choice)\s*(?:is|:)\s*\*?\*?\(?([A-E])\)?\*?\*?\b",
    re.I,
)
BOLD_LET_RE = re.compile(r"\*\*([A-E])(?:\.|\))?\*\*")
WORD_LET_RE = re.compile(r"\b([A-E])\b")

# (display_name, closed_raw_stem, open_model_id, group)
MODELS_14 = [
    ("Gemini 4", "gemini-4-neon", "gemini-4-neon", "frontier"),
    ("Claude Opus 5.5", "Claude-Opus-5.5", "claude-opus-5-5", "frontier"),
    ("Claude Sonnet 5.5", "Claude-Sonnet-5.5", "claude-sonnet-5-5", "frontier"),
    ("Qwen2.5-VL-7B", "Qwen2.5-VL-7B-Instruct", "Qwen2.5-VL-7B-Instruct", "general_open"),
    ("Qwen3-VL-8B", "Qwen3-VL-8B-Instruct", "Qwen3-VL-8B-Instruct", "general_open"),
    ("Gemma 4 26B-A4B", "Gemma-4-26B-A4B", "gemma-4-26B-A4B-it", "general_open"),
    ("Qwen3-VL-32B", "Qwen3-VL-32B-Instruct", "Qwen3-VL-32B-Instruct", "general_open"),
    ("QoQ-Med-VL-7B", "QoQ-Med-VL-7B", "QoQ-Med-VL-7B", "medical_open"),
    ("OctoMed-7B", "OctoMed-7B", "OctoMed-7B", "medical_open"),
    ("MediX-R1-8B", "MediX-R1-8B", "MediX-R1-8B", "medical_open"),
    ("OctoMed-8B", "OctoMed-8B", "OctoMed-8B", "medical_open"),
    ("MedGemma 2 26B-A4B", "MedGemma-2-26B-A4B", "medgemma-2-26b-a4b-it", "medical_open"),
    ("MediX-R1-30B", "MediX-R1-30B", "MediX-R1-30B", "medical_open"),
    ("Lingshu-32B", "Lingshu-32B", "Lingshu-32B", "medical_open"),
]

# Controlled medical-vs-base pairs
MED_PAIRS = [
    ("Medical RL", "QoQ-Med-VL-7B", "Qwen2.5-VL-7B"),
    ("Medical RL", "MediX-R1-8B", "Qwen3-VL-8B"),
    ("Medical RL", "MediX-R1-30B", "Qwen3-VL-32B"),
    ("Generalist SFT", "MedGemma 2 26B-A4B", "Gemma 4 26B-A4B"),
    ("Generalist SFT", "Lingshu-32B", "Qwen3-VL-32B"),
    ("MCQ-Winning SFT", "OctoMed-7B", "Qwen2.5-VL-7B"),
    ("MCQ-Winning SFT", "OctoMed-8B", "Qwen3-VL-8B"),
]


def load_jsonl(p: Path) -> list[dict[str, Any]]:
    with p.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def strip_cot(text: str | None) -> str:
    if not text:
        return ""
    s = str(text)
    s = GEMMA4_THOUGHT_RE.sub("", s)
    if "<|channel>thought" in s and "<channel|>" not in s:
        s = s.split("<|channel>thought", 1)[0]
    low = s.lower()
    if "</think>" in low:
        idx = low.rfind("</think>")
        s = s[idx + len("</think>") :]
    elif "<think>" in low:
        s = THINK_OPEN.sub("", s)
    s = s.replace("<turn|>", "").replace("<eos>", "")
    m = ANS_TAG.search(s)
    if m:
        s = m.group(1)
    return s.strip()


def extract_letter(raw_text: str | None, n_opts: int) -> str | None:
    valid = "ABCDE"[:n_opts]
    s = strip_cot(raw_text)
    if not s:
        return None
    s0 = s.lstrip("(* \n\t")
    if len(s0) >= 1 and s0[0].upper() in valid and (len(s0) == 1 or s0[1] in ".):* \n\t"):
        return s0[0].upper()
    bm = BOXED_RE.findall(s)
    if bm and bm[-1].upper() in valid:
        return bm[-1].upper()
    fm = FINAL_ANS_RE.findall(s)
    if fm:
        for cand in reversed(fm):
            if cand.upper() in valid:
                return cand.upper()
    bl = [x.upper() for x in BOLD_LET_RE.findall(s) if x.upper() in valid]
    if bl:
        return bl[-1]
    last_line = [ln.strip() for ln in s.splitlines() if ln.strip()][-1]
    ml = [x.upper() for x in WORD_LET_RE.findall(last_line) if x.upper() in valid]
    if ml:
        return ml[-1]
    ms = [x.upper() for x in WORD_LET_RE.findall(s) if x.upper() in valid]
    if ms:
        return ms[-1]
    return None


def compute_label_priors(items: list[dict[str, Any]]) -> dict[str, float]:
    cell_counts: dict[tuple[str, int], collections.Counter[str]] = collections.defaultdict(collections.Counter)
    for it in items:
        cell_counts[(it["hierarchy_key"], int(it["level"]))][it["gold"]] += 1
    modal_sets = {k: {g for g, c in cnt.items() if c == max(cnt.values())} for k, cnt in cell_counts.items()}
    return {
        it["item_id"]: (1.0 / len(modal_sets[(it["hierarchy_key"], int(it["level"]))]))
        if it["gold"] in modal_sets[(it["hierarchy_key"], int(it["level"]))]
        else 0.0
        for it in items
    }


def boot_ratio(num_by_img: dict[str, float], den_by_img: dict[str, float], B: int = 2000, seed: int = 0) -> dict[str, Any]:
    ks = sorted(den_by_img)
    nums = np.array([num_by_img.get(k, 0.0) for k in ks], dtype=np.float64)
    dens = np.array([den_by_img[k] for k in ks], dtype=np.float64)
    tot_d = float(dens.sum())
    if tot_d <= 0:
        return {"pt": None, "lo": None, "hi": None, "num": 0, "den": 0}
    pt = 100.0 * float(nums.sum()) / tot_d
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(ks), size=(B, len(ks)))
    bd = dens[idx].sum(axis=1)
    bn = nums[idx].sum(axis=1)
    valid = bd > 0
    bs = 100.0 * bn[valid] / bd[valid]
    bs.sort()
    lo = float(bs[int(0.025 * len(bs))])
    hi = float(bs[int(0.975 * len(bs)) - 1])
    return {"pt": round(pt, 2), "lo": round(lo, 2), "hi": round(hi, 2), "num": int(round(nums.sum())), "den": int(round(tot_d))}


def boot_mean_ci(by_img: dict[str, list[float]], B: int = 2000, seed: int = 0) -> dict[str, Any]:
    ks = sorted(by_img)
    if not ks:
        return {"pt": None, "lo": None, "hi": None, "n": 0, "n_img": 0}
    sums = np.array([sum(by_img[k]) for k in ks], dtype=np.float64)
    lens = np.array([len(by_img[k]) for k in ks], dtype=np.float64)
    tot = float(lens.sum())
    pt = 100.0 * float(sums.sum()) / tot
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(ks), size=(B, len(ks)))
    bs = 100.0 * sums[idx].sum(axis=1) / lens[idx].sum(axis=1)
    bs.sort()
    return {
        "pt": round(pt, 3),
        "lo": round(float(bs[int(0.025 * B)]), 3),
        "hi": round(float(bs[int(0.975 * B) - 1]), 3),
        "n": int(tot),
        "n_img": len(ks),
    }


def boot_paired_diff(a_by_img: dict[str, list[float]], b_by_img: dict[str, list[float]], B: int = 2000, seed: int = 7) -> dict[str, Any]:
    ks = sorted(set(a_by_img) & set(b_by_img))
    sa = np.array([sum(a_by_img[k]) for k in ks], dtype=np.float64)
    sb = np.array([sum(b_by_img[k]) for k in ks], dtype=np.float64)
    ln = np.array([len(a_by_img[k]) for k in ks], dtype=np.float64)
    tot = float(ln.sum())
    pt = 100.0 * float((sa - sb).sum()) / tot
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(ks), size=(B, len(ks)))
    bs = 100.0 * (sa[idx].sum(axis=1) - sb[idx].sum(axis=1)) / ln[idx].sum(axis=1)
    bs.sort()
    return {
        "diff": round(pt, 2),
        "lo": round(float(bs[int(0.025 * B)]), 2),
        "hi": round(float(bs[int(0.975 * B) - 1]), 2),
        "n": int(tot),
    }


def boot_vision_gain(
    by_img_img: dict[str, list[float]],
    by_img_txt: dict[str, list[float]],
    B: int = 2000,
    seed: int = 0,
) -> dict[str, Any]:
    ks = sorted(by_img_img)
    s_i = np.array([sum(by_img_img[k]) for k in ks], dtype=np.float64)
    s_t = np.array([sum(by_img_txt[k]) for k in ks], dtype=np.float64)
    ln = np.array([len(by_img_img[k]) for k in ks], dtype=np.float64)
    tot = float(ln.sum())
    pt = 100.0 * float(s_i.sum()) / tot - 100.0 * float(s_t.sum()) / tot
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(ks), size=(B, len(ks)))
    den = ln[idx].sum(axis=1)
    ai = 100.0 * s_i[idx].sum(axis=1) / den
    at = 100.0 * s_t[idx].sum(axis=1) / den
    bs = ai - at
    bs.sort()
    sd = float(np.std(bs)) if len(bs) > 1 else 0.0
    p_two = math.erfc((abs(pt) / sd) / math.sqrt(2.0)) if sd > 1e-9 else (0.0 if abs(pt) > 1e-9 else 1.0)
    return {
        "gain": round(pt, 2),
        "lo": round(float(bs[int(0.025 * B)]), 2),
        "hi": round(float(bs[int(0.975 * B) - 1]), 2),
        "p_two": p_two,
        "n": int(tot),
        "n_img": len(ks),
    }


def boot_paired_vg_diff(
    im_a: dict[str, list[float]],
    tx_a: dict[str, list[float]],
    im_b: dict[str, list[float]],
    tx_b: dict[str, list[float]],
    B: int = 2000,
    seed: int = 7,
) -> dict[str, Any]:
    """Paired bootstrap of `vision_gain(A) - vision_gain(B)` with identical image clusters."""
    ks = sorted(set(im_a) & set(im_b))
    sia = np.array([sum(im_a[k]) for k in ks], dtype=np.float64)
    sta = np.array([sum(tx_a[k]) for k in ks], dtype=np.float64)
    sib = np.array([sum(im_b[k]) for k in ks], dtype=np.float64)
    stb = np.array([sum(tx_b[k]) for k in ks], dtype=np.float64)
    ln = np.array([len(im_a[k]) for k in ks], dtype=np.float64)
    tot = float(ln.sum())

    def vg(si: Any, st: Any, d: Any) -> Any:
        return 100.0 * si / d - 100.0 * st / d

    pt = float(vg(sia.sum(), sta.sum(), tot) - vg(sib.sum(), stb.sum(), tot))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(ks), size=(B, len(ks)))
    den = ln[idx].sum(axis=1)
    bs = vg(sia[idx].sum(axis=1), sta[idx].sum(axis=1), den) - vg(sib[idx].sum(axis=1), stb[idx].sum(axis=1), den)
    bs.sort()
    return {
        "diff": round(pt, 2),
        "lo": round(float(bs[int(0.025 * B)]), 2),
        "hi": round(float(bs[int(0.975 * B) - 1]), 2),
    }


def holm_adjust(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, pvals[idx] * (m - rank)))
        adj[idx] = running
    return adj


def _find_raw(search_dirs: list[Path], filename: str) -> Path:
    for d in search_dirs:
        p = d / filename
        if p.exists():
            return p
    raise FileNotFoundError(f"Could not find {filename} in {[str(d) for d in search_dirs]}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Compute Section 5 analyses (Exp. 1-3) for BioMedTaxonomy-Bench.")
    ap.add_argument("--data-dir", type=Path, default=Path("data"), help="Directory with items.jsonl, ladders.jsonl, and optional lit_metadata.csv")
    ap.add_argument("--work-dir", type=Path, default=Path("work"), help="Working directory containing raw/ and scored/ subdirectories")
    ap.add_argument("--closed-raw-dirs", type=str, default=None, help="Comma-separated directories to search for closed_v72_{img,text}__*.jsonl (defaults to <work-dir>/raw)")
    ap.add_argument("--open-scored", type=Path, default=None, help="Path to scored_img.jsonl (defaults to <work-dir>/scored/scored_img.jsonl)")
    ap.add_argument("--out-dir", type=Path, default=None, help="Output directory (defaults to <work-dir>/sec5)")
    ap.add_argument("--bootstrap", type=int, default=2000, help="Bootstrap resamples (default: 2000)")
    args = ap.parse_args()

    boot_b = args.bootstrap
    out_dir = args.out_dir or (args.work_dir / "sec5")
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_dirs = (
        [Path(x.strip()) for x in args.closed_raw_dirs.split(",") if x.strip()]
        if args.closed_raw_dirs
        else [args.work_dir / "raw"]
    )
    open_scored_path = args.open_scored or (args.work_dir / "scored" / "scored_img.jsonl")

    items = load_jsonl(args.data_dir / "items.jsonl")
    ladders = load_jsonl(args.data_dir / "ladders.jsonl")
    items_by_id = {it["item_id"]: it for it in items}
    ladders_by_id = {lad["ladder_id"]: lad for lad in ladders}
    prior_hit = compute_label_priors(items)

    hits_img: dict[str, dict[str, float]] = {}
    hits_txt: dict[str, dict[str, float]] = {}
    active_models = []
    for disp, cstem, oid, grp in MODELS_14:
        try:
            p_img = _find_raw(raw_dirs, f"closed_v72_img__{cstem}.jsonl")
            p_txt = _find_raw(raw_dirs, f"closed_v72_text__{cstem}.jsonl")
        except FileNotFoundError:
            try:
                p_img = _find_raw(raw_dirs, f"closed_v72_img__{oid}.jsonl")
                p_txt = _find_raw(raw_dirs, f"closed_v72_text__{oid}.jsonl")
            except FileNotFoundError:
                print(f"[warn] Skipping {disp}: closed raw files not found.")
                continue
        hi, ht = {}, {}
        for r in load_jsonl(p_img):
            it = items_by_id[r["item_id"]]
            hi[it["item_id"]] = 1.0 if extract_letter(r.get("text"), int(it.get("n_options") or len(it["options"]))) == it["answer"] else 0.0
        for r in load_jsonl(p_txt):
            it = items_by_id[r["item_id"]]
            ht[it["item_id"]] = 1.0 if extract_letter(r.get("text"), int(it.get("n_options") or len(it["options"]))) == it["answer"] else 0.0
        assert len(hi) == len(items) and len(ht) == len(items), f"Missing items for {disp}: {len(hi)}/{len(ht)}"
        hits_img[disp] = hi
        hits_txt[disp] = ht
        active_models.append((disp, cstem, oid, grp))

    if not active_models:
        raise SystemExit("No models found in --closed-raw-dirs.")

    open_rows_raw = load_jsonl(open_scored_path)
    open_id_to_disp = {oid: disp for disp, _, oid, _ in active_models}
    open_id_to_disp.update({cstem: disp for disp, cstem, _, _ in active_models})
    open_by_m: dict[str, dict[str, dict[str, Any]]] = collections.defaultdict(dict)
    for r in open_rows_raw:
        disp = open_id_to_disp.get(r["model"], r["model"])
        if disp in hits_img:
            open_by_m[disp][r["ladder_id"]] = r
    open_lids = sorted(set.intersection(*(set(v.keys()) for v in open_by_m.values())))
    print(f"Loaded {len(open_by_m)} open models x {len(open_lids)} multi-level ladders.")

    # EXP 1: Conditional survival, 3-level matched cohort, & overconfidence ratio
    exp1: dict[str, Any] = {}
    for disp, _, _, _ in active_models:
        if disp not in open_by_m:
            continue
        rows = [open_by_m[disp][lid] for lid in open_lids]
        num_l1_g_l0: dict[str, float] = collections.defaultdict(float)
        den_l1_g_l0: dict[str, float] = collections.defaultdict(float)
        num_l2_g_l1: dict[str, float] = collections.defaultdict(float)
        den_l2_g_l1: dict[str, float] = collections.defaultdict(float)
        num_oc: dict[str, float] = collections.defaultdict(float)
        den_oc: dict[str, float] = collections.defaultdict(float)
        num_oc2: dict[str, float] = collections.defaultdict(float)
        den_oc2: dict[str, float] = collections.defaultdict(float)
        b3_l0, b3_l1, b3_l2 = collections.defaultdict(list), collections.defaultdict(list), collections.defaultdict(list)
        all_l0, all_l1, all_l2, all_full = (
            collections.defaultdict(list),
            collections.defaultdict(list),
            collections.defaultdict(list),
            collections.defaultdict(list),
        )
        all_wsib, all_stopc = collections.defaultdict(list), collections.defaultdict(list)

        for r in rows:
            im = r["image_id"]
            h = r["hits"]
            b = r["bucket"]
            all_l0[im].append(float(h[0]))
            all_l1[im].append(float(h[1]))
            all_full[im].append(float(b == "full_hit"))
            is_wsib = b in ("wrong_sib_L1", "wrong_sib_L2")
            is_stopc = b in ("stopped_coarse_L0", "stopped_coarse_L1")
            all_wsib[im].append(float(is_wsib))
            all_stopc[im].append(float(is_stopc))

            if h[0]:
                den_l1_g_l0[im] += 1.0
                if h[1]:
                    num_l1_g_l0[im] += 1.0
            if is_wsib or is_stopc:
                den_oc[im] += 1.0
                if is_wsib:
                    num_oc[im] += 1.0
            if r["n_levels"] == 3:
                all_l2[im].append(float(h[2]))
                b3_l0[im].append(float(h[0]))
                b3_l1[im].append(float(h[1]))
                b3_l2[im].append(float(h[2]))
                if h[1]:
                    den_l2_g_l1[im] += 1.0
                    if h[2]:
                        num_l2_g_l1[im] += 1.0
                if b in ("wrong_sib_L2", "stopped_coarse_L1"):
                    den_oc2[im] += 1.0
                    if b == "wrong_sib_L2":
                        num_oc2[im] += 1.0

        exp1[disp] = {
            "L0": boot_mean_ci(all_l0, B=boot_b),
            "L1": boot_mean_ci(all_l1, B=boot_b),
            "L2": boot_mean_ci(all_l2, B=boot_b),
            "full": boot_mean_ci(all_full, B=boot_b),
            "cohort_3lev": {
                "L0": boot_mean_ci(b3_l0, B=boot_b),
                "L1": boot_mean_ci(b3_l1, B=boot_b),
                "L2": boot_mean_ci(b3_l2, B=boot_b),
            },
            "P_L1_given_L0": boot_ratio(num_l1_g_l0, den_l1_g_l0, B=boot_b),
            "P_L2_given_L1": boot_ratio(num_l2_g_l1, den_l2_g_l1, B=boot_b),
            "overconf_L0_misses": boot_ratio(num_oc, den_oc, B=boot_b),
            "overconf_L1_misses": boot_ratio(num_oc2, den_oc2, B=boot_b),
            "wrong_sib": boot_mean_ci(all_wsib, B=boot_b),
            "stopped_coarse": boot_mean_ci(all_stopc, B=boot_b),
        }

    # EXP 2A: Matched open-vs-closed error decomposition
    exp2_decomp: dict[str, Any] = {}
    for disp, _, _, _ in active_models:
        if disp not in open_by_m:
            continue
        b_cls, b_opn = collections.defaultdict(list), collections.defaultdict(list)
        b_l2_cls, b_l2_opn = collections.defaultdict(list), collections.defaultdict(list)
        quad: collections.Counter[tuple[int, int]] = collections.Counter()
        for lid in open_lids:
            lad = ladders_by_id[lid]
            r = open_by_m[disp][lid]
            im = r["image_id"]
            ts = [
                t
                for t in sorted(lad["turns"], key=lambda x: x["turn"])
                if items_by_id[t["item_id"]].get("granularity_role", "level") in ("level", "beyond_image")
            ]
            c_full = float(all(hits_img[disp][t["item_id"]] == 1.0 for t in ts))
            o_full = float(r["bucket"] == "full_hit")
            b_cls[im].append(c_full)
            b_opn[im].append(o_full)
            quad[(int(c_full), int(o_full))] += 1
            if r["n_levels"] == 3 and len(ts) >= 3:
                b_l2_cls[im].append(hits_img[disp][ts[2]["item_id"]])
                b_l2_opn[im].append(float(r["hits"][2]))

        rc = boot_mean_ci(b_cls, B=boot_b)
        ro = boot_mean_ci(b_opn, B=boot_b)
        rg = boot_paired_diff(b_cls, b_opn, B=boot_b)
        vis_ceil_err = round(100.0 - rc["pt"], 2)
        open_tot_err = round(100.0 - ro["pt"], 2)
        vis_share = round(100.0 * vis_ceil_err / open_tot_err, 1) if open_tot_err > 0 else 0.0
        n_tot = len(open_lids)
        exp2_decomp[disp] = {
            "n_ladders": n_tot,
            "closed_hca": rc,
            "open_full": ro,
            "visual_ceiling_err": vis_ceil_err,
            "open_recall_gap": rg,
            "visual_share_of_open_err_pct": vis_share,
            "quad_pct": {
                "both_ok": round(100.0 * quad[(1, 1)] / n_tot, 2),
                "closed_only": round(100.0 * quad[(1, 0)] / n_tot, 2),
                "open_only": round(100.0 * quad[(0, 1)] / n_tot, 2),
                "both_err": round(100.0 * quad[(0, 0)] / n_tot, 2),
            },
            "L2_closed": boot_mean_ci(b_l2_cls, B=boot_b),
            "L2_open": boot_mean_ci(b_l2_opn, B=boot_b),
            "L2_gap": boot_paired_diff(b_l2_cls, b_l2_opn, B=boot_b),
        }

    # EXP 2B: Imaging-type vision gain (coarsest vs finest)
    mt_norm = lambda s: s.replace("optical imaging: ", "")
    modalities = sorted({mt_norm(items_by_id[lad["turns"][0]["item_id"]]["modality"]) for lad in ladders})
    api3 = [d for d, _, _, g in active_models if g == "frontier"]
    open11 = [d for d, _, _, g in active_models if g in ("general_open", "medical_open")]

    pos_items: dict[str, list[dict[str, Any]]] = {"coarsest": [], "finest": []}
    for lad in ladders:
        ts = sorted(lad["turns"], key=lambda t: t["turn"])
        lvl_ts = [t for t in ts if items_by_id[t["item_id"]].get("granularity_role", "level") == "level"]
        use = lvl_ts if len(lvl_ts) >= 2 else ts
        pos_items["coarsest"].append(items_by_id[use[0]["item_id"]])
        pos_items["finest"].append(items_by_id[use[-1]["item_id"]])

    cells = []
    for grp_name, mlist in [("API", api3), ("open", open11)]:
        if not mlist:
            continue
        for pos in ("coarsest", "finest"):
            for mod in modalities + ["ALL"]:
                sub = [it for it in pos_items[pos] if mod == "ALL" or mt_norm(it["modality"]) == mod]
                bi, bt, bp = collections.defaultdict(list), collections.defaultdict(list), collections.defaultdict(list)
                for it in sub:
                    im, iid = it["image_id"], it["item_id"]
                    bi[im].append(sum(hits_img[m][iid] for m in mlist) / len(mlist))
                    bt[im].append(sum(hits_txt[m][iid] for m in mlist) / len(mlist))
                    bp[im].append(prior_hit[iid])
                g = boot_vision_gain(bi, bt, B=max(boot_b, 5000), seed=0)
                img_acc = boot_mean_ci(bi, B=500, seed=0)["pt"]
                txt_acc = boot_mean_ci(bt, B=500, seed=0)["pt"]
                pri_acc = boot_mean_ci(bp, B=500, seed=0)["pt"]
                cells.append(
                    {
                        "group": grp_name,
                        "position": pos,
                        "modality": mod,
                        "n": len(sub),
                        "img": img_acc,
                        "err": round(100.0 - img_acc, 2),
                        "text": txt_acc,
                        "prior": pri_acc,
                        "gain": g["gain"],
                        "lo": g["lo"],
                        "hi": g["hi"],
                        "p_raw": g["p_two"],
                    }
                )

    non_all_idx = [i for i, c in enumerate(cells) if c["modality"] != "ALL"]
    for i, pa in zip(non_all_idx, holm_adjust([cells[i]["p_raw"] for i in non_all_idx])):
        cells[i]["p_holm"] = pa
    for c in cells:
        c.setdefault("p_holm", c["p_raw"])

    fixed_opt: dict[str, dict[str, Any]] = {}
    if api3:
        for kopt in (2, 3, 4, 5):
            fixed_opt[str(kopt)] = {}
            for pos in ("coarsest", "finest"):
                sub = [it for it in pos_items[pos] if int(it.get("n_options") or len(it["options"])) == kopt]
                bi, bt = collections.defaultdict(list), collections.defaultdict(list)
                for it in sub:
                    im, iid = it["image_id"], it["item_id"]
                    bi[im].append(sum(hits_img[m][iid] for m in api3) / len(api3))
                    bt[im].append(sum(hits_txt[m][iid] for m in api3) / len(api3))
                fixed_opt[str(kopt)][pos] = boot_vision_gain(bi, bt, B=boot_b)

    patterns_3api = {
        "n_tests": len(non_all_idx),
        "modalities": modalities,
        "api_models": api3,
        "open_models": open11,
        "cells": cells,
        "fixed_option_count_api": fixed_opt,
    }
    (out_dir / "patterns_v72_3api.json").write_text(json.dumps(patterns_3api, indent=2), encoding="utf-8")

    # EXP 3: Controlled Medical Post-Training Deltas
    all_by_lv = {lv: [it for it in items if int(it["level"]) == lv] for lv in (0, 1, 2)}
    lvl_items = [it for it in items if it.get("granularity_role", "level") == "level"]
    cxr_lit = [
        it
        for it in lvl_items
        if it["source_group"] != "bench"
        and mt_norm(it["modality"]) == "x-ray imaging"
        and "chest" in it["hierarchy_key"].lower()
        and int(it["level"]) in (0, 1)
    ]
    cxr_bench = [
        it
        for it in lvl_items
        if it["source_group"] == "bench"
        and mt_norm(it["modality"]) == "x-ray imaging"
        and any(k in it["hierarchy_key"].lower() for k in ("chestx", "nih-chest"))
        and int(it["level"]) in (0, 1)
    ]

    def closed_by_img(sub_items: list[dict[str, Any]], m: str, cond: str = "img") -> dict[str, list[float]]:
        d: dict[str, list[float]] = collections.defaultdict(list)
        src = hits_img[m] if cond == "img" else (hits_txt[m] if cond == "txt" else prior_hit)
        for it in sub_items:
            d[it["image_id"]].append(src[it["item_id"]])
        return d

    def hca_by_img(m: str) -> dict[str, list[float]]:
        d: dict[str, list[float]] = collections.defaultdict(list)
        for lad in ladders:
            ts = sorted(lad["turns"], key=lambda t: t["turn"])
            d[lad["image_id"]].append(float(all(hits_img[m][t["item_id"]] == 1.0 for t in ts)))
        return d

    exp3_pairs = []
    for regime, med, base in MED_PAIRS:
        if med not in hits_img or base not in hits_img:
            continue
        cxr_m_lit = boot_mean_ci(closed_by_img(cxr_lit, med, "img"), B=boot_b)["pt"]
        cxr_m_ben = boot_mean_ci(closed_by_img(cxr_bench, med, "img"), B=boot_b)["pt"]
        cxr_b_lit = boot_mean_ci(closed_by_img(cxr_lit, base, "img"), B=boot_b)["pt"]
        cxr_b_ben = boot_mean_ci(closed_by_img(cxr_bench, base, "img"), B=boot_b)["pt"]

        rec: dict[str, Any] = {
            "regime": regime,
            "med": med,
            "base": base,
            "d_L0_txt": boot_paired_diff(closed_by_img(all_by_lv[0], med, "txt"), closed_by_img(all_by_lv[0], base, "txt"), B=boot_b),
            "d_L0_img": boot_paired_diff(closed_by_img(all_by_lv[0], med, "img"), closed_by_img(all_by_lv[0], base, "img"), B=boot_b),
            "d_L0_vg": boot_paired_vg_diff(
                closed_by_img(all_by_lv[0], med, "img"), closed_by_img(all_by_lv[0], med, "txt"),
                closed_by_img(all_by_lv[0], base, "img"), closed_by_img(all_by_lv[0], base, "txt"),
                B=boot_b,
            ),
            "d_L1_vg": boot_paired_vg_diff(
                closed_by_img(all_by_lv[1], med, "img"), closed_by_img(all_by_lv[1], med, "txt"),
                closed_by_img(all_by_lv[1], base, "img"), closed_by_img(all_by_lv[1], base, "txt"),
                B=boot_b,
            ),
            "d_L2_vg": boot_paired_vg_diff(
                closed_by_img(all_by_lv[2], med, "img"), closed_by_img(all_by_lv[2], med, "txt"),
                closed_by_img(all_by_lv[2], base, "img"), closed_by_img(all_by_lv[2], base, "txt"),
                B=boot_b,
            ),
            "d_HCA": boot_paired_diff(hca_by_img(med), hca_by_img(base), B=boot_b),
            "cxr": {
                "med_lit": cxr_m_lit,
                "med_bench": cxr_m_ben,
                "med_lit_minus_bench": round(cxr_m_lit - cxr_m_ben, 2),
                "base_lit": cxr_b_lit,
                "base_bench": cxr_b_ben,
                "base_lit_minus_bench": round(cxr_b_lit - cxr_b_ben, 2),
                "d_med_minus_base_lit": boot_paired_diff(closed_by_img(cxr_lit, med, "img"), closed_by_img(cxr_lit, base, "img"), B=boot_b),
                "d_med_minus_base_bench": boot_paired_diff(closed_by_img(cxr_bench, med, "img"), closed_by_img(cxr_bench, base, "img"), B=boot_b),
                "did_lit_vs_bench": round((cxr_m_lit - cxr_b_lit) - (cxr_m_ben - cxr_b_ben), 2),
            },
        }
        if med in open_by_m and base in open_by_m:
            def opn_map(m: str, fn: Any, three_only: bool = False) -> dict[str, list[float]]:
                d: dict[str, list[float]] = collections.defaultdict(list)
                for lid in open_lids:
                    r = open_by_m[m][lid]
                    if three_only and r["n_levels"] != 3:
                        continue
                    d[r["image_id"]].append(float(fn(r)))
                return d

            rec["open"] = {
                "d_L0": boot_paired_diff(opn_map(med, lambda r: r["hits"][0]), opn_map(base, lambda r: r["hits"][0]), B=boot_b),
                "d_L1": boot_paired_diff(opn_map(med, lambda r: r["hits"][1]), opn_map(base, lambda r: r["hits"][1]), B=boot_b),
                "d_L2": boot_paired_diff(opn_map(med, lambda r: r["hits"][2], True), opn_map(base, lambda r: r["hits"][2], True), B=boot_b),
                "d_full": boot_paired_diff(opn_map(med, lambda r: r["bucket"] == "full_hit"), opn_map(base, lambda r: r["bucket"] == "full_hit"), B=boot_b),
                "d_off_tax": boot_paired_diff(opn_map(med, lambda r: r["bucket"] == "off_taxonomy"), opn_map(base, lambda r: r["bucket"] == "off_taxonomy"), B=boot_b),
                "d_stop_c": boot_paired_diff(
                    opn_map(med, lambda r: r["bucket"] in ("stopped_coarse_L0", "stopped_coarse_L1")),
                    opn_map(base, lambda r: r["bucket"] in ("stopped_coarse_L0", "stopped_coarse_L1")),
                    B=boot_b,
                ),
                "d_wrong_sib": boot_paired_diff(
                    opn_map(med, lambda r: r["bucket"] in ("wrong_sib_L1", "wrong_sib_L2")),
                    opn_map(base, lambda r: r["bucket"] in ("wrong_sib_L1", "wrong_sib_L2")),
                    B=boot_b,
                ),
            }
        else:
            rec["open"] = None
        exp3_pairs.append(rec)

    # EXP 3B & 3C: PMC Recency Slopes & Curation Audit (if lit_metadata.csv is present)
    recency_3api: dict[str, Any] = {}
    curation_audit_14: dict[str, Any] = {}
    lit_meta_path = args.data_dir / "lit_metadata.csv"
    if lit_meta_path.exists():
        img_pub_year: dict[str, int] = {}
        with lit_meta_path.open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                im = (row.get("image_id") or "").strip()
                m_yr = re.match(r"(\d{4})", (row.get("publication date") or row.get("publication_date") or "").strip())
                if im and m_yr:
                    img_pub_year[im] = int(m_yr.group(1))

        dated_lit = [it for it in lvl_items if it["source_group"] != "bench" and it["image_id"] in img_pub_year]
        cell_y: dict[tuple[str, int], list[int]] = collections.defaultdict(list)
        for it in dated_lit:
            cell_y[(it["hierarchy_key"], int(it["level"]))].append(img_pub_year[it["image_id"]])
        cell_ym = {k: sum(v) / len(v) for k, v in cell_y.items()}

        gen4 = [d for d, _, _, g in active_models if g == "general_open"]
        med7 = [d for d, _, _, g in active_models if g == "medical_open"]
        for gname, mlist in [("API_3", api3), ("Open_Gen_4", gen4), ("Open_Med_7", med7)]:
            if not mlist or not dated_lit:
                continue
            cell_acc: dict[tuple[str, int], list[float]] = collections.defaultdict(list)
            item_score = {}
            for it in dated_lit:
                sc = 100.0 * sum(hits_img[m][it["item_id"]] for m in mlist) / len(mlist)
                item_score[it["item_id"]] = sc
                cell_acc[(it["hierarchy_key"], int(it["level"]))].append(sc)
            cell_am = {k: sum(v) / len(v) for k, v in cell_acc.items()}
            by_img_xy = collections.defaultdict(list)
            for it in dated_lit:
                ck = (it["hierarchy_key"], int(it["level"]))
                dx = (img_pub_year[it["image_id"]] - cell_ym[ck]) / 10.0
                dy = item_score[it["item_id"]] - cell_am[ck]
                by_img_xy[it["image_id"]].append((dx * dy, dx * dx))
            ks = sorted(by_img_xy)
            sx_y = np.array([sum(a for a, _ in by_img_xy[k]) for k in ks])
            sx_x = np.array([sum(b for _, b in by_img_xy[k]) for k in ks])
            pt = float(sx_y.sum() / max(1e-9, sx_x.sum()))
            rng = np.random.default_rng(0)
            idx = rng.integers(0, len(ks), size=(boot_b, len(ks)))
            bs = sx_y[idx].sum(axis=1) / np.maximum(1e-9, sx_x[idx].sum(axis=1))
            bs.sort()
            recency_3api[gname] = {
                "slope_per_decade": round(pt, 2),
                "lo": round(float(bs[int(0.025 * boot_b)]), 2),
                "hi": round(float(bs[int(0.975 * boot_b) - 1]), 2),
            }

        if api3 and all(m in open_by_m for m in api3):
            dated_open_lids = [lid for lid in open_lids if ladders_by_id[lid]["image_id"] in img_pub_year]
            open_cell_y = collections.defaultdict(list)
            for lid in dated_open_lids:
                im = ladders_by_id[lid]["image_id"]
                hk = items_by_id[ladders_by_id[lid]["turns"][0]["item_id"]]["hierarchy_key"]
                open_cell_y[hk].append(img_pub_year[im])
            open_cell_ym = {k: sum(v) / len(v) for k, v in open_cell_y.items()}
            open_cell_a = collections.defaultdict(list)
            lad_sc = {}
            for lid in dated_open_lids:
                hk = items_by_id[ladders_by_id[lid]["turns"][0]["item_id"]]["hierarchy_key"]
                sc = 100.0 * sum(1.0 if open_by_m[m][lid]["bucket"] == "full_hit" else 0.0 for m in api3) / len(api3)
                lad_sc[lid] = sc
                open_cell_a[hk].append(sc)
            open_cell_am = {k: sum(v) / len(v) for k, v in open_cell_a.items()}
            by_img_oxy = collections.defaultdict(list)
            for lid in dated_open_lids:
                im = ladders_by_id[lid]["image_id"]
                hk = items_by_id[ladders_by_id[lid]["turns"][0]["item_id"]]["hierarchy_key"]
                dx = (img_pub_year[im] - open_cell_ym[hk]) / 10.0
                dy = lad_sc[lid] - open_cell_am[hk]
                by_img_oxy[im].append((dx * dy, dx * dx))
            ks = sorted(by_img_oxy)
            sx_y = np.array([sum(a for a, _ in by_img_oxy[k]) for k in ks])
            sx_x = np.array([sum(b for _, b in by_img_oxy[k]) for k in ks])
            pt = float(sx_y.sum() / max(1e-9, sx_x.sum()))
            rng = np.random.default_rng(0)
            idx = rng.integers(0, len(ks), size=(boot_b, len(ks)))
            bs = sx_y[idx].sum(axis=1) / np.maximum(1e-9, sx_x[idx].sum(axis=1))
            bs.sort()
            recency_3api["API_3_Open_Full"] = {
                "slope_per_decade": round(pt, 2),
                "lo": round(float(bs[int(0.025 * boot_b)]), 2),
                "hi": round(float(bs[int(0.975 * boot_b) - 1]), 2),
                "n_dated_ladders": len(dated_open_lids),
            }

        def audit_slice_14(sub_items: list[dict[str, Any]]) -> dict[str, Any]:
            imgs_set = {it["image_id"] for it in sub_items}
            lids_set = {it["ladder_id"] for it in sub_items if api3 and it["ladder_id"] in open_by_m.get(api3[0], {})}
            bp = collections.defaultdict(list)
            for it in sub_items:
                bp[it["image_id"]].append(prior_hit[it["item_id"]])
            res: dict[str, Any] = {
                "n_items": len(sub_items),
                "n_images": len(imgs_set),
                "prior": boot_mean_ci(bp, B=500)["pt"],
            }
            for gname, mlist in [("API", api3), ("Open_Gen", gen4), ("Open_Med", med7)]:
                if not mlist:
                    continue
                bi, bt = collections.defaultdict(list), collections.defaultdict(list)
                for it in sub_items:
                    im, iid = it["image_id"], it["item_id"]
                    bi[im].append(sum(hits_img[m][iid] for m in mlist) / len(mlist))
                    bt[im].append(sum(hits_txt[m][iid] for m in mlist) / len(mlist))
                res[gname] = {
                    "img": boot_mean_ci(bi, B=500)["pt"],
                    "text": boot_mean_ci(bt, B=500)["pt"],
                    "gain": boot_vision_gain(bi, bt, B=boot_b),
                }
            if api3 and lids_set:
                bf, bd = collections.defaultdict(list), collections.defaultdict(list)
                for lid in sorted(lids_set):
                    im = ladders_by_id[lid]["image_id"]
                    bf[im].append(sum(1.0 if open_by_m[m][lid]["bucket"] == "full_hit" else 0.0 for m in api3) / len(api3))
                    bd[im].append(sum(open_by_m[m][lid]["depth_frac"] for m in api3) / len(api3))
                res["API_Open"] = {
                    "full": boot_mean_ci(bf, B=500)["pt"] if bf else None,
                    "depth": boot_mean_ci(bd, B=500)["pt"] if bd else None,
                }
            return res

        lit_items = [it for it in lvl_items if it["source_group"] != "bench"]
        bench_items = [it for it in lvl_items if it["source_group"] == "bench"]
        mri_lit = [it for it in lit_items if mt_norm(it["modality"]) == "magnetic resonance imaging" and int(it["level"]) in (0, 1)]
        mri_bench = [it for it in bench_items if mt_norm(it["modality"]) == "magnetic resonance imaging" and int(it["level"]) in (0, 1)]
        curation_audit_14 = {
            "n_api": len(api3),
            "n_gen": len(gen4),
            "n_med": len(med7),
            "overall": {"lit": audit_slice_14(lit_items), "bench": audit_slice_14(bench_items)},
            "matched_cxr_L0L1": {"lit": audit_slice_14(cxr_lit), "bench": audit_slice_14(cxr_bench)},
            "matched_brain_mri_L0L1": {"lit": audit_slice_14(mri_lit), "bench": audit_slice_14(mri_bench)},
            "recency_buckets": {
                "PMC_<2020": audit_slice_14([it for it in dated_lit if img_pub_year[it["image_id"]] < 2020]),
                "PMC_2020_2023": audit_slice_14([it for it in dated_lit if 2020 <= img_pub_year[it["image_id"]] <= 2023]),
                "PMC_2024": audit_slice_14([it for it in dated_lit if img_pub_year[it["image_id"]] == 2024]),
                "PMC_2025_2026": audit_slice_14([it for it in dated_lit if img_pub_year[it["image_id"]] >= 2025]),
                "PMC_2026_only": audit_slice_14([it for it in dated_lit if img_pub_year[it["image_id"]] == 2026]),
            },
        }

    out = {
        "n_models": len(active_models),
        "n_ladders": len(open_lids),
        "exp1": exp1,
        "exp2_open_closed_decomp": exp2_decomp,
        "exp2_patterns_3api_summary": {f"{c['group']}_{c['position']}": c for c in cells if c["modality"] == "ALL"},
        "exp3_med_pairs": exp3_pairs,
        "exp3_recency_slopes": recency_3api,
        "curation_audit_14": curation_audit_14,
    }
    out_path = out_dir / "sec5_analyses.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved -> {out_path} and {out_dir / 'patterns_v72_3api.json'}")


if __name__ == "__main__":
    main()
