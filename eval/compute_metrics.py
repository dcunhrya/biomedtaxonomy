#!/usr/bin/env python3
"""Compute comprehensive BioMedTaxonomy-Bench metrics with image-clustered bootstrap resamples.

Outputs under `--out-dir`:
  - `closed_metrics_v72.json`      (per-level L0/L1/L2, overall, text floor, label prior, vision gain,
                                    2/3-turn HCA/Partial/Depth, granularity_set vs level vs beyond_image)
  - `patterns_v72.json`            (coarsest vs finest imaging-type vision gain + Holm-corrected p-values)
  - `open_jev_metrics_v72.json`    (optional per-turn BioMed-Jev 8-class shares + controlled-pair CIs)
  - `contamination_audit_v72.json` (literature vs public dataset audit & PMC recency slopes)
  - `SUMMARY_v72.md`               (human-readable verification report)

Example:
  python -m eval.compute_metrics --data-dir ./data --raw-dir ./work/raw --out-dir ./work/metrics
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import math
import random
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

MODEL_GROUPS = {
    "frontier": ["gemini-4-neon", "Claude-Opus-5.5", "Claude-Sonnet-5.5", "claude-opus-5-5", "claude-sonnet-5-5"],
    "general_open": [
        "Qwen4-35B-A3B",
        "InternVL3.5-38B",
        "Qwen3-VL-32B-Instruct",
        "Gemma-4-26B-A4B",
        "gemma-4-26B-A4B-it",
        "Qwen3-VL-8B-Instruct",
        "Qwen2.5-VL-7B-Instruct",
        "Gemma-4-E4B",
        "Qwen3-VL-2B-Instruct",
    ],
    "medical_open": [
        "MedGemma-2-26B-A4B",
        "medgemma-2-26b-a4b-it",
        "MediX-R1-30B",
        "Lingshu-32B",
        "OctoMed-8B",
        "MediX-R1-8B",
        "OctoMed-7B",
        "QoQ-Med-VL-7B",
        "MedGemma-2-E4B",
        "MediX-R1-2B",
    ],
}

CONTROLLED_PAIRS = [
    ("MedGemma-2-E4B", "Gemma-4-E4B", "MedGemma-2-E4B - Gemma-4-E4B"),
    ("MedGemma-2-26B-A4B", "Gemma-4-26B-A4B", "MedGemma-2-26B-A4B - Gemma-4-26B-A4B"),
    ("medgemma-2-26b-a4b-it", "gemma-4-26B-A4B-it", "MedGemma-2-26B-A4B - Gemma-4-26B-A4B"),
    ("OctoMed-8B", "Qwen3-VL-8B-Instruct", "OctoMed-8B - Qwen3-VL-8B"),
    ("MediX-R1-8B", "Qwen3-VL-8B-Instruct", "MediX-R1-8B - Qwen3-VL-8B"),
    ("MediX-R1-30B", "Qwen3-VL-32B-Instruct", "MediX-R1-30B - Qwen3-VL-32B"),
    ("Lingshu-32B", "Qwen3-VL-32B-Instruct", "Lingshu-32B - Qwen3-VL-32B"),
    ("OctoMed-7B", "Qwen2.5-VL-7B-Instruct", "OctoMed-7B - Qwen2.5-VL-7B"),
    ("QoQ-Med-VL-7B", "Qwen2.5-VL-7B-Instruct", "QoQ-Med-VL-7B - Qwen2.5-VL-7B"),
    ("MediX-R1-2B", "Qwen3-VL-2B-Instruct", "MediX-R1-2B - Qwen3-VL-2B"),
    ("Qwen3-VL-32B-Instruct", "Qwen3-VL-8B-Instruct", "Qwen3-VL-32B - Qwen3-VL-8B"),
    ("Gemma-4-26B-A4B", "Gemma-4-E4B", "Gemma-4-26B-A4B - Gemma-4-E4B"),
    ("MedGemma-2-26B-A4B", "MedGemma-2-E4B", "MedGemma-2-26B-A4B - MedGemma-2-E4B"),
]


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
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
    """Parse final option letter for both direct-answer and reasoning models."""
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


def boot_mean_ci(by_img: dict[str, list[float]], B: int = 2000, seed: int = 0) -> dict[str, Any]:
    ks = sorted(by_img)
    if not ks:
        return {"pt": None, "lo": None, "hi": None, "n": 0, "n_img": 0}
    sums = np.array([sum(by_img[k]) for k in ks], dtype=np.float64)
    lens = np.array([len(by_img[k]) for k in ks], dtype=np.float64)
    tot_n = int(lens.sum())
    pt = float(100.0 * sums.sum() / tot_n)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(ks), size=(B, len(ks)))
    bs = 100.0 * sums[idx].sum(axis=1) / lens[idx].sum(axis=1)
    bs.sort()
    return {
        "pt": round(pt, 2),
        "lo": round(float(bs[int(0.025 * B)]), 2),
        "hi": round(float(bs[int(0.975 * B) - 1]), 2),
        "n": tot_n,
        "n_img": len(ks),
    }


def boot_vision_gain(
    by_img_img: dict[str, list[float]],
    by_img_txt: dict[str, list[float]],
    B: int = 2000,
    seed: int = 0,
) -> dict[str, Any]:
    ks = sorted(by_img_img)
    if not ks:
        return {"gain": None, "lo": None, "hi": None, "p_two": None}
    s_i = np.array([sum(by_img_img[k]) for k in ks], dtype=np.float64)
    s_t = np.array([sum(by_img_txt[k]) for k in ks], dtype=np.float64)
    ln = np.array([len(by_img_img[k]) for k in ks], dtype=np.float64)
    tot_n = int(ln.sum())
    pt = float(100.0 * s_i.sum() / tot_n - 100.0 * s_t.sum() / tot_n)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(ks), size=(B, len(ks)))
    den = ln[idx].sum(axis=1)
    bs = 100.0 * s_i[idx].sum(axis=1) / den - 100.0 * s_t[idx].sum(axis=1) / den
    bs.sort()
    sd = float(np.std(bs)) if len(bs) > 1 else 0.0
    p_two = math.erfc((abs(pt) / sd) / math.sqrt(2.0)) if sd > 1e-9 else (0.0 if abs(pt) > 1e-9 else 1.0)
    return {
        "gain": round(pt, 2),
        "lo": round(float(bs[int(0.025 * B)]), 2),
        "hi": round(float(bs[int(0.975 * B) - 1]), 2),
        "p_two": p_two,
        "n": tot_n,
        "n_img": len(ks),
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


def compute_ladder_metrics(
    ladders: list[dict[str, Any]],
    items_by_id: dict[str, dict[str, Any]],
    hit_map: dict[str, float],
    *,
    level_only: bool = False,
    B: int = 2000,
) -> dict[str, Any]:
    out = {}
    for tag, n_filt in [("all", None), ("2turn", 2), ("3turn", 3)]:
        by_img_hca = collections.defaultdict(list)
        by_img_part = collections.defaultdict(list)
        by_img_dep = collections.defaultdict(list)
        n_lads = 0
        for lad in ladders:
            n_turns = int(lad.get("n_turns") or len(lad["turns"]))
            if n_filt is not None and n_turns != n_filt:
                continue
            ts = sorted(lad["turns"], key=lambda t: t["turn"])
            if level_only:
                ts = [t for t in ts if items_by_id[t["item_id"]].get("granularity_role", "level") == "level"]
                if not ts:
                    continue
            n_lads += 1
            im = lad["image_id"]
            scores = [hit_map[t["item_id"]] for t in ts]
            hca = 1.0
            for sc in scores:
                hca *= sc
            part = sum(scores) / len(scores)
            pref = 0.0
            prod = 1.0
            for sc in scores:
                prod *= sc
                pref += prod
            dep = pref / len(scores)
            by_img_hca[im].append(hca)
            by_img_part[im].append(part)
            by_img_dep[im].append(dep)
        out[tag] = {
            "n_ladders": n_lads,
            "hca": boot_mean_ci(by_img_hca, B=B),
            "partial": boot_mean_ci(by_img_part, B=B),
            "depth": boot_mean_ci(by_img_dep, B=B),
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Compute full BioMedTaxonomy-Bench closed, pattern, and audit metrics.")
    ap.add_argument("--data-dir", type=Path, default=Path("data"), help="Directory containing items.jsonl, ladders.jsonl, and optional lit_metadata.csv")
    ap.add_argument("--raw-dir", type=Path, default=Path("work/raw"), help="Directory containing closed_v72_{img,text}__<model>.jsonl")
    ap.add_argument("--jev-dir", type=Path, default=Path("work/jev"), help="Optional directory containing per-turn BioMed-Jev classes_v72_FINALr3.jsonl")
    ap.add_argument("--out-dir", type=Path, default=Path("work/metrics"), help="Output directory for JSON metrics and SUMMARY_v72.md")
    ap.add_argument("--bootstrap", type=int, default=2000, help="Number of image-clustered bootstrap resamples")
    args = ap.parse_args()

    boot_b = args.bootstrap
    args.out_dir.mkdir(parents=True, exist_ok=True)
    items = load_jsonl(args.data_dir / "items.jsonl")
    ladders = load_jsonl(args.data_dir / "ladders.jsonl")
    items_by_id = {it["item_id"]: it for it in items}
    prior_hit = compute_label_priors(items)

    available_models = []
    for p in sorted(args.raw_dir.glob("closed_v72_img__*.jsonl")):
        if p.name.endswith("__cached.jsonl"):
            continue
        m = p.name[len("closed_v72_img__") : -len(".jsonl")]
        ptxt = args.raw_dir / f"closed_v72_text__{m}.jsonl"
        if ptxt.exists() and sum(1 for _ in p.open(encoding="utf-8")) == len(items) and sum(1 for _ in ptxt.open(encoding="utf-8")) == len(items):
            available_models.append(m)

    print(f"Found {len(available_models)} models with complete closed_v72_img & closed_v72_text: {available_models}")

    hits_img: dict[str, dict[str, float]] = {}
    hits_txt: dict[str, dict[str, float]] = {}
    parse_stats: dict[str, dict[str, float]] = {}

    for m in available_models:
        hi, ht = {}, {}
        ok_i = ok_t = 0
        for r in load_jsonl(args.raw_dir / f"closed_v72_img__{m}.jsonl"):
            it = items_by_id[r["item_id"]]
            pred = extract_letter(r.get("text"), int(it.get("n_options") or len(it["options"])))
            if pred is not None:
                ok_i += 1
            hi[it["item_id"]] = 1.0 if pred == it["answer"] else 0.0
        for r in load_jsonl(args.raw_dir / f"closed_v72_text__{m}.jsonl"):
            it = items_by_id[r["item_id"]]
            pred = extract_letter(r.get("text"), int(it.get("n_options") or len(it["options"])))
            if pred is not None:
                ok_t += 1
            ht[it["item_id"]] = 1.0 if pred == it["answer"] else 0.0
        hits_img[m] = hi
        hits_txt[m] = ht
        parse_stats[m] = {
            "img_parse_pct": round(100.0 * ok_i / len(items), 2),
            "text_parse_pct": round(100.0 * ok_t / len(items), 2),
        }

    subsets = {
        "level": lambda it: it.get("granularity_role", "level") == "level",
        "level_L0": lambda it: it.get("granularity_role", "level") == "level" and int(it["level"]) == 0,
        "level_L1": lambda it: it.get("granularity_role", "level") == "level" and int(it["level"]) == 1,
        "level_L2": lambda it: it.get("granularity_role", "level") == "level" and int(it["level"]) == 2,
        "granularity_set": lambda it: bool(it.get("granularity_set")),
        "gset_L0": lambda it: bool(it.get("granularity_set")) and int(it["level"]) == 0,
        "gset_L1": lambda it: bool(it.get("granularity_set")) and int(it["level"]) == 1,
        "gset_L2": lambda it: bool(it.get("granularity_set")) and int(it["level"]) == 2,
        "gset_no_skew": lambda it: bool(it.get("granularity_set")) and not bool(it.get("prior_skew")),
        "level_no_skew": lambda it: it.get("granularity_role", "level") == "level" and not bool(it.get("prior_skew")),
        "beyond_image": lambda it: it.get("granularity_role") == "beyond_image",
        "all": lambda it: True,
        "all_L0": lambda it: int(it["level"]) == 0,
        "all_L1": lambda it: int(it["level"]) == 1,
        "all_L2": lambda it: int(it["level"]) == 2,
    }

    closed_metrics: dict[str, Any] = {
        "models": {},
        "label_prior": {},
        "parse_stats": parse_stats,
        "subset_counts": {k: sum(1 for it in items if fn(it)) for k, fn in subsets.items()},
    }

    for stag, fn in subsets.items():
        by_p = collections.defaultdict(list)
        for it in items:
            if fn(it):
                by_p[it["image_id"]].append(prior_hit[it["item_id"]])
        closed_metrics["label_prior"][stag] = boot_mean_ci(by_p, B=boot_b)
    closed_metrics["label_prior"]["ladders_all_turns"] = compute_ladder_metrics(ladders, items_by_id, prior_hit, level_only=False, B=boot_b)
    closed_metrics["label_prior"]["ladders_level_only"] = compute_ladder_metrics(ladders, items_by_id, prior_hit, level_only=True, B=boot_b)

    for m in available_models:
        m_res: dict[str, Any] = {"subsets": {}}
        for stag, fn in subsets.items():
            bi, bt, bp = collections.defaultdict(list), collections.defaultdict(list), collections.defaultdict(list)
            for it in items:
                if fn(it):
                    im, iid = it["image_id"], it["item_id"]
                    bi[im].append(hits_img[m][iid])
                    bt[im].append(hits_txt[m][iid])
                    bp[im].append(prior_hit[iid])
            m_res["subsets"][stag] = {
                "img": boot_mean_ci(bi, B=boot_b),
                "text": boot_mean_ci(bt, B=boot_b),
                "prior": boot_mean_ci(bp, B=boot_b),
                "vision_gain": boot_vision_gain(bi, bt, B=boot_b),
            }
        m_res["ladders_all_turns"] = compute_ladder_metrics(ladders, items_by_id, hits_img[m], level_only=False, B=boot_b)
        m_res["ladders_level_only"] = compute_ladder_metrics(ladders, items_by_id, hits_img[m], level_only=True, B=boot_b)
        m_res["ladders_text_all_turns"] = compute_ladder_metrics(ladders, items_by_id, hits_txt[m], level_only=False, B=boot_b)
        m_res["ladder_vision_gain"] = {}
        for ltag, n_filt in [("all", None), ("2turn", 2), ("3turn", 3)]:
            bi, bt = collections.defaultdict(list), collections.defaultdict(list)
            for lad in ladders:
                n_turns = int(lad.get("n_turns") or len(lad["turns"]))
                if n_filt is not None and n_turns != n_filt:
                    continue
                ts = sorted(lad["turns"], key=lambda t: t["turn"])
                im = lad["image_id"]
                hi_p = ht_p = 1.0
                for t in ts:
                    hi_p *= hits_img[m][t["item_id"]]
                    ht_p *= hits_txt[m][t["item_id"]]
                bi[im].append(hi_p)
                bt[im].append(ht_p)
            m_res["ladder_vision_gain"][ltag] = boot_vision_gain(bi, bt, B=boot_b)
        closed_metrics["models"][m] = m_res

    (args.out_dir / "closed_metrics_v72.json").write_text(json.dumps(closed_metrics, indent=2), encoding="utf-8")

    # Patterns: coarsest vs finest by imaging type
    mt_norm = lambda s: s.replace("optical imaging: ", "")
    modalities = sorted({mt_norm(items_by_id[lad["turns"][0]["item_id"]]["modality"]) for lad in ladders})
    api_ms = [m for m in MODEL_GROUPS["frontier"] if m in available_models]
    open_ms = [m for m in MODEL_GROUPS["general_open"] + MODEL_GROUPS["medical_open"] if m in available_models]

    pos_items: dict[str, list[dict[str, Any]]] = {"coarsest": [], "finest": []}
    for lad in ladders:
        ts = sorted(lad["turns"], key=lambda t: t["turn"])
        lvl_ts = [t for t in ts if items_by_id[t["item_id"]].get("granularity_role", "level") == "level"]
        use = lvl_ts if len(lvl_ts) >= 2 else ts
        pos_items["coarsest"].append(items_by_id[use[0]["item_id"]])
        pos_items["finest"].append(items_by_id[use[-1]["item_id"]])

    cells = []
    for grp_name, mlist in [("API", api_ms), ("open", open_ms)]:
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
    if api_ms:
        for kopt in (2, 3, 4, 5):
            fixed_opt[str(kopt)] = {}
            for pos in ("coarsest", "finest"):
                sub = [it for it in pos_items[pos] if int(it.get("n_options") or len(it["options"])) == kopt]
                bi, bt = collections.defaultdict(list), collections.defaultdict(list)
                for it in sub:
                    im, iid = it["image_id"], it["item_id"]
                    bi[im].append(sum(hits_img[m][iid] for m in api_ms) / len(api_ms))
                    bt[im].append(sum(hits_txt[m][iid] for m in api_ms) / len(api_ms))
                fixed_opt[str(kopt)][pos] = boot_vision_gain(bi, bt, B=boot_b)

    patterns_out = {
        "n_tests": len(non_all_idx),
        "modalities": modalities,
        "api_models": api_ms,
        "open_models": open_ms,
        "cells": cells,
        "fixed_option_count_api": fixed_opt,
    }
    (args.out_dir / "patterns_v72.json").write_text(json.dumps(patterns_out, indent=2), encoding="utf-8")

    # Optional BioMed-Jev per-turn metrics
    jev_classes_path = args.jev_dir / "classes_v72_FINALr3.jsonl"
    jev_summary_path = args.jev_dir / "summary_v72_FINALr3.json"
    open_metrics: dict[str, Any] = {"available": False}
    if jev_classes_path.exists() and jev_summary_path.exists():
        open_metrics["available"] = True
        open_metrics["summary"] = json.loads(jev_summary_path.read_text(encoding="utf-8"))
        rows_by_m: dict[str, dict[str, str]] = collections.defaultdict(dict)
        for r in load_jsonl(jev_classes_path):
            rows_by_m[r["model"]][r["item_id"]] = r["cls"]

        level_items = [it for it in items if it.get("granularity_role", "level") == "level"]
        img_to_iids = collections.defaultdict(list)
        for it in level_items:
            img_to_iids[it["image_id"]].append(it["item_id"])
        imgs = sorted(img_to_iids)
        rng = random.Random(7)
        boots = [[imgs[rng.randrange(len(imgs))] for _ in range(len(imgs))] for _ in range(boot_b)]

        def paired_open_diff(ma: str, mb: str, fn: Any, lvl: int | None = None) -> list[float]:
            per_img = {}
            for im, iids in img_to_iids.items():
                sub = [i for i in iids if lvl is None or int(items_by_id[i]["level"]) == lvl]
                if not sub:
                    continue
                per_img[im] = (sum(fn(rows_by_m[ma][i]) for i in sub), sum(fn(rows_by_m[mb][i]) for i in sub), len(sub))
            pt = 100.0 * sum(v[0] - v[1] for v in per_img.values()) / sum(v[2] for v in per_img.values())
            ds = []
            for sample in boots:
                sa = sb = n = 0
                for im in sample:
                    v = per_img.get(im)
                    if v:
                        sa += v[0]
                        sb += v[1]
                        n += v[2]
                ds.append(100.0 * (sa - sb) / n)
            ds.sort()
            return [round(pt, 2), round(ds[int(0.025 * boot_b)], 2), round(ds[int(0.975 * boot_b) - 1], 2)]

        pair_metrics_fns = [
            ("strict", lambda c: 1 if c == "correct" else 0),
            ("lenient", lambda c: 1 if c in ("correct", "too_fine") else 0),
            ("too_fine", lambda c: 1 if c == "too_fine" else 0),
            ("too_coarse", lambda c: 1 if c == "too_coarse" else 0),
            ("wrong_sibling", lambda c: 1 if c == "wrong_sibling" else 0),
            ("wrong_branch", lambda c: 1 if c == "wrong_branch" else 0),
            ("off_taxonomy", lambda c: 1 if c == "off_taxonomy" else 0),
        ]
        pairs_out = {}
        for ma, mb, label in CONTROLLED_PAIRS:
            if ma in rows_by_m and mb in rows_by_m:
                pairs_out[label] = {mn: paired_open_diff(ma, mb, fn) for mn, fn in pair_metrics_fns}
                pairs_out[label]["L2_strict"] = paired_open_diff(ma, mb, pair_metrics_fns[0][1], lvl=2)
        open_metrics["controlled_pairs"] = pairs_out

    (args.out_dir / "open_jev_metrics_v72.json").write_text(json.dumps(open_metrics, indent=2), encoding="utf-8")

    # Optional literature curation audit
    lit_meta_path = args.data_dir / "lit_metadata.csv"
    if lit_meta_path.exists():
        img_pub_year: dict[str, int] = {}
        with lit_meta_path.open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                im = (row.get("image_id") or "").strip()
                m_yr = re.match(r"(\d{4})", (row.get("publication date") or row.get("publication_date") or "").strip())
                if im and m_yr:
                    img_pub_year[im] = int(m_yr.group(1))
        gen_ms = [m for m in MODEL_GROUPS["general_open"] if m in available_models]
        med_ms = [m for m in MODEL_GROUPS["medical_open"] if m in available_models]

        def audit_slice(sub_items: list[dict[str, Any]]) -> dict[str, Any]:
            bp = collections.defaultdict(list)
            for it in sub_items:
                bp[it["image_id"]].append(prior_hit[it["item_id"]])
            res: dict[str, Any] = {
                "n_items": len(sub_items),
                "n_images": len({it["image_id"] for it in sub_items}),
                "prior": boot_mean_ci(bp, B=500)["pt"],
            }
            for gname, mlist in [("API", api_ms), ("Open_Gen", gen_ms), ("Open_Med", med_ms)]:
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
            return res

        lvl_items = [it for it in items if it.get("granularity_role", "level") == "level"]
        lit_items = [it for it in lvl_items if it["source_group"] != "bench"]
        bench_items = [it for it in lvl_items if it["source_group"] == "bench"]
        dated_lit = [it for it in lit_items if it["image_id"] in img_pub_year]
        audit_out = {
            "overall": {"lit": audit_slice(lit_items), "bench": audit_slice(bench_items)},
            "recency_buckets": {
                "PMC_<2020": audit_slice([it for it in dated_lit if img_pub_year[it["image_id"]] < 2020]),
                "PMC_2020_2023": audit_slice([it for it in dated_lit if 2020 <= img_pub_year[it["image_id"]] <= 2023]),
                "PMC_2024": audit_slice([it for it in dated_lit if img_pub_year[it["image_id"]] == 2024]),
                "PMC_2025_2026": audit_slice([it for it in dated_lit if img_pub_year[it["image_id"]] >= 2025]),
            },
        }
        (args.out_dir / "contamination_audit_v72.json").write_text(json.dumps(audit_out, indent=2), encoding="utf-8")

    # Summary Markdown
    lines = ["# BioMedTaxonomy-Bench Verification Summary\n"]
    lines.append(f"Models evaluated (complete closed img+text): {len(available_models)}\n")
    lines.append("| Model | L0 | L1 | L2 | Overall | Text | Gain | Ladder | Partial | Depth | Parse(i/t) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    ordered = [
        m for g in ("frontier", "general_open", "medical_open") for m in MODEL_GROUPS[g] if m in available_models
    ] + [m for m in available_models if m not in sum(MODEL_GROUPS.values(), [])]
    for m in ordered:
        mr = closed_metrics["models"][m]
        s = mr["subsets"]
        la = mr["ladders_all_turns"]
        ps = parse_stats[m]
        lines.append(
            f"| {m} | {s['level_L0']['img']['pt']:.1f} | {s['level_L1']['img']['pt']:.1f} | {s['level_L2']['img']['pt']:.1f} "
            f"| {s['level']['img']['pt']:.1f} | {s['level']['text']['pt']:.1f} | {s['level']['vision_gain']['gain']:+.1f} "
            f"| {la['all']['hca']['pt']:.1f} | {la['all']['partial']['pt']:.1f} | {la['all']['depth']['pt']:.1f} "
            f"| {ps['img_parse_pct']:.1f}/{ps['text_parse_pct']:.1f} |"
        )
    (args.out_dir / "SUMMARY_v72.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote metrics and SUMMARY_v72.md -> {args.out_dir}")


if __name__ == "__main__":
    main()
