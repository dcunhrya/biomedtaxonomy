#!/usr/bin/env python3
"""Prepare, score (via BioMed-Jev), and analyze the 500-ladder abstention-prompt ablation.

Compares three prompt arms on the exact same 500 stratified ladders across frontier APIs
and open-weight VLMs (default 5-model suite: `gemini-4-neon`, `claude-opus-5-5`,
`claude-sonnet-5-5`, `gemma-4-26B-A4B-it`, `medgemma-2-26b-a4b-it`):
  1. baseline: "Answer as specifically as you can with a short phrase only, no explanation."
  2. neutral:  "Answer with a short phrase only, no explanation."
  3. abstain:  "Give the most specific answer clearly supported by the image. If you are
                uncertain about the fine subtype, stop at the broader category you are
                confident in rather than guessing. Short phrase only, no explanation."

Subcommands:
  prep     Build unified `rows_all.jsonl` and `rows_infer.jsonl` for neutral + abstain arms
  analyze  Score with BioMed-Jev predictions and emit paired bootstrap + transition report

Examples:
  python -m eval.analyze_abstain prep --data-dir ./work --abstain-dir ./work/abstain --raw-dir ./work/abstain/raw
  python -m eval.analyze_abstain analyze --data-dir ./work --abstain-dir ./work/abstain --baseline-scored ./work/scored/scored_img.jsonl
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import sys
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval import score_open as S

DEFAULT_MODELS = [
    "gemini-4-neon",
    "claude-opus-5-5",
    "claude-sonnet-5-5",
    "gemma-4-26B-A4B-it",
    "medgemma-2-26b-a4b-it",
]
ARMS = ["neutral", "abstain"]


def cmd_prep(
    data_dir: Path,
    abstain_dir: Path,
    raw_dir: Path,
    out_dir: Path,
    models: list[str],
    sample_file: Path,
    sample_n: int,
) -> None:
    _, ladders, cands_by_id = S.load_artifacts(data_dir)
    sample_ids = {
        json.loads(line)["ladder_id"]
        for line in sample_file.open(encoding="utf-8")
        if line.strip()
    }
    out_dir.mkdir(parents=True, exist_ok=True)

    all_rows = []
    infer_rows = []

    for arm in ARMS:
        stem = f"abstain_{sample_n}_{arm}_img"
        for m in models:
            raw_p = raw_dir / f"{stem}__{m}.jsonl"
            assert raw_p.exists(), f"Missing raw file: {raw_p}"
            seen: set[str] = set()
            n_rule = n_model = 0
            for line in raw_p.open(encoding="utf-8"):
                if not line.strip():
                    continue
                r = json.loads(line)
                lid = r.get("ladder_id") or r.get("item_id")
                if lid not in sample_ids or lid in seen:
                    continue
                seen.add(lid)
                lad = ladders[lid]
                c = cands_by_id[lid]["cands"]
                ans = S.strip_reasoning(r.get("text") or r.get("response") or "")
                if len(ans) > 600:
                    ans = ans[:600]
                rl = S.rule_match(c, ans)
                rid = f"{arm}:{m}:{lid}"
                row = {
                    "rid": rid,
                    "arm": arm,
                    "model": m,
                    "ladder_id": lid,
                    "image_id": lad["image_id"],
                    "hierarchy_key": lad["hierarchy_key"],
                    "modality": lad["modality"],
                    "n_levels": lad["n_levels"],
                    "answer": ans,
                    "rule": rl,
                }
                all_rows.append(row)
                if rl is not None:
                    n_rule += 1
                else:
                    n_model += 1
                    mp = S.render_map(c, ans, aliases=True)
                    infer_rows.append(
                        {
                            "rid": rid,
                            "kind": "map",
                            "prompt": mp["prompt"],
                            "labels": mp["labels"],
                            "keys": mp["keys"],
                            "field": lad["axis"],
                            "answer": ans,
                            "cands": [{k: x[k] for k in ("nid", "name", "aliases")} for x in c],
                            "aliases": True,
                        }
                    )
            print(
                f"{arm:8s} | {m:24s}: n={len(seen):3d}/{len(sample_ids)} | "
                f"rule={n_rule:3d} ({100 * n_rule / max(1, len(seen)):4.1f}%) | model={n_model:3d}"
            )

    with (out_dir / "rows_all.jsonl").open("w", encoding="utf-8") as f:
        for r in all_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with (out_dir / "rows_infer.jsonl").open("w", encoding="utf-8") as f:
        for r in infer_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Wrote {len(all_rows)} rows_all and {len(infer_rows)} rows_infer -> {out_dir}")


def compute_stats(rows: list[dict[str, Any]]) -> dict[str, float]:
    n = len(rows)
    n_l2 = 0
    h0 = h1 = h2 = 0
    df_sum = 0.0
    bc: collections.Counter[str] = collections.Counter()
    for r in rows:
        hits = r["hits"]
        h0 += int(hits[0])
        h1 += int(hits[1])
        if len(hits) >= 3:
            n_l2 += 1
            h2 += int(hits[2])
        df_sum += r["depth_frac"]
        bc[r["bucket"]] += 1

    ws = bc["wrong_sib_L1"] + bc["wrong_sib_L2"]
    sc = bc["stopped_coarse_L0"] + bc["stopped_coarse_L1"]
    fh = bc["full_hit"]
    post_l0_miss = ws + sc
    fine_commit = fh + ws

    return {
        "n": float(n),
        "L0": 100.0 * h0 / max(1, n),
        "L1": 100.0 * h1 / max(1, n),
        "L2": 100.0 * h2 / max(1, n_l2),
        "full_hit": 100.0 * fh / max(1, n),
        "depth_frac": 100.0 * df_sum / max(1, n),
        "stop_coarse": 100.0 * sc / max(1, n),
        "wrong_sib": 100.0 * ws / max(1, n),
        "wrong_L0": 100.0 * bc["wrong_L0"] / max(1, n),
        "off_tax": 100.0 * bc["off_taxonomy"] / max(1, n),
        "hedged": 100.0 * bc["hedged"] / max(1, n),
        "no_answer": 100.0 * bc["no_answer"] / max(1, n),
        "ws_share_post_l0": 100.0 * ws / max(1, post_l0_miss),
        "fine_commit_rate": 100.0 * fine_commit / max(1, fh + ws + sc),
        "fine_precision": 100.0 * fh / max(1, fine_commit),
    }


def boot_single(rows: list[dict[str, Any]], B: int = 2000, seed: int = 0) -> dict[str, Any]:
    by_img = collections.defaultdict(list)
    for r in rows:
        by_img[r["image_id"]].append(r)
    imgs = sorted(by_img)
    pt = compute_stats(rows)
    rng = random.Random(seed)
    bs = [compute_stats([r for im in (rng.choice(imgs) for _ in imgs) for r in by_img[im]]) for _ in range(B)]
    ci = {}
    for k in pt:
        if k == "n":
            continue
        vs = sorted(b[k] for b in bs)
        ci[k] = [round(vs[int(0.025 * B)], 2), round(vs[int(0.975 * B) - 1], 2)]
    return {"pt": {k: round(v, 2) for k, v in pt.items()}, "ci": ci}


def boot_paired(rows_a: list[dict[str, Any]], rows_b: list[dict[str, Any]], B: int = 2000, seed: int = 0) -> dict[str, Any]:
    """Paired image-clustered bootstrap for `rows_a - rows_b`."""
    mb = {r["ladder_id"]: r for r in rows_b}
    pairs_by_img = collections.defaultdict(list)
    for ra in rows_a:
        rb = mb.get(ra["ladder_id"])
        if rb is not None:
            pairs_by_img[ra["image_id"]].append((ra, rb))
    imgs = sorted(pairs_by_img)

    def diff(sel_imgs: list[str]) -> dict[str, float]:
        la, lb = [], []
        for im in sel_imgs:
            for a, b in pairs_by_img[im]:
                la.append(a)
                lb.append(b)
        sa, sb = compute_stats(la), compute_stats(lb)
        return {k: sa[k] - sb[k] for k in sa if k != "n"}

    pt = diff(imgs)
    rng = random.Random(seed)
    bs = [diff([rng.choice(imgs) for _ in imgs]) for _ in range(B)]
    ci = {}
    for k in pt:
        vs = sorted(b[k] for b in bs)
        ci[k] = [round(vs[int(0.025 * B)], 2), round(vs[int(0.975 * B) - 1], 2)]
    return {"pt": {k: round(v, 2) for k, v in pt.items()}, "ci": ci}


def cmd_analyze(
    data_dir: Path,
    jev_dir: Path,
    out_dir: Path,
    sample_file: Path,
    baseline_scored: Path,
    preds_a: Path,
    preds_b: Path | None,
    models: list[str],
    threshold: float,
    B: int,
) -> None:
    tax, ladders, _ = S.load_artifacts(data_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(line) for line in (jev_dir / "rows_all.jsonl").open(encoding="utf-8") if line.strip()]
    pa = {json.loads(line)["rid"]: json.loads(line) for line in preds_a.open(encoding="utf-8") if line.strip()}
    pb = (
        {json.loads(line)["rid"]: json.loads(line) for line in preds_b.open(encoding="utf-8") if line.strip()}
        if preds_b and preds_b.exists()
        else {}
    )

    scored: dict[tuple[str, str], list[dict[str, Any]]] = collections.defaultdict(list)
    with (out_dir / "scored_abstain.jsonl").open("w", encoding="utf-8") as fo:
        for r in rows:
            if r["model"] not in models:
                continue
            rid = r["rid"]
            lad = ladders[r["ladder_id"]]
            hk = lad["hierarchy_key"]
            if r["rule"] is not None:
                m_map, m_ex, src = r["rule"]["map"], r["rule"]["exact"], "rule"
            else:
                qa = pa[rid]
                if "map" in qa and "map_probs" not in qa and not pb:
                    m_map, m_ex = qa["map"], qa.get("exact")
                else:
                    keys = qa["keys"]
                    if pb:
                        qb = pb[rid]
                        assert keys == qb["keys"]
                        mp = [(qa["map_probs"][i] + qb["map_probs"][i]) / 2.0 for i in range(len(keys))]
                        qs = (qa, qb)
                    else:
                        mp = qa["map_probs"]
                        qs = (qa,)
                    idx = max(range(len(keys)), key=mp.__getitem__)
                    k = keys[idx]
                    if k in S.REASON_KEYS:
                        m_map, m_ex = k, None
                    else:
                        xs = [
                            q["exact_probs"][0]
                            for q in qs
                            if q.get("exact_probs") and max(range(len(keys)), key=q["map_probs"].__getitem__) == idx
                        ]
                        pe = sum(xs) / len(xs) if xs else None
                        m_map, m_ex = k, ((pe >= threshold) if pe is not None else True)
                src = "model"
            res = S.classify_ladder(tax[hk], lad["gold_path"], m_map, m_ex)
            rec = {
                "rid": rid,
                "arm": r["arm"],
                "model": r["model"],
                "ladder_id": r["ladder_id"],
                "image_id": r["image_id"],
                "modality": r["modality"],
                "n_levels": r["n_levels"],
                "src": src,
                "map": m_map,
                "exact": m_ex,
                "answer": r["answer"],
                **res,
            }
            fo.write(json.dumps(rec, ensure_ascii=False) + "\n")
            scored[(r["arm"], r["model"])].append(rec)

    sample_ids = {
        json.loads(line)["ladder_id"]
        for line in sample_file.open(encoding="utf-8")
        if line.strip()
    }
    for line in baseline_scored.open(encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        if r["model"] in models and r["ladder_id"] in sample_ids:
            scored[("baseline", r["model"])].append(r)

    report: dict[str, Any] = {"models": models, "single": {}, "paired_vs_baseline": {}, "transitions": {}}

    print("\n=== ABSTENTION PROMPT ABLATION (matched ladders, BioMed-Jev) ===")
    hdr = (
        f"{'Model':<24s} {'Arm':<9s} | {'L0':>5s} {'L1':>5s} {'L2':>5s} {'Full':>5s} {'Dep':>5s} | "
        f"{'StopC':>5s} {'WrSib':>5s} {'WrL0':>5s} {'Hedg':>5s} | {'WS/(WS+SC)':>10s} {'FinePrec':>8s}"
    )
    print(hdr)
    print("-" * len(hdr))
    for m in models:
        for arm in ["baseline", "neutral", "abstain"]:
            rs = scored[(arm, m)]
            if not rs:
                continue
            st = boot_single(rs, B=B)
            report["single"].setdefault(m, {})[arm] = st
            p = st["pt"]
            print(
                f"{m:<24s} {arm:<9s} | {p['L0']:5.1f} {p['L1']:5.1f} {p['L2']:5.1f} {p['full_hit']:5.1f} {p['depth_frac']:5.1f} | "
                f"{p['stop_coarse']:5.1f} {p['wrong_sib']:5.1f} {p['wrong_L0']:5.1f} {p['hedged']:5.1f} | "
                f"{p['ws_share_post_l0']:9.1f}% {p['fine_precision']:7.1f}%"
            )
        print()

    def coarse_cat(b: str) -> str:
        if b == "full_hit":
            return "full_hit"
        if b.startswith("stopped_coarse"):
            return "stop_coarse"
        if b.startswith("wrong_sib"):
            return "wrong_sib"
        return b

    for m in models:
        if not scored[("baseline", m)]:
            continue
        for arm in ["neutral", "abstain"]:
            if scored[(arm, m)]:
                report["paired_vs_baseline"].setdefault(m, {})[arm] = boot_paired(
                    scored[(arm, m)], scored[("baseline", m)], B=B
                )
        if scored[("abstain", m)]:
            bm = {r["ladder_id"]: coarse_cat(r["bucket"]) for r in scored[("baseline", m)]}
            am = {r["ladder_id"]: coarse_cat(r["bucket"]) for r in scored[("abstain", m)]}
            trans = collections.Counter((bm[lid], am[lid]) for lid in bm if lid in am)
            ws_total = sum(v for (b, _), v in trans.items() if b == "wrong_sib")
            fh_total = sum(v for (b, _), v in trans.items() if b == "full_hit")
            report["transitions"][m] = {
                "base_wrong_sib_n": ws_total,
                "ws_to_stop_coarse": trans[("wrong_sib", "stop_coarse")],
                "ws_stay_wrong_sib": trans[("wrong_sib", "wrong_sib")],
                "ws_to_full_hit": trans[("wrong_sib", "full_hit")],
                "base_full_hit_n": fh_total,
                "fh_to_stop_coarse": trans[("full_hit", "stop_coarse")],
                "fh_to_wrong_sib": trans[("full_hit", "wrong_sib")],
                "fh_stay_full_hit": trans[("full_hit", "full_hit")],
            }

    out_json = out_dir / "abstain_ablation_report.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved full JSON report -> {out_json}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Prepare and analyze the 500-ladder abstention-prompt ablation.")
    ap.add_argument("cmd", choices=["prep", "analyze"])
    ap.add_argument("--data-dir", type=Path, default=Path("work"), help="Directory with taxonomy_v72.json, ladders_open_hier_v72.jsonl, cands_open_hier_v72.jsonl")
    ap.add_argument("--abstain-dir", type=Path, default=Path("work/abstain"), help="Directory containing sample_500_ladders.jsonl")
    ap.add_argument("--raw-dir", type=Path, default=None, help="Directory with raw neutral/abstain outputs (defaults to <abstain-dir>/raw)")
    ap.add_argument("--jev-dir", type=Path, default=None, help="Directory for rows_all.jsonl / rows_infer.jsonl (defaults to <abstain-dir>/jev_work)")
    ap.add_argument("--out-dir", type=Path, default=None, help="Output directory for scored JSONL and report (defaults to <abstain-dir>)")
    ap.add_argument("--sample-file", type=Path, default=None, help="Sample manifest JSONL (defaults to <abstain-dir>/sample_500_ladders.jsonl)")
    ap.add_argument("--sample-n", type=int, default=500, help="Sample size embedded in job stem (default: 500)")
    ap.add_argument("--baseline-scored", type=Path, default=Path("work/scored/scored_img.jsonl"), help="Baseline scored_img.jsonl path")
    ap.add_argument("--preds", type=Path, default=None, help="BioMed-Jev single-adapter predictions JSONL (defaults to <jev-dir>/preds.jsonl)")
    ap.add_argument("--preds-a", type=Path, default=None, help="Alias for --preds (or adapter A predictions for custom two-adapter ensembling)")
    ap.add_argument("--preds-b", type=Path, default=None, help="Optional adapter B predictions JSONL for custom two-adapter ensembling")
    ap.add_argument(
        "--models",
        default=",".join(DEFAULT_MODELS),
        help="Comma-separated models to evaluate (defaults to all 5 models)",
    )
    ap.add_argument("--threshold", type=float, default=0.55, help="Exact-match threshold (default: 0.55)")
    ap.add_argument("--bootstrap", type=int, default=2000, help="Bootstrap resamples (default: 2000)")
    args = ap.parse_args()

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    raw_dir = args.raw_dir or (args.abstain_dir / "raw")
    jev_dir = args.jev_dir or (args.abstain_dir / "jev_work")
    out_dir = args.out_dir or args.abstain_dir
    sample_file = args.sample_file or (args.abstain_dir / f"sample_{args.sample_n}_ladders.jsonl")

    if args.cmd == "prep":
        cmd_prep(args.data_dir, args.abstain_dir, raw_dir, jev_dir, models, sample_file, args.sample_n)
    else:
        default_single = jev_dir / "preds.jsonl"
        preds_a = args.preds or args.preds_a or (default_single if default_single.exists() else jev_dir / "preds_E2r3.jsonl")
        preds_b = args.preds_b if (args.preds or args.preds_a or default_single.exists()) else (jev_dir / "preds_E2r3b.jsonl")
        cmd_analyze(
            args.data_dir,
            jev_dir,
            out_dir,
            sample_file,
            args.baseline_scored,
            preds_a,
            preds_b,
            models,
            args.threshold,
            args.bootstrap,
        )


if __name__ == "__main__":
    main()
