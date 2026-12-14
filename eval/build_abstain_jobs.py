#!/usr/bin/env python3
"""Build stratified 500-ladder abstention-prompt ablation job files.

Creates two matched prompt arms on the exact same stratified ladder sample
(stratified by `modality x n_levels`, default `n=500`, `seed=20261213`) to
compare against the baseline single-turn open-VQA prompt:
  - baseline: "Answer as specifically as you can with a short phrase only, no explanation."
  - neutral:  "Answer with a short phrase only, no explanation."
  - abstain:  "Give the most specific answer clearly supported by the image. If you are
               uncertain about the fine subtype, stop at the broader category you are
               confident in rather than guessing. Short phrase only, no explanation."

Example:
  python -m eval.build_abstain_jobs --ladders ./work/ladders_open_hier_v72.jsonl --out-dir ./work/abstain
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import random
from pathlib import Path
from typing import Any

SUFFIXES = {
    "neutral": "\n\nAnswer with a short phrase only, no explanation.",
    "abstain": (
        "\n\nGive the most specific answer clearly supported by the image. "
        "If you are uncertain about the fine subtype, stop at the broader category "
        "you are confident in rather than guessing. Short phrase only, no explanation."
    ),
}


def stratified_sample(ladders: list[dict[str, Any]], target_n: int, seed: int) -> list[dict[str, Any]]:
    """Proportional largest-remainder sample stratified by `(modality, n_levels)`."""
    rng = random.Random(seed)
    by_stratum: dict[tuple[str, int], list[dict[str, Any]]] = collections.defaultdict(list)
    for r in ladders:
        by_stratum[(r["modality"], int(r["n_levels"]))].append(r)

    total = len(ladders)
    if target_n >= total:
        return sorted(ladders, key=lambda r: r["ladder_id"])

    exact = {k: len(v) * target_n / total for k, v in by_stratum.items()}
    alloc = {k: max(1, min(len(by_stratum[k]), math.floor(x))) for k, x in exact.items()}

    diff = target_n - sum(alloc.values())
    if diff > 0:
        order = sorted(
            by_stratum.keys(),
            key=lambda k: (exact[k] - alloc[k], len(by_stratum[k]), k),
            reverse=True,
        )
        for k in order:
            if diff == 0:
                break
            if alloc[k] < len(by_stratum[k]):
                alloc[k] += 1
                diff -= 1
    elif diff < 0:
        order = sorted(
            by_stratum.keys(),
            key=lambda k: (exact[k] - alloc[k], -len(by_stratum[k]), k),
        )
        for k in order:
            if diff == 0:
                break
            if alloc[k] > 1:
                alloc[k] -= 1
                diff += 1

    assert sum(alloc.values()) == target_n, f"Allocated {sum(alloc.values())} != {target_n}"

    selected: list[dict[str, Any]] = []
    for k in sorted(by_stratum.keys()):
        pool = sorted(by_stratum[k], key=lambda r: r["ladder_id"])
        selected.extend(rng.sample(pool, alloc[k]))
    selected.sort(key=lambda r: r["ladder_id"])
    return selected


def main() -> None:
    ap = argparse.ArgumentParser(description="Build stratified abstention-prompt ablation job files.")
    ap.add_argument(
        "--ladders",
        type=Path,
        default=Path("work/ladders_open_hier_v72.jsonl"),
        help="Input open-VQA ladders JSONL produced by eval.build_jobs",
    )
    ap.add_argument("--out-dir", type=Path, default=Path("work/abstain"), help="Output directory")
    ap.add_argument("--target-n", type=int, default=500, help="Stratified sample size (default: 500)")
    ap.add_argument("--seed", type=int, default=20261213, help="Random seed (default: 20261213)")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ladders = [json.loads(line) for line in args.ladders.open(encoding="utf-8") if line.strip()]
    sample = stratified_sample(ladders, args.target_n, args.seed)

    mod_all = collections.Counter(r["modality"] for r in ladders)
    mod_sub = collections.Counter(r["modality"] for r in sample)
    lvl_all = collections.Counter(r["n_levels"] for r in ladders)
    lvl_sub = collections.Counter(r["n_levels"] for r in sample)
    bi_sub = sum(bool(r.get("has_beyond_image")) for r in sample)

    print(f"Sampled {len(sample)} / {len(ladders)} ladders (seed={args.seed}, beyond_image={bi_sub})")
    print(f"Levels: all={dict(lvl_all)} | sample={dict(lvl_sub)}")
    for m in sorted(mod_all):
        print(
            f"  {m:28s}: {mod_sub[m]:3d} / {mod_all[m]:3d} "
            f"({100 * mod_sub[m] / len(sample):4.1f}% vs {100 * mod_all[m] / len(ladders):4.1f}%)"
        )

    manifest_p = args.out_dir / f"sample_{len(sample)}_ladders.jsonl"
    with manifest_p.open("w", encoding="utf-8") as f:
        for r in sample:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    for arm, suffix in SUFFIXES.items():
        stem = f"abstain_{len(sample)}_{arm}_img"
        out_p = args.out_dir / f"{stem}.jsonl"
        with out_p.open("w", encoding="utf-8") as f:
            for r in sample:
                job = {
                    "job_id": f"{stem}|{r['ladder_id']}",
                    "item_id": r["ladder_id"],
                    "ladder_id": r["ladder_id"],
                    "arm": arm,
                    "condition": "img",
                    "prompt": r["question"] + suffix,
                    "image": r["image_id"],
                    "image2": r.get("image2_id"),
                    "answer_format": "open",
                }
                f.write(json.dumps(job, ensure_ascii=False) + "\n")
        print(f"Wrote {out_p.name} ({len(sample)} rows)")


if __name__ == "__main__":
    main()
