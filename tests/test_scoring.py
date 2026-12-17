#!/usr/bin/env python3
"""Standalone unit & integration tests for BioMedTaxonomy-Bench job building and scoring.

Run:
  pytest tests/test_scoring.py
"""
from __future__ import annotations

import json
import random
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

from eval import build_abstain_jobs as AB
from eval import build_jobs as B
from eval import score_closed as C
from eval import score_open as S

DRESDEN_TAX: dict[str, Any] = {
    "nodes": [
        "digestive system",
        "urogenital system",
        "alimentary canal",
        "accessory digestive organs",
        "colon",
        "stomach",
        "liver",
        "kidney",
    ],
    "parents": {
        "digestive system": [],
        "urogenital system": [],
        "alimentary canal": ["digestive system"],
        "accessory digestive organs": ["digestive system"],
        "colon": ["alimentary canal"],
        "stomach": ["alimentary canal"],
        "liver": ["accessory digestive organs"],
        "kidney": ["urogenital system"],
    },
    "children": {
        "digestive system": ["accessory digestive organs", "alimentary canal"],
        "urogenital system": ["kidney"],
        "alimentary canal": ["colon", "stomach"],
        "accessory digestive organs": ["liver"],
    },
    "ancestors": {
        "digestive system": [],
        "urogenital system": [],
        "alimentary canal": ["digestive system"],
        "accessory digestive organs": ["digestive system"],
        "colon": ["alimentary canal", "digestive system"],
        "stomach": ["alimentary canal", "digestive system"],
        "liver": ["accessory digestive organs", "digestive system"],
        "kidney": ["urogenital system"],
    },
    "descendants": {
        "digestive system": ["accessory digestive organs", "alimentary canal", "colon", "liver", "stomach"],
        "urogenital system": ["kidney"],
        "alimentary canal": ["colon", "stomach"],
        "accessory digestive organs": ["liver"],
        "colon": [],
        "stomach": [],
        "liver": [],
        "kidney": [],
    },
    "aliases": {
        "digestive system": ["GI tract"],
        "urogenital system": [],
        "alimentary canal": [],
        "accessory digestive organs": [],
        "colon": ["large intestine"],
        "stomach": [],
        "liver": [],
        "kidney": [],
    },
}


def _make_synthetic_dataset(data_dir: Path, n_ladders: int = 30) -> None:
    """Emit a self-contained mini dataset (items.jsonl, ladders.jsonl, taxonomies.json)."""
    data_dir.mkdir(parents=True, exist_ok=True)
    hk = "the-dresden-surgical-anatomy-dataset::organ"
    items = []
    ladders = []
    for i in range(n_ladders):
        lid = f"lad_{i:04d}"
        img = f"img_{i:04d}.png"
        three_level = i % 2 == 0
        if three_level:
            gold_path = ["digestive system", "alimentary canal", "colon"]
            opts_list = [
                ["digestive system", "urogenital system"],
                ["alimentary canal", "accessory digestive organs"],
                ["colon", "stomach"],
            ]
            oqs = [
                "What organ is shown in the boxed region of this surgical image? Answer at the level of the organ system.",
                "What organ is shown in this surgical image? Answer at the level of the digestive subdivision, within the category 'digestive system'.",
                "What organ is shown in this surgical image? Answer at the level of the specific organ, within the category 'alimentary canal'.",
            ]
        else:
            gold_path = ["urogenital system", "kidney"]
            opts_list = [
                ["digestive system", "urogenital system"],
                ["kidney", "liver"],
            ]
            oqs = [
                "What organ is shown in this surgical image? Answer at the level of the organ system.",
                "What organ is shown in this surgical image? Answer at the level of the specific organ, within the category 'urogenital system'.",
            ]

        turns = []
        for lv, (g, opts, oq) in enumerate(zip(gold_path, opts_list, oqs)):
            iid = f"it_{i:04d}_L{lv}"
            ans_letter = chr(ord("A") + opts.index(g))
            cq = oq + "\n" + "\n".join(f"{chr(ord('A') + k)}. {o}" for k, o in enumerate(opts))
            items.append(
                {
                    "item_id": iid,
                    "image_id": img,
                    "image2_id": None,
                    "ladder_id": lid,
                    "level": lv,
                    "gold": g,
                    "aliases": {"colon": ["large intestine"]} if g == "colon" else {},
                    "axis": "organ",
                    "hierarchy_key": hk,
                    "dataset": "Dresden Surgical Anatomy",
                    "modality": "surgical endoscopy" if three_level else "laparoscopy",
                    "modality_class": "surgical_endoscopic",
                    "source_group": "bench",
                    "granularity_role": "level",
                    "open_question": oq,
                    "closed_question": cq,
                    "options": opts,
                    "answer": ans_letter,
                    "n_options": len(opts),
                }
            )
            turns.append({"turn": lv, "item_id": iid})

        ladders.append(
            {
                "ladder_id": lid,
                "image_id": img,
                "image2_id": None,
                "dataset": "Dresden Surgical Anatomy",
                "axis": "organ",
                "modality": "surgical_endoscopic",
                "source_group": "bench",
                "n_turns": len(turns),
                "turns": turns,
            }
        )

    with (data_dir / "items.jsonl").open("w", encoding="utf-8") as f:
        for r in items:
            f.write(json.dumps(r) + "\n")
    with (data_dir / "ladders.jsonl").open("w", encoding="utf-8") as f:
        for r in ladders:
            f.write(json.dumps(r) + "\n")
    (data_dir / "taxonomies.json").write_text(json.dumps({hk: DRESDEN_TAX}, indent=2), encoding="utf-8")


def test_build_jobs_cleaned_and_fallback(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    out_cleaned = tmp_path / "work_cleaned"
    out_rebuilt = tmp_path / "work_rebuilt"
    _make_synthetic_dataset(data_dir, n_ladders=20)

    # 1. Using released cleaned taxonomies.json
    s1 = B.build_all(data_dir, out_cleaned, skip_image_check=True)
    assert s1["n_ladders"] == 20
    assert s1["n_closed_items"] == 50  # 10*3 + 10*2

    # 2. Rebuilding taxonomy purely from items.jsonl + ladders.jsonl (v7.2 fallback)
    s2 = B.build_all(data_dir, out_rebuilt, rebuild_taxonomy=True, skip_image_check=True)
    assert s2["n_ladders"] == 20

    tax, ladders, cands = S.load_artifacts(out_cleaned)
    assert len(ladders) == 20 and len(cands) == 20

    # Verify level/parent clauses are stripped and boxed-region cue from L0 is preserved
    for lid, lad in ladders.items():
        assert "Answer at the level of" not in lad["question"]
        assert "within the category" not in lad["question"]
        if lad["n_levels"] == 3:
            assert "boxed region" in lad["question"]
        cs = cands[lid]["cands"]
        assert len(cs) <= B.MAX_CANDS
        mp = S.render_map(cs, "colon", aliases=True)
        assert len(mp["labels"]) == len(cs) + 3
        assert mp["keys"][-3:] == S.REASON_KEYS


def test_dresden_3level_scoring_and_rules() -> None:
    hk = "the-dresden-surgical-anatomy-dataset::organ"
    gp = ["digestive system", "alimentary canal", "colon"]
    cs = B.build_ladder_cands(hk, DRESDEN_TAX, gp, [["digestive system", "urogenital system"], ["alimentary canal"], ["colon", "stomach"]], "lad_dresden")

    # 1. Exact leaf -> full_hit, L0=L1=L2=True
    r = S.classify_ladder(DRESDEN_TAX, gp, "colon", exact=True)
    assert r["hits"] == [True, True, True] and r["bucket"] == "full_hit"

    # 2. Finer unlisted subtype of leaf (exact=False) -> still full_hit
    r = S.classify_ladder(DRESDEN_TAX, gp, "colon", exact=False)
    assert r["hits"] == [True, True, True] and r["bucket"] == "full_hit"

    # 3. Wrong sibling at L2 ("stomach") -> hits L0, L1, misses L2
    r = S.classify_ladder(DRESDEN_TAX, gp, "stomach", exact=True)
    assert r["hits"] == [True, True, False] and r["bucket"] == "wrong_sib_L2"

    # 4. Stopped coarse at L1 ("alimentary canal", exact=True)
    r = S.classify_ladder(DRESDEN_TAX, gp, "alimentary canal", exact=True)
    assert r["hits"] == [True, True, False] and r["bucket"] == "stopped_coarse_L1"

    # 5. Unlisted finer subtype of L1 ("alimentary canal", exact=False) -> wrong_sib_L2
    r = S.classify_ladder(DRESDEN_TAX, gp, "alimentary canal", exact=False)
    assert r["hits"] == [True, True, False] and r["bucket"] == "wrong_sib_L2"

    # 6. Wrong sibling at L1 ("liver") -> hits L0, misses L1 & L2
    r = S.classify_ladder(DRESDEN_TAX, gp, "liver", exact=True)
    assert r["hits"] == [True, False, False] and r["bucket"] == "wrong_sib_L1"

    # 7. Stopped coarse at L0 ("digestive system", exact=True)
    r = S.classify_ladder(DRESDEN_TAX, gp, "digestive system", exact=True)
    assert r["hits"] == [True, False, False] and r["bucket"] == "stopped_coarse_L0"

    # 8. Wrong L0 ("urogenital system") -> all False, wrong_L0
    r = S.classify_ladder(DRESDEN_TAX, gp, "urogenital system", exact=True)
    assert r["hits"] == [False, False, False] and r["bucket"] == "wrong_L0"

    # 9. Off-taxonomy / hedged / no_answer
    for key, exp in [("OTHER", "off_taxonomy"), ("HEDGED", "hedged"), ("NO_ANSWER", "no_answer")]:
        r = S.classify_ladder(DRESDEN_TAX, gp, key, exact=None)
        assert r["hits"] == [False, False, False] and r["bucket"] == exp

    # 10. Conservative rule matcher & reasoning stripping
    assert S.rule_match(cs, "<answer>Colon.</answer>") is None
    assert S.rule_match(cs, S.strip_reasoning("<think>looks like bowel</think><answer>The colon.</answer>")) == {
        "map": "colon",
        "exact": True,
    }
    assert S.rule_match(cs, "large intestine") == {"map": "colon", "exact": True}
    assert S.rule_match(cs, "colon or stomach") is None
    assert S.rule_match(cs, "descending colon") is None
    assert S.rule_match(cs, "") == {"map": "NO_ANSWER", "exact": None}
    assert S.rule_match(cs, "Cannot determine from this image.") == {"map": "NO_ANSWER", "exact": None}


def test_end_to_end_prep_and_score_cli(tmp_path: Path) -> None:
    """Run full eval.score_open prep + score CLI on synthetic img & text predictions."""
    data_dir = tmp_path / "data"
    art_dir = tmp_path / "artifacts"
    raw_dir = tmp_path / "raw"
    work_dir = tmp_path / "work"
    _make_synthetic_dataset(data_dir, n_ladders=40)
    B.build_all(data_dir, art_dir, skip_image_check=True)
    _, ladders, _ = S.load_artifacts(art_dir)

    raw_dir.mkdir()
    work_dir.mkdir()
    rng = random.Random(42)

    for cond, stem, p_leaf, p_par in [
        ("img", "open_hier_v72_img", 0.60, 0.15),
        ("text", "open_hier_v72_text", 0.10, 0.15),
    ]:
        raw_p = raw_dir / f"{stem}__MockModel.jsonl"
        with raw_p.open("w", encoding="utf-8") as f:
            for lid, lad in ladders.items():
                u = rng.random()
                if u < p_leaf:
                    ans = lad["gold_path"][-1]
                elif u < p_leaf + p_par:
                    ans = lad["gold_path"][0]
                elif u < p_leaf + p_par + 0.20:
                    ans = f"likely {lad['gold_path'][-1]} with mild features"
                else:
                    wrong = [o for o in lad["level_options"][0] if o != lad["gold_path"][0]]
                    ans = wrong[0] if wrong else "unknown artifact"
                f.write(json.dumps({"ladder_id": lid, "item_id": lid, "text": ans}) + "\n")

        subprocess.run(
            [
                sys.executable,
                "-m",
                "eval.score_open",
                "prep",
                "--data-dir",
                str(art_dir),
                "--raw-dir",
                str(raw_dir),
                "--out-dir",
                str(work_dir),
                "--models",
                "MockModel",
                "--stem",
                stem,
                "--condition",
                cond,
            ],
            check=True,
            stdout=subprocess.DEVNULL,
        )

        infer_rows = [json.loads(l) for l in (work_dir / f"rows_infer_{cond}.jsonl").open(encoding="utf-8") if l.strip()]
        assert len(infer_rows) > 0
        preds_p = work_dir / f"preds_{cond}.jsonl"
        with preds_p.open("w", encoding="utf-8") as fp:
            for ir in infer_rows:
                probs = [0.001] * len(ir["keys"])
                probs[0] = 0.95
                fp.write(
                    json.dumps({"rid": ir["rid"], "keys": ir["keys"], "map_probs": probs, "exact_probs": [0.9, 0.1]})
                    + "\n"
                )

        subprocess.run(
            [
                sys.executable,
                "-m",
                "eval.score_open",
                "score",
                "--data-dir",
                str(art_dir),
                "--preds-dir",
                str(work_dir),
                "--out-dir",
                str(work_dir),
                "--condition",
                cond,
                "--preds",
                str(preds_p),
                "--bootstrap",
                "100",
            ],
            check=True,
            stdout=subprocess.DEVNULL,
        )

    # Also verify direct biomed_jev.infer {"rid", "map", "exact"} JSONL works with --preds
    infer_img = [json.loads(l) for l in (work_dir / "rows_infer_img.jsonl").open(encoding="utf-8") if l.strip()]
    direct_p = work_dir / "direct_infer_img.jsonl"
    with direct_p.open("w", encoding="utf-8") as fp:
        for ir in infer_img:
            fp.write(json.dumps({"rid": ir["rid"], "map": ir["keys"][0], "exact": True}) + "\n")
    direct_out = tmp_path / "direct_out"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "eval.score_open",
            "score",
            "--data-dir",
            str(art_dir),
            "--preds-dir",
            str(work_dir),
            "--out-dir",
            str(direct_out),
            "--condition",
            "img",
            "--preds",
            str(direct_p),
            "--bootstrap",
            "50",
        ],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    assert (direct_out / "summary_img.json").exists()

    summary = json.loads((work_dir / "summary_text.json").read_text(encoding="utf-8"))
    pt = summary["metrics"]["MockModel"]["pt"]
    assert pt["L0"] >= pt["L1"] >= pt["L2"]
    total_pct = pt["full_hit"] + pt["stopped_coarse"] + pt["wrong_entity"] + pt["non_tax"]
    assert abs(total_pct - 100.0) <= 0.15
    gain = summary["paired_gain"]["MockModel"]["pt"]
    assert gain["L0"] > 10 and gain["L1"] > 10 and gain["full_hit"] > 10


def test_closed_letter_parser_and_bootstrap() -> None:
    assert C.parse_letter("B", 4) == "B"
    assert C.parse_letter("<think>analyzing...</think>\n**C.**", 4) == "C"
    assert C.parse_letter("The final answer is (A).", 3) == "A"
    assert C.parse_letter("E", 3) is None
    est, lo, hi = C.cluster_boot(["i1", "i2", "i3", "i4"], np.array([1.0, 1.0, 0.0, 1.0]), B=200, seed=0)
    assert 0.0 <= lo <= est <= hi <= 100.0


def test_stratified_abstain_sampler() -> None:
    ladders = [
        {"ladder_id": f"lad_{i:03d}", "modality": "mA" if i < 60 else "mB", "n_levels": 2 if i % 2 == 0 else 3}
        for i in range(100)
    ]
    sample = AB.stratified_sample(ladders, target_n=25, seed=20261213)
    assert len(sample) == 25
    assert len({r["ladder_id"] for r in sample}) == 25
