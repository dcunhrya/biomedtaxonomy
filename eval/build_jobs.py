#!/usr/bin/env python3
"""Build single-turn open-ended hierarchical VQA and closed-MCQ jobs for BioMedTaxonomy-Bench.

Supports both the released cleaned dataset schema (`items.jsonl`, `ladders.jsonl`,
and optional `taxonomies.json`) and backward-compatible raw v7.2 fields.

Outputs in `--out-dir`:
  - `taxonomy_v72.json`            : Taxonomy DAG per `hierarchy_key` (nodes, parents,
                                     children, ancestors, descendants, aliases)
  - `ladders_open_hier_v72.jsonl`  : All multi-level ladders (2,231 in v7.2:
                                     1,312 2-level + 919 3-level across 51 taxonomies
                                     and 12 imaging modalities)
  - `open_hier_v72_img.jsonl`      : Single-turn open VQA image jobs
  - `open_hier_v72_text.jsonl`     : Matched text-only open VQA jobs
  - `cands_open_hier_v72.jsonl`    : Gold-blind candidate lists (<= 26 nodes) for BioMed-Jev
  - `closed_v72_img.jsonl`         : Multi-turn closed MCQ image jobs (5,381 items)
  - `closed_v72_text.jsonl`        : Matched text-only closed MCQ jobs (5,381 items)
  - `build_summary.json`           : Counts and integrity summary

Example:
  python -m eval.build_jobs --data-dir ./data --out-dir ./work
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
import re
from pathlib import Path
from typing import Any

CLAUSE_RE = re.compile(r", within the category '([^']+)'\.\s*$")
REGION_RE = re.compile(r"\b(boxed|marked|outlined) region\b", re.I)

OPEN_SUFFIX = "\n\nAnswer as specifically as you can with a short phrase only, no explanation."
CLOSED_IMG_SUFFIX = "\n\nAnswer with the letter only."
CLOSED_TEXT_SUFFIX = (
    "\n\nThe image is not available. Pick the single most likely option. Answer with the letter only."
)
TEXT_ONLY_PREFIX = "The image is not available. Answer from the text alone as best you can.\n\n"
MAX_CANDS = 26

QUESTION_REWRITES = {
    "What tissue is shown in this histopathology image?": (
        "What tissue and histopathological diagnosis is shown in this histopathology image?"
    ),
    "What is the osteoarthritis status of the knee in this radiograph?": (
        "What is the Kellgren-Lawrence osteoarthritis grade of the knee in this radiograph?"
    ),
}


def norm(s: str) -> str:
    s = (s or "").strip().lower()
    s = re.sub(r"[\u2010-\u2015\u2212]", "-", s)
    s = re.sub(r"\s+", " ", s)
    return s


def _get_role(item: dict[str, Any]) -> str:
    role = item.get("granularity_role")
    if role:
        return str(role)
    if item.get("beyond_image") is True or item.get("decidability") == "beyond_image":
        return "beyond_image"
    return "level"


def _get_image2(rec: dict[str, Any]) -> str | None:
    return rec.get("image2_id") or rec.get("unmarked_image_id") or rec.get("image2")


def _extract_turn_item_ids(ladder: dict[str, Any]) -> list[str]:
    turns = ladder.get("turns")
    if turns:
        if isinstance(turns[0], dict):
            return [t["item_id"] for t in sorted(turns, key=lambda x: int(x.get("turn", 0)))]
        return list(turns)
    if ladder.get("item_ids"):
        return list(ladder["item_ids"])
    raise KeyError(f"Ladder {ladder.get('ladder_id')} has neither 'turns' nor 'item_ids'")


def _normalize_taxonomy(raw_tax: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Ensure every taxonomy entry has complete nodes/parents/children/ancestors/descendants/aliases."""
    if "taxonomies" in raw_tax and isinstance(raw_tax["taxonomies"], dict):
        raw_tax = raw_tax["taxonomies"]
    out: dict[str, dict[str, Any]] = {}
    for hk, entry in sorted(raw_tax.items()):
        raw_parents: dict[str, list[str]] = {}
        for k, v in (entry.get("parents") or {}).items():
            raw_parents[k] = [v] if isinstance(v, str) else list(v or [])

        nodes_set = set(entry.get("nodes") or []) | set(raw_parents.keys())
        for ps in raw_parents.values():
            nodes_set.update(ps)

        def get_anc(n: str) -> set[str]:
            seen: set[str] = set()
            st = list(raw_parents.get(n, ()))
            while st:
                p = st.pop()
                if p not in seen:
                    seen.add(p)
                    st.extend(raw_parents.get(p, ()))
            return seen

        anc_map = {n: get_anc(n) for n in nodes_set}
        for n, ancs in anc_map.items():
            assert n not in ancs, f"Cycle detected in {hk} at node {n!r}"

        imm_par: dict[str, list[str]] = {}
        children: dict[str, set[str]] = collections.defaultdict(set)
        for n in sorted(nodes_set):
            ps = set(raw_parents.get(n, ()))
            reduced = sorted(
                p for p in ps if not any(p in anc_map[other] for other in ps if other != p)
            )
            imm_par[n] = reduced
            for p in reduced:
                children[p].add(n)

        desc_map = {n: sorted(m for m in nodes_set if n in anc_map[m]) for n in sorted(nodes_set)}
        raw_aliases = entry.get("aliases") or {}
        al_map: dict[str, list[str]] = {}
        for n in sorted(nodes_set):
            seen_a: dict[str, str] = {}
            for a in raw_aliases.get(n, []) or []:
                na = norm(a)
                if na and na != norm(n) and na not in seen_a:
                    seen_a[na] = a
            al_map[n] = list(seen_a.values())

        out[hk] = {
            "nodes": sorted(nodes_set),
            "parents": imm_par,
            "children": {k: sorted(v) for k, v in sorted(children.items())},
            "ancestors": {k: sorted(v) for k, v in sorted(anc_map.items())},
            "descendants": desc_map,
            "aliases": al_map,
        }
    return out


def build_taxonomy(
    items: list[dict[str, Any]],
    ladders: list[dict[str, Any]],
    by_id: dict[str, dict[str, Any]],
    extra_aliases: dict[str, dict[str, list[str]]] | None = None,
) -> dict[str, dict[str, Any]]:
    """Build native taxonomy DAG per hierarchy_key from items and ladders."""
    parents: dict[str, dict[str, set[str]]] = collections.defaultdict(
        lambda: collections.defaultdict(set)
    )
    nodes: dict[str, set[str]] = collections.defaultdict(set)
    aliases: dict[str, dict[str, set[str]]] = collections.defaultdict(
        lambda: collections.defaultdict(set)
    )
    extra = extra_aliases or {}

    for it in items:
        if _get_role(it) not in ("level", "beyond_image"):
            continue
        hk = it["hierarchy_key"]
        for o in [it["gold"]] + list(it.get("options") or []):
            nodes[hk].add(o)
        for k, vals in (it.get("aliases") or {}).items():
            for v in vals or []:
                if norm(v) != norm(k):
                    aliases[hk][k].add(v)
        m = CLAUSE_RE.search(it.get("open_question") or "")
        if m:
            par = m.group(1)
            nodes[hk].add(par)
            for o in [it["gold"]] + list(it.get("options") or []):
                if o != par:
                    parents[hk][o].add(par)

    for lad in ladders:
        its = [by_id[iid] for iid in _extract_turn_item_ids(lad) if iid in by_id]
        dec = [it for it in its if _get_role(it) in ("level", "beyond_image")]
        if len(dec) < 2:
            continue
        if "anatomical system is acted on" in (dec[-1].get("open_question") or ""):
            continue
        hk = dec[0]["hierarchy_key"]
        for a, b in zip(dec, dec[1:]):
            if a["gold"] != b["gold"]:
                parents[hk][b["gold"]].add(a["gold"])
                for o in b.get("options") or []:
                    if o != a["gold"]:
                        parents[hk][o].add(a["gold"])

    raw_tax: dict[str, dict[str, Any]] = {}
    for hk, ns in sorted(nodes.items()):
        al_map: dict[str, list[str]] = {}
        for n in sorted(ns):
            extra_for_n = extra.get(hk, {}).get(norm(n), [])
            al_map[n] = sorted(aliases[hk].get(n, set())) + list(extra_for_n)
        raw_tax[hk] = {
            "nodes": sorted(ns),
            "parents": {k: sorted(v) for k, v in parents[hk].items()},
            "aliases": al_map,
        }
    return _normalize_taxonomy(raw_tax)


def clean_question(dec: list[dict[str, Any]], ladder: dict[str, Any] | None = None) -> str:
    """Extract clean natural clinical question with no level clause or parent hint."""
    if ladder and ladder.get("question"):
        q = str(ladder["question"]).strip()
        if q.endswith("?") and "Answer at the level of" not in q and "within the category" not in q:
            return q

    last_oq = dec[-1].get("open_question") or ""
    if "anatomical system is acted on" in last_oq:
        return "What surgical action and anatomical system acted on are shown in this robotic prostatectomy image?"
    q0 = (dec[0].get("open_question") or "").split(" Answer at the level of")[0].strip()
    qL = last_oq.split(" Answer at the level of")[0].strip()
    if REGION_RE.search(q0) and not REGION_RE.search(qL):
        q = q0
    else:
        q = qL
    q = QUESTION_REWRITES.get(q, q)
    assert q.endswith("?"), f"Unexpected question without '?': {q!r}"
    assert "Answer at the level of" not in q, f"Leaked level clause: {q!r}"
    assert "within the category" not in q, f"Leaked parent clause: {q!r}"
    return q


def build_ladder_cands(
    hk: str,
    tax_hk: dict[str, Any],
    gold_path: list[str],
    level_options: list[list[str]],
    ladder_id: str,
) -> list[dict[str, Any]]:
    """Build gold-blind candidate list (<= MAX_CANDS) covering the full taxonomy when possible."""
    del hk
    all_nodes = tax_hk["nodes"]
    imm_par = tax_hk["parents"]
    anc_map = tax_hk["ancestors"]
    al_map = tax_hk["aliases"]

    if len(all_nodes) <= MAX_CANDS:
        chosen = list(all_nodes)
    else:
        chosen_set: set[str] = set()
        chosen = []

        def add_node(n: str) -> None:
            if n not in chosen_set and len(chosen) < MAX_CANDS:
                chosen_set.add(n)
                chosen.append(n)

        for g in gold_path:
            add_node(g)
        for opts in reversed(level_options):
            for o in opts:
                add_node(o)
        for n in all_nodes:
            add_node(n)

    chosen_set = set(chosen)
    out = []
    for n in chosen:
        kind_of = None
        for p in imm_par.get(n, []):
            if p in chosen_set:
                kind_of = p
                break
        if kind_of is None:
            for a in anc_map.get(n, []):
                if a in chosen_set:
                    kind_of = a
                    break
        out.append(
            {
                "nid": n,
                "name": n,
                "aliases": al_map.get(n, [])[:4],
                "kind_of": kind_of,
            }
        )

    rng = random.Random(int(hashlib.sha1(ladder_id.encode("utf-8")).hexdigest()[:8], 16))
    rng.shuffle(out)
    return out


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def build_all(
    data_dir: Path,
    out_dir: Path,
    *,
    extra_aliases_path: Path | None = None,
    rebuild_taxonomy: bool = False,
    skip_image_check: bool = False,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    items = [
        json.loads(line)
        for line in (data_dir / "items.jsonl").open(encoding="utf-8")
        if line.strip()
    ]
    ladders = [
        json.loads(line)
        for line in (data_dir / "ladders.jsonl").open(encoding="utf-8")
        if line.strip()
    ]
    by_id = {it["item_id"]: it for it in items}

    extra_aliases: dict[str, dict[str, list[str]]] = {}
    if extra_aliases_path and extra_aliases_path.exists():
        extra_aliases = json.loads(extra_aliases_path.read_text(encoding="utf-8"))

    existing_tax_path = None
    for cand_name in ("taxonomies.json", "taxonomy_v72.json", "taxonomy.json"):
        p = data_dir / cand_name
        if p.exists():
            existing_tax_path = p
            break

    if existing_tax_path is not None and not rebuild_taxonomy:
        raw_tax = json.loads(existing_tax_path.read_text(encoding="utf-8"))
        tax = _normalize_taxonomy(raw_tax)
    else:
        tax = build_taxonomy(items, ladders, by_id, extra_aliases=extra_aliases)

    (out_dir / "taxonomy_v72.json").write_text(
        json.dumps(tax, ensure_ascii=False, indent=1), encoding="utf-8"
    )

    images_dir = data_dir / "images"
    check_images = (not skip_image_check) and images_dir.exists()
    if not skip_image_check and not images_dir.exists():
        print(f"[warn] Images directory not found at {images_dir}; skipping image file existence checks.")

    out_ladders: list[dict[str, Any]] = []
    out_img_jobs: list[dict[str, Any]] = []
    out_txt_jobs: list[dict[str, Any]] = []
    out_cands: list[dict[str, Any]] = []
    excluded: collections.Counter[str] = collections.Counter()

    for lad in ladders:
        its = [by_id[iid] for iid in _extract_turn_item_ids(lad)]
        dec = [it for it in its if _get_role(it) in ("level", "beyond_image")]
        if len(dec) < 2:
            excluded["single_decidable_level"] += 1
            continue

        lid = lad["ladder_id"]
        hk = dec[0]["hierarchy_key"]
        img_id = dec[0]["image_id"]
        img2_id = _get_image2(lad) or _get_image2(dec[0])
        assert all(it["image_id"] == img_id for it in dec), f"Mixed image_id in {lid}"
        assert all(it["hierarchy_key"] == hk for it in dec), f"Mixed hierarchy_key in {lid}"
        if check_images:
            assert (images_dir / img_id).exists(), f"Missing image {img_id} for {lid}"
            if img2_id:
                assert (images_dir / img2_id).exists(), f"Missing dual-view image {img2_id} for {lid}"

        gold_path = [it["gold"] for it in dec]
        assert len(set(gold_path)) == len(gold_path), f"Duplicate gold in {lid}: {gold_path}"
        anc_map = tax[hk]["ancestors"]
        for i in range(len(gold_path) - 1):
            assert gold_path[i] in anc_map[gold_path[i + 1]], f"Broken ancestry in {lid}: {gold_path}"

        q = clean_question(dec, ladder=lad)
        prompt_img = q + OPEN_SUFFIX
        prompt_txt = TEXT_ONLY_PREFIX + prompt_img
        level_options = [list(it.get("options") or []) for it in dec]
        cands = build_ladder_cands(hk, tax[hk], gold_path, level_options, lid)

        cand_nids = {c["nid"] for c in cands}
        for g in gold_path:
            assert g in cand_nids, f"Gold {g!r} missing from cands for {lid}"
        for opts in level_options:
            for o in opts:
                assert o in cand_nids, f"Option {o!r} missing from cands for {lid}"
        assert len(cands) <= MAX_CANDS

        rec = {
            "ladder_id": lid,
            "image_id": img_id,
            "image2_id": img2_id,
            "dataset": lad.get("dataset") or dec[0].get("dataset"),
            "axis": lad.get("axis") or dec[0].get("axis"),
            "hierarchy_key": hk,
            "modality": dec[0]["modality"],
            "modality_class": dec[0].get("modality_class") or lad.get("modality") or dec[0]["modality"],
            "source_group": lad.get("source_group") or dec[0].get("source_group"),
            "has_beyond_image": any(_get_role(it) == "beyond_image" for it in dec),
            "n_levels": len(gold_path),
            "item_ids": [it["item_id"] for it in dec],
            "question": q,
            "prompt_img": prompt_img,
            "prompt_text": prompt_txt,
            "gold_path": gold_path,
            "level_options": level_options,
        }
        out_ladders.append(rec)
        out_img_jobs.append(
            {
                "job_id": f"open_hier_v72|img|{lid}",
                "item_id": lid,
                "ladder_id": lid,
                "condition": "img",
                "prompt": prompt_img,
                "image": img_id,
                "image2": img2_id,
                "answer_format": "open",
            }
        )
        out_txt_jobs.append(
            {
                "job_id": f"open_hier_v72|text|{lid}",
                "item_id": lid,
                "ladder_id": lid,
                "condition": "text",
                "prompt": prompt_txt,
                "image": None,
                "image2": None,
                "answer_format": "open",
            }
        )
        out_cands.append({"ladder_id": lid, "hierarchy_key": hk, "gold_path": gold_path, "cands": cands})

    _write_jsonl(out_dir / "ladders_open_hier_v72.jsonl", out_ladders)
    _write_jsonl(out_dir / "open_hier_v72_img.jsonl", out_img_jobs)
    _write_jsonl(out_dir / "open_hier_v72_text.jsonl", out_txt_jobs)
    _write_jsonl(out_dir / "cands_open_hier_v72.jsonl", out_cands)

    closed_img_jobs = []
    closed_txt_jobs = []
    for it in items:
        iid = it["item_id"]
        closed_q = it.get("closed_question") or it.get("question")
        if not closed_q:
            continue
        opts = list(it.get("options") or [])
        img2 = _get_image2(it)
        closed_img_jobs.append(
            {
                "job_id": f"closed_v72|img|{iid}",
                "item_id": iid,
                "ladder_id": it["ladder_id"],
                "level": int(it.get("level", it.get("turn", 0))),
                "condition": "img",
                "prompt": closed_q + CLOSED_IMG_SUFFIX,
                "image": it["image_id"],
                "image2": img2,
                "answer": it["answer"],
                "n_options": int(it.get("n_options") or len(opts)),
                "answer_format": "letter",
            }
        )
        closed_txt_jobs.append(
            {
                "job_id": f"closed_v72|text|{iid}",
                "item_id": iid,
                "ladder_id": it["ladder_id"],
                "level": int(it.get("level", it.get("turn", 0))),
                "condition": "text",
                "prompt": closed_q + CLOSED_TEXT_SUFFIX,
                "image": None,
                "image2": None,
                "answer": it["answer"],
                "n_options": int(it.get("n_options") or len(opts)),
                "answer_format": "letter",
            }
        )
    _write_jsonl(out_dir / "closed_v72_img.jsonl", closed_img_jobs)
    _write_jsonl(out_dir / "closed_v72_text.jsonl", closed_txt_jobs)

    summary = {
        "n_ladders": len(out_ladders),
        "n_closed_items": len(closed_img_jobs),
        "by_depth": dict(collections.Counter(r["n_levels"] for r in out_ladders)),
        "by_modality": dict(collections.Counter(r["modality"] for r in out_ladders)),
        "by_modality_class": dict(collections.Counter(r["modality_class"] for r in out_ladders)),
        "n_taxonomies": len({r["hierarchy_key"] for r in out_ladders}),
        "n_unique_questions": len({r["question"] for r in out_ladders}),
        "n_capped_cands": sum(len(tax[c["hierarchy_key"]]["nodes"]) > MAX_CANDS for c in out_cands),
        "max_cands": max((len(c["cands"]) for c in out_cands), default=0),
        "excluded": dict(excluded),
    }
    (out_dir / "build_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Build open-ended hierarchical VQA and closed-MCQ jobs from BioMedTaxonomy-Bench."
    )
    ap.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data"),
        help="Directory containing items.jsonl, ladders.jsonl, images/, and optional taxonomies.json",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path("work"),
        help="Output directory for taxonomy, candidate lists, and job JSONL files",
    )
    ap.add_argument(
        "--extra-aliases",
        type=Path,
        default=None,
        help="Optional JSON file mapping hierarchy_key -> normalized_node -> [aliases]",
    )
    ap.add_argument(
        "--rebuild-taxonomy",
        action="store_true",
        help="Rebuild taxonomy DAG from items/ladders even if taxonomies.json exists in --data-dir",
    )
    ap.add_argument(
        "--skip-image-check",
        action="store_true",
        help="Skip verifying that image files exist under --data-dir/images",
    )
    args = ap.parse_args()
    summary = build_all(
        args.data_dir,
        args.out_dir,
        extra_aliases_path=args.extra_aliases,
        rebuild_taxonomy=args.rebuild_taxonomy,
        skip_image_check=args.skip_image_check,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
