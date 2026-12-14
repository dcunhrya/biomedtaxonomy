#!/usr/bin/env python3
"""Independent non-Claude cross-audit of the 547-row BioMed-Jev test gate using Gemini.

Uses the exact gold-blind candidate-selection system prompt, request format
(`requests.jsonl`), and structured JSON schema from BioMed-Jev validation, then
computes agreement against BioMed-Jev predictions and reference adjudicators.

API key is read from `GEMINI_API_KEY` (or `GOOGLE_API_KEY`) or an optional `--env-file`.

Examples:
  python -m eval.audit_judge_gemini --gate-dir ./validation/gate_labels_test_r3 --model gemini-4-neon --limit 5
  python -m eval.audit_judge_gemini --gate-dir ./validation/gate_labels_test_r3 --model gemini-4-neon --workers 8
  python -m eval.audit_judge_gemini --gate-dir ./validation/gate_labels_test_r3 --judge-classes ./validation/classes_v65_FINALr3.jsonl --score-only
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval._env import load_api_key

SYSTEM_PROMPT = """You label how a free-text answer to a biomedical image question maps onto a fixed taxonomy.
You get the answer field, a list of candidate taxonomy nodes (with letters; some are nested: "a kind of: X" means the node is a child of X), and the answer to label. You do not see the image and you do not know the correct answer; do not guess it. Judge only what the answer text says.

Decide:
1. choice: the letter of the MOST SPECIFIC candidate that the answer's final committed answer names or falls under:
   - the candidate itself, or an unambiguous synonym, abbreviation, spelling variant, or the same concept with extra location/size/descriptive words that do not make it a different kind (e.g. "large right pleural effusion" names "pleural effusion");
   - or a more specific kind of it that is not itself listed (e.g. "eosinophil" falls under "granulocyte" when "eosinophil" is not listed). Use domain knowledge for is-a relations.
   If the answer names a listed candidate, pick that candidate, not its parent.
   Otherwise use one of:
   - HEDGED: commits to two or more different candidates, gives a differential, or changes its mind without settling ("X or Y", "likely X, cannot exclude Y"). A single answer with a parenthetical synonym or "X, a type of Y" (Y a parent of X) is not a hedge: label X.
   - OTHER: the answer is not any candidate and not a more specific kind of any candidate (wrong axis, unrelated concept, broader than every candidate, or a sign/feature that is not itself one of the nodes).
   - NO_ANSWER: empty, refused, cut off, garbled, or only restates the question.
2. exact: true if the answer names the chosen candidate itself (synonyms/variants included); false if it names a more specific kind of the chosen candidate. Use true for HEDGED/OTHER/NO_ANSWER.
Reply with JSON only."""

GEMINI_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "choice": {"type": "STRING"},
        "exact": {"type": "BOOLEAN"},
        "reason": {"type": "STRING"},
    },
    "required": ["choice", "exact", "reason"],
}

REASON_KEYS = {"HEDGED", "OTHER", "NO_ANSWER"}


def parse_label(rec: dict[str, Any], text: str) -> dict[str, Any] | None:
    try:
        j = json.loads(text)
        ch = str(j["choice"]).strip()
    except Exception:
        return None
    if ch in REASON_KEYS:
        return {"map": ch, "exact": None, "reason": j.get("reason")}
    if len(ch) == 2 and ch[1] == ")":
        ch = ch[0]
    letters = rec["letters"]
    idx = None
    if len(ch) == 1 and ch.isupper():
        idx = ord(ch) - 65
    elif ch.startswith("a") and ch[1:].isdigit():
        idx = int(ch[1:])
    if idx is None or not (0 <= idx < len(letters)):
        return None
    return {"map": letters[idx], "exact": bool(j["exact"]), "reason": j.get("reason")}


def node_eq(a: dict[str, Any], b: dict[str, Any]) -> bool:
    if a["map"] != b["map"]:
        return False
    if a["map"] in REASON_KEYS:
        return True
    return (a.get("exact") is not False) == (b.get("exact") is not False)


def call_one(
    key: str,
    model: str,
    rec: dict[str, Any],
    *,
    thinking_budget: int | None = None,
    max_retries: int = 5,
) -> dict[str, Any]:
    import requests

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={key}"
    gen_cfg: dict[str, Any] = {
        "temperature": 0.0,
        "maxOutputTokens": 16384,
        "responseMimeType": "application/json",
        "responseSchema": GEMINI_SCHEMA,
    }
    if thinking_budget is not None:
        gen_cfg["thinkingConfig"] = {"thinkingBudget": thinking_budget}
    payload = {
        "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
        "contents": [{"role": "user", "parts": [{"text": rec["text"]}]}],
        "generationConfig": gen_cfg,
    }
    last_err = None
    for attempt in range(max_retries):
        try:
            r = requests.post(url, json=payload, timeout=120)
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(min(30, 2**attempt + random.random()))
                last_err = f"HTTP {r.status_code}: {r.text[:200]}"
                continue
            r.raise_for_status()
            data = r.json()
            cands = data.get("candidates") or []
            if not cands:
                last_err = f"no candidates: {json.dumps(data)[:200]}"
                time.sleep(2)
                continue
            parts = cands[0].get("content", {}).get("parts") or []
            text = ""
            for p in parts:
                if p.get("thought"):
                    continue
                if "text" in p:
                    text = p["text"]
            usage = data.get("usageMetadata", {})
            finish = cands[0].get("finishReason")
            lab = parse_label(rec, text)
            return {
                "rid": rec["rid"],
                "label": lab,
                "raw": text,
                "finish": finish,
                "usage": usage,
                "error": None if lab is not None else f"parse_failed:{text[:120]}",
            }
        except Exception as exc:
            last_err = str(exc)[:250]
            time.sleep(min(20, 2**attempt + random.random()))
    return {"rid": rec["rid"], "label": None, "raw": None, "finish": None, "usage": {}, "error": last_err}


def run_labeling(
    gate_dir: Path,
    out_dir: Path,
    model: str,
    api_key: str,
    *,
    limit: int | None = None,
    workers: int = 8,
    thinking_budget: int | None = None,
) -> Path:
    reqs = [json.loads(line) for line in (gate_dir / "requests.jsonl").open(encoding="utf-8") if line.strip()]
    out_path = out_dir / f"results_{model.replace('/', '_')}.jsonl"

    done: dict[str, dict[str, Any]] = {}
    if out_path.exists():
        for line in out_path.open(encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                if r.get("label") is not None:
                    done[r["rid"]] = r

    todo = [r for r in reqs if r["rid"] not in done]
    if limit is not None:
        todo = todo[:limit]
    print(f"model={model} total={len(reqs)} already_ok={len(done)} todo={len(todo)} workers={workers}", flush=True)
    if not todo:
        return out_path

    t0 = time.time()
    ok = bad = in_tok = out_tok = thought_tok = 0
    with out_path.open("a", encoding="utf-8") as f:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(call_one, api_key, model, r, thinking_budget=thinking_budget): r for r in todo}
            for idx, fut in enumerate(concurrent.futures.as_completed(futs), 1):
                res = fut.result()
                f.write(json.dumps(res, ensure_ascii=False) + "\n")
                f.flush()
                if res["label"] is not None:
                    ok += 1
                else:
                    bad += 1
                    print(f"  FAIL {res['rid']}: {res.get('error')}", flush=True)
                u = res.get("usage") or {}
                in_tok += u.get("promptTokenCount", 0)
                out_tok += u.get("candidatesTokenCount", 0)
                thought_tok += u.get("thoughtsTokenCount", 0)
                if idx % 25 == 0 or idx == len(todo):
                    dt = time.time() - t0
                    print(
                        f"  [{idx}/{len(todo)}] ok={ok} bad={bad} in={in_tok} out={out_tok} thought={thought_tok} ({dt:.1f}s)",
                        flush=True,
                    )
    return out_path


def _weighted_node_acc(
    rids: list[str],
    pred: dict[str, dict[str, Any]],
    ref: dict[str, dict[str, Any]],
    weights: dict[str, float],
    rows_by_rid: dict[str, dict[str, Any]],
    B: int = 2000,
) -> dict[str, Any]:
    tw = sum(weights[r] for r in rids)
    pt = sum(weights[r] * node_eq(pred[r], ref[r]) for r in rids) / max(1e-9, tw)
    by_img: dict[str, list[str]] = collections.defaultdict(list)
    for r in rids:
        by_img[rows_by_rid[r]["image_id"]].append(r)
    imgs = sorted(by_img)
    rng = random.Random(7)
    bs = []
    for _ in range(B):
        num = den = 0.0
        for _ in range(len(imgs)):
            for r in by_img[imgs[rng.randrange(len(imgs))]]:
                w = weights[r]
                den += w
                if node_eq(pred[r], ref[r]):
                    num += w
        bs.append(num / max(1e-9, den))
    bs.sort()
    return {
        "n": len(rids),
        "node_acc": round(100.0 * pt, 2),
        "ci95": [round(100.0 * bs[int(0.025 * B)], 2), round(100.0 * bs[int(0.975 * B) - 1], 2)],
    }


def score_results(
    gate_dir: Path,
    out_dir: Path,
    model: str,
    judge_classes_path: Path | None,
    B: int = 2000,
) -> None:
    res_path = out_dir / f"results_{model.replace('/', '_')}.jsonl"
    rows = [json.loads(line) for line in (gate_dir / "rows.jsonl").open(encoding="utf-8") if line.strip()]
    rows_by_rid = {r["rid"]: r for r in rows}
    strata = json.loads((gate_dir / "strata.json").read_text(encoding="utf-8"))

    gem: dict[str, dict[str, Any]] = {}
    for line in res_path.open(encoding="utf-8"):
        if line.strip():
            x = json.loads(line)
            if x.get("label") is not None and x["rid"] in rows_by_rid:
                gem[x["rid"]] = x["label"]

    weights = {
        r["rid"]: strata[r["stratum"]]["N"] / max(1, strata[r["stratum"]]["n"])
        for r in rows
        if r["rid"] in gem
    }
    rids_gem = [r["rid"] for r in rows if r["rid"] in gem]
    summary: dict[str, Any] = {
        "model": model,
        "n_total": len(rows),
        "n_gemini_resolved": len(gem),
        "comparisons": {},
    }

    # Optional GPT-6 Astra comparison if present in gate_dir
    ast_path = gate_dir / "results_astra.jsonl"
    ast: dict[str, dict[str, Any]] = {}
    if ast_path.exists():
        for line in ast_path.open(encoding="utf-8"):
            if line.strip():
                x = json.loads(line)
                if x.get("label") and x["rid"] in rows_by_rid:
                    ast[x["rid"]] = x["label"]
        rids_ag = [r for r in rids_gem if r in ast]
        if rids_ag:
            summary["comparisons"]["astra_vs_gemini"] = _weighted_node_acc(
                rids_ag, ast, gem, weights, rows_by_rid, B=B
            )

    # BioMed-Jev comparison if judge_classes_path provided
    if judge_classes_path and judge_classes_path.exists():
        jev = {
            x["rid"]: x
            for x in (json.loads(line) for line in judge_classes_path.open(encoding="utf-8") if line.strip())
            if x["rid"] in rows_by_rid
        }
        rids_jg = [r for r in rids_gem if r in jev]
        if rids_jg:
            summary["comparisons"]["biomed_jev_vs_gemini"] = _weighted_node_acc(
                rids_jg, jev, gem, weights, rows_by_rid, B=B
            )
            if ast:
                nc_rids = [r for r in rids_jg if r in ast and node_eq(gem[r], ast[r])]
                if nc_rids:
                    summary["comparisons"]["biomed_jev_vs_non_claude_consensus"] = _weighted_node_acc(
                        nc_rids, jev, gem, weights, rows_by_rid, B=B
                    )

    out_json = out_dir / f"audit_summary_{model.replace('/', '_')}.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"\nSaved audit summary -> {out_json}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Independent Gemini cross-audit of BioMed-Jev's 547-row test gate.")
    ap.add_argument("--gate-dir", type=Path, default=Path("validation/gate_labels_test_r3"), help="Directory containing requests.jsonl, rows.jsonl, strata.json")
    ap.add_argument("--out-dir", type=Path, default=Path("work/gemini_audit"), help="Directory for Gemini results and audit summary")
    ap.add_argument("--judge-classes", type=Path, default=None, help="Optional BioMed-Jev classes JSONL (e.g. classes_v65_FINALr3.jsonl)")
    ap.add_argument("--model", default="gemini-4-neon", help="Gemini model ID (default: gemini-4-neon)")
    ap.add_argument("--limit", type=int, default=None, help="Optional request cap for canary testing")
    ap.add_argument("--workers", type=int, default=8, help="Concurrent HTTP worker threads")
    ap.add_argument("--thinking-budget", type=int, default=None, help="Optional Gemini thinkingBudget override")
    ap.add_argument("--score-only", action="store_true", help="Skip API calls and score existing results")
    ap.add_argument("--bootstrap", type=int, default=2000, help="Bootstrap resamples (default: 2000)")
    ap.add_argument("--env-file", type=Path, default=None, help="Optional .env file containing GEMINI_API_KEY")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if not args.score_only:
        api_key = load_api_key(("GEMINI_API_KEY", "GOOGLE_API_KEY"), env_file=args.env_file)
        run_labeling(
            args.gate_dir,
            args.out_dir,
            args.model,
            api_key,
            limit=args.limit,
            workers=args.workers,
            thinking_budget=args.thinking_budget,
        )
    if args.limit is None or args.score_only:
        score_results(args.gate_dir, args.out_dir, args.model, args.judge_classes, B=args.bootstrap)


if __name__ == "__main__":
    main()
