#!/usr/bin/env python3
"""Google Gemini Batch API runner for BioMedTaxonomy-Bench (`gemini-4-neon`).

Uses the Gemini File Batch API (`google-genai`) with low thinking level and
automatic size-bounded JSONL chunking (<= 2,500 reqs and <= 300 MB per file).

API key is read from `GEMINI_API_KEY` (or `GOOGLE_API_KEY`) or an optional `--env-file`.

Example:
  python -m eval.run_batch_gemini canary --jobs-dir ./work --images-dir ./data/images
  python -m eval.run_batch_gemini submit --stems open_hier_v72_img,closed_v72_text,closed_v72_img
  python -m eval.run_batch_gemini collect --wait
"""
from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import sys
import time
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval._env import load_api_key

MAX_REQS_PER_BATCH = 2500
MAX_BYTES_PER_BATCH = 300 * 1024 * 1024
TERMINAL = {
    "JOB_STATE_SUCCEEDED",
    "JOB_STATE_FAILED",
    "JOB_STATE_CANCELLED",
    "JOB_STATE_EXPIRED",
}


def enc_part(img_dir: Path, name: str) -> dict[str, Any]:
    p = img_dir / name
    mt = mimetypes.guess_type(str(p))[0] or "image/jpeg"
    if mt not in ("image/jpeg", "image/png", "image/gif", "image/webp"):
        mt = "image/jpeg"
    return {
        "inline_data": {
            "mime_type": mt,
            "data": base64.b64encode(p.read_bytes()).decode("ascii"),
        }
    }


def build_request(job: dict[str, Any], img_dir: Path, max_output_tokens: int = 2048) -> dict[str, Any]:
    parts: list[dict[str, Any]] = []
    if job.get("image"):
        parts.append(enc_part(img_dir, job["image"]))
    if job.get("image2"):
        parts.append(enc_part(img_dir, job["image2"]))
    parts.append({"text": job["prompt"]})
    return {
        "contents": [{"role": "user", "parts": parts}],
        "generation_config": {
            "max_output_tokens": max_output_tokens,
            "thinking_config": {"thinking_level": "LOW"},
        },
    }


def extract_text_from_resp(resp: dict[str, Any]) -> str:
    cands = resp.get("candidates") or []
    if not cands:
        return ""
    parts = (cands[0].get("content") or {}).get("parts") or []
    texts = [p.get("text", "") for p in parts if not p.get("thought") and p.get("text")]
    return "\n".join(texts).strip()


def load_done_ids(raw_dir: Path, stem: str, model: str) -> set[str]:
    p = raw_dir / f"{stem}__{model}.jsonl"
    if not p.exists():
        return set()
    return {json.loads(line)["item_id"] for line in p.open(encoding="utf-8") if line.strip()}


def load_ledger(ledger: Path) -> list[dict[str, Any]]:
    if not ledger.exists():
        return []
    return [json.loads(line) for line in ledger.open(encoding="utf-8") if line.strip()]


def save_ledger(ledger: Path, rows: list[dict[str, Any]]) -> None:
    ledger.parent.mkdir(parents=True, exist_ok=True)
    with ledger.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def cmd_canary(
    model: str,
    stems: list[str],
    jobs_dir: Path,
    img_dir: Path,
    api_key: str,
    max_output_tokens: int,
) -> None:
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)
    samples: list[tuple[str, dict[str, Any]]] = []
    for stem in stems:
        p = jobs_dir / f"{stem}.jsonl"
        if p.exists():
            with p.open(encoding="utf-8") as f:
                first = f.readline()
                if first.strip():
                    samples.append((stem, json.loads(first)))
    if not samples:
        raise FileNotFoundError(f"No matching job files found in {jobs_dir} for stems {stems}")

    print(f"=== Gemini CANARY: {model} (n={len(samples)}) ===")
    for stem, j in samples:
        parts = []
        if j.get("image"):
            p = img_dir / j["image"]
            mt = mimetypes.guess_type(str(p))[0] or "image/jpeg"
            parts.append(types.Part.from_bytes(data=p.read_bytes(), mime_type=mt))
        if j.get("image2"):
            p2 = img_dir / j["image2"]
            mt2 = mimetypes.guess_type(str(p2))[0] or "image/jpeg"
            parts.append(types.Part.from_bytes(data=p2.read_bytes(), mime_type=mt2))
        parts.append(types.Part.from_text(text=j["prompt"]))
        resp = client.models.generate_content(
            model=model,
            contents=parts,
            config=types.GenerateContentConfig(
                max_output_tokens=max_output_tokens,
                thinking_config=types.ThinkingConfig(thinking_level=types.ThinkingLevel.LOW),
            ),
        )
        um = resp.usage_metadata
        print(
            f"  {stem:18s} {j['item_id']:20s} | in={um.prompt_token_count} out={um.candidates_token_count} "
            f"think={getattr(um, 'thoughts_token_count', None)} | {(resp.text or '').strip()[:70]!r}"
        )


def cmd_submit(
    model: str,
    stems: list[str],
    jobs_dir: Path,
    img_dir: Path,
    raw_dir: Path,
    state_dir: Path,
    api_key: str,
    max_output_tokens: int,
) -> None:
    from google import genai
    from google.genai import types

    state_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = state_dir / "gemini_files"
    tmp_dir.mkdir(exist_ok=True)
    ledger_path = state_dir / "gemini_batches.jsonl"
    client = genai.Client(api_key=api_key)

    already_queued: dict[str, set[str]] = {}
    for rec in load_ledger(ledger_path):
        if rec.get("model", model) == model and rec.get("state") not in (
            "JOB_STATE_FAILED",
            "JOB_STATE_CANCELLED",
            "JOB_STATE_EXPIRED",
        ):
            already_queued.setdefault(rec["stem"], set()).update(rec["item_ids"])

    for stem in stems:
        jobs = [
            json.loads(line)
            for line in (jobs_dir / f"{stem}.jsonl").open(encoding="utf-8")
            if line.strip()
        ]
        skip = load_done_ids(raw_dir, stem, model) | already_queued.get(stem, set())
        todo = [j for j in jobs if j["item_id"] not in skip]
        print(f"[gemini prep {stem}] total={len(jobs)}, skip={len(skip)}, todo={len(todo)}", flush=True)
        if not todo:
            continue

        chunks: list[list[tuple[dict[str, Any], dict[str, Any]]]] = []
        cur: list[tuple[dict[str, Any], dict[str, Any]]] = []
        cur_b = 0
        for j in todo:
            key = f"{stem}__{j['item_id']}"
            obj = {"key": key, "request": build_request(j, img_dir, max_output_tokens=max_output_tokens)}
            sz = len(json.dumps(obj))
            if cur and (len(cur) >= MAX_REQS_PER_BATCH or cur_b + sz > MAX_BYTES_PER_BATCH):
                chunks.append(cur)
                cur, cur_b = [], 0
            cur.append((j, obj))
            cur_b += sz
        if cur:
            chunks.append(cur)

        for idx, ch in enumerate(chunks, 1):
            fpath = tmp_dir / f"{stem}__chunk{idx}of{len(chunks)}_{int(time.time())}.jsonl"
            with fpath.open("w", encoding="utf-8") as f:
                for _, obj in ch:
                    f.write(json.dumps(obj, ensure_ascii=False) + "\n")
            up = client.files.upload(
                file=str(fpath),
                config=types.UploadFileConfig(display_name=f"{stem}_{idx}of{len(chunks)}", mime_type="jsonl"),
            )
            job = client.batches.create(
                model=model,
                src=up.name,
                config={"display_name": f"{stem}_{idx}of{len(chunks)}"},
            )
            fpath.unlink(missing_ok=True)
            rec = {
                "batch_name": job.name,
                "uploaded_file": up.name,
                "model": model,
                "stem": stem,
                "chunk": f"{idx}/{len(chunks)}",
                "n_reqs": len(ch),
                "item_ids": [j["item_id"] for j, _ in ch],
                "key_to_iid": {obj["key"]: j["item_id"] for j, obj in ch},
                "state": str(job.state),
                "submitted_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "collected": False,
            }
            ledger = load_ledger(ledger_path)
            ledger.append(rec)
            save_ledger(ledger_path, ledger)
            print(f"  SUBMITTED [gemini] {stem} {idx}/{len(chunks)} ({len(ch)} reqs) -> {job.name}", flush=True)


def cmd_poll_collect(
    raw_dir: Path,
    state_dir: Path,
    api_key: str,
    *,
    wait: bool,
    collect: bool,
) -> None:
    from google import genai

    ledger_path = state_dir / "gemini_batches.jsonl"
    client = genai.Client(api_key=api_key)
    while True:
        rows = load_ledger(ledger_path)
        if not rows:
            print("No Gemini batches in ledger.")
            return
        pending = 0
        changed = False
        for rec in rows:
            if rec.get("collected"):
                continue
            job = client.batches.get(name=rec["batch_name"])
            st = str(job.state).split(".")[-1]
            print(f"  [gemini] {rec['batch_name']} | {rec['stem']:18s} {rec['chunk']:5s} | state={st}", flush=True)
            rec["state"] = st
            if st == "JOB_STATE_SUCCEEDED":
                if collect:
                    raw_dir.mkdir(parents=True, exist_ok=True)
                    model = rec["model"]
                    out_p = raw_dir / f"{rec['stem']}__{model}.jsonl"
                    existing = load_done_ids(raw_dir, rec["stem"], model)
                    dest_file = job.dest.file_name
                    raw_bytes = client.files.download(file=dest_file)
                    n_new = n_err = 0
                    with out_p.open("a", encoding="utf-8") as fo:
                        for line in raw_bytes.decode("utf-8").splitlines():
                            if not line.strip():
                                continue
                            entry = json.loads(line)
                            iid = rec["key_to_iid"][entry["key"]]
                            if iid in existing:
                                continue
                            if entry.get("response"):
                                resp = entry["response"]
                                um = resp.get("usageMetadata") or {}
                                fo.write(
                                    json.dumps(
                                        {
                                            "item_id": iid,
                                            "ladder_id": iid if "open_hier" in rec["stem"] else None,
                                            "model": model,
                                            "text": extract_text_from_resp(resp),
                                            "n_input_tokens": um.get("promptTokenCount"),
                                            "n_output_tokens": um.get("candidatesTokenCount"),
                                            "thoughts_tokens": um.get("thoughtsTokenCount"),
                                            "error": None,
                                        },
                                        ensure_ascii=False,
                                    )
                                    + "\n"
                                )
                                n_new += 1
                            else:
                                n_err += 1
                    rec["collected"] = True
                    rec["n_collected"] = n_new
                    rec["n_errors"] = n_err
                    changed = True
                    print(f"    -> COLLECTED {n_new} rows (errors={n_err}) into {out_p.name}", flush=True)
            elif st in TERMINAL:
                changed = True
                print(f"    -> TERMINAL ERROR {st}: {getattr(job, 'error', None)}", flush=True)
            else:
                pending += 1

        if changed:
            save_ledger(ledger_path, rows)
        if not wait or pending == 0:
            break
        time.sleep(30)


def main() -> None:
    ap = argparse.ArgumentParser(description="Google Gemini Batch API runner for BioMedTaxonomy-Bench.")
    ap.add_argument("cmd", choices=["canary", "submit", "poll", "collect"])
    ap.add_argument("--model", default="gemini-4-neon", help="Gemini model ID (default: gemini-4-neon)")
    ap.add_argument(
        "--stems",
        default="open_hier_v72_img,closed_v72_text,closed_v72_img",
        help="Comma-separated job file stems inside --jobs-dir",
    )
    ap.add_argument("--jobs-dir", type=Path, default=Path("work"), help="Directory containing job JSONL files")
    ap.add_argument("--images-dir", type=Path, default=Path("data/images"), help="Directory containing images")
    ap.add_argument("--out-dir", type=Path, default=Path("work/raw"), help="Directory for collected raw outputs")
    ap.add_argument("--state-dir", type=Path, default=Path("work/batch_state"), help="Directory for batch ledger state")
    ap.add_argument("--max-output-tokens", type=int, default=2048, help="Max output tokens per request")
    ap.add_argument("--wait", action="store_true", help="Poll until all batches complete")
    ap.add_argument("--env-file", type=Path, default=None, help="Optional .env file containing GEMINI_API_KEY")
    args = ap.parse_args()

    api_key = load_api_key(("GEMINI_API_KEY", "GOOGLE_API_KEY"), env_file=args.env_file)
    stems = [s.strip() for s in args.stems.split(",") if s.strip()]
    if args.cmd == "canary":
        cmd_canary(args.model, stems, args.jobs_dir, args.images_dir, api_key, args.max_output_tokens)
    elif args.cmd == "submit":
        cmd_submit(
            args.model,
            stems,
            args.jobs_dir,
            args.images_dir,
            args.out_dir,
            args.state_dir,
            api_key,
            args.max_output_tokens,
        )
    elif args.cmd == "poll":
        cmd_poll_collect(args.out_dir, args.state_dir, api_key, wait=args.wait, collect=False)
    elif args.cmd == "collect":
        cmd_poll_collect(args.out_dir, args.state_dir, api_key, wait=args.wait, collect=True)


if __name__ == "__main__":
    main()
