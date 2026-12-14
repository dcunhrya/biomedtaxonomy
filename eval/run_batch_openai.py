#!/usr/bin/env python3
"""OpenAI `/v1/responses` Batch API runner for BioMedTaxonomy-Bench.

Supports dual-image inputs, size-bounded chunking (<= 500 reqs and <= 55 MB per file),
and an in-flight batch cap (`--max-inflight`) to stay within enqueued-token limits.

API key is read from `OPENAI_API_KEY` or an optional `--env-file`.

Example:
  python -m eval.run_batch_openai canary --jobs-dir ./work --images-dir ./data/images
  python -m eval.run_batch_openai submit --stems open_hier_v72_img,closed_v72_text,closed_v72_img
  python -m eval.run_batch_openai collect --wait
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

MAX_REQS_PER_BATCH = 500
MAX_BYTES_PER_BATCH = 55 * 1024 * 1024


def enc_img_data_url(img_dir: Path, name: str) -> str:
    p = img_dir / name
    mt = mimetypes.guess_type(str(p))[0] or "image/jpeg"
    if mt not in ("image/jpeg", "image/png", "image/gif", "image/webp"):
        mt = "image/jpeg"
    return f"data:{mt};base64," + base64.b64encode(p.read_bytes()).decode("ascii")


def build_body(job: dict[str, Any], img_dir: Path, model: str, max_output_tokens: int = 1024) -> dict[str, Any]:
    content: list[dict[str, Any]] = []
    if job.get("image"):
        content.append({"type": "input_image", "image_url": enc_img_data_url(img_dir, job["image"])})
    if job.get("image2"):
        content.append({"type": "input_image", "image_url": enc_img_data_url(img_dir, job["image2"])})
    content.append({"type": "input_text", "text": job["prompt"]})
    return {
        "model": model,
        "max_output_tokens": max_output_tokens,
        "reasoning": {"effort": "low"},
        "input": [{"role": "user", "content": content}],
    }


def extract_response_text(body: dict[str, Any]) -> str:
    if body.get("output_text"):
        return str(body["output_text"]).strip()
    parts = []
    for item in body.get("output") or []:
        if item.get("type") == "message":
            for c in item.get("content") or []:
                if c.get("type") in ("output_text", "text"):
                    parts.append(c.get("text", ""))
    return "\n".join(parts).strip()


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
    from openai import OpenAI

    client = OpenAI(api_key=api_key, max_retries=2, timeout=120)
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

    print(f"=== OpenAI CANARY: {model} (n={len(samples)}) ===")
    for stem, j in samples:
        resp = client.responses.create(**build_body(j, img_dir, model, max_output_tokens=max_output_tokens))
        d = resp.model_dump()
        txt = extract_response_text(d)
        u = d.get("usage") or {}
        print(
            f"  {stem:18s} {j['item_id']:20s} | in={u.get('input_tokens')} out={u.get('output_tokens')} "
            f"(reas={(u.get('output_tokens_details') or {}).get('reasoning_tokens')}) | {txt[:70]!r}"
        )


def collect_finished(client: Any, raw_dir: Path, ledger_path: Path, *, collect: bool = True) -> int:
    """Poll OpenAI batches, optionally collect finished ones, and return count still in-flight."""
    rows = load_ledger(ledger_path)
    inflight = 0
    changed = False
    for rec in rows:
        if rec.get("collected") or rec.get("status") in ("failed", "expired", "cancelled"):
            continue
        b = client.batches.retrieve(rec["batch_id"])
        rc = b.request_counts
        print(
            f"  [openai] {rec['batch_id']} | {rec['stem']:18s} {rec['chunk']:6s} | status={b.status:11s} "
            f"done={rc.completed}/{rc.total} fail={rc.failed}",
            flush=True,
        )
        if b.status == "completed":
            if collect:
                raw_dir.mkdir(parents=True, exist_ok=True)
                model = rec["model"]
                out_p = raw_dir / f"{rec['stem']}__{model}.jsonl"
                existing = load_done_ids(raw_dir, rec["stem"], model)
                n_new = n_err = 0
                if b.output_file_id:
                    blob = client.files.content(b.output_file_id).text
                    with out_p.open("a", encoding="utf-8") as fo:
                        for line in blob.splitlines():
                            if not line.strip():
                                continue
                            row = json.loads(line)
                            iid = rec["cid_to_iid"][row["custom_id"]]
                            if iid in existing:
                                continue
                            resp = row.get("response") or {}
                            if resp.get("status_code") == 200:
                                body = resp["body"]
                                u = body.get("usage") or {}
                                fo.write(
                                    json.dumps(
                                        {
                                            "item_id": iid,
                                            "ladder_id": iid if "open_hier" in rec["stem"] else None,
                                            "model": model,
                                            "text": extract_response_text(body),
                                            "n_input_tokens": u.get("input_tokens"),
                                            "n_output_tokens": u.get("output_tokens"),
                                            "reasoning_tokens": (u.get("output_tokens_details") or {}).get(
                                                "reasoning_tokens"
                                            ),
                                            "error": None,
                                        },
                                        ensure_ascii=False,
                                    )
                                    + "\n"
                                )
                                n_new += 1
                            else:
                                n_err += 1
                rec["status"] = "completed"
                rec["collected"] = True
                rec["n_collected"] = n_new
                rec["n_errors"] = n_err
                changed = True
                print(f"    -> COLLECTED {n_new} rows (errors={n_err}) into {out_p.name}", flush=True)
        elif b.status in ("failed", "expired", "cancelled"):
            rec["status"] = b.status
            rec["errors"] = str(b.errors) if b.errors else None
            changed = True
            print(f"    -> BATCH {b.status}: {rec['errors']}", flush=True)
        else:
            inflight += 1
    if changed:
        save_ledger(ledger_path, rows)
    return inflight


def cmd_submit(
    model: str,
    stems: list[str],
    jobs_dir: Path,
    img_dir: Path,
    raw_dir: Path,
    state_dir: Path,
    api_key: str,
    max_output_tokens: int,
    max_inflight: int,
    wait_drain: bool,
) -> None:
    from openai import OpenAI

    state_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = state_dir / "openai_files"
    tmp_dir.mkdir(exist_ok=True)
    ledger_path = state_dir / "openai_batches.jsonl"
    client = OpenAI(api_key=api_key, max_retries=2, timeout=300)

    inflight = collect_finished(client, raw_dir, ledger_path, collect=True)
    ledger = load_ledger(ledger_path)
    already_queued: dict[str, set[str]] = {}
    for rec in ledger:
        if rec.get("model", model) == model and rec.get("status") not in ("failed", "expired", "cancelled"):
            already_queued.setdefault(rec["stem"], set()).update(rec["item_ids"])

    pending_chunks: list[tuple[str, int, int, list[tuple[dict[str, Any], dict[str, Any]]]]] = []
    for stem in stems:
        jobs = [
            json.loads(line)
            for line in (jobs_dir / f"{stem}.jsonl").open(encoding="utf-8")
            if line.strip()
        ]
        skip = load_done_ids(raw_dir, stem, model) | already_queued.get(stem, set())
        todo = [j for j in jobs if j["item_id"] not in skip]
        print(f"[openai prep {stem}] total={len(jobs)}, skip={len(skip)}, todo={len(todo)}", flush=True)
        if not todo:
            continue

        chunks: list[list[tuple[dict[str, Any], dict[str, Any]]]] = []
        cur: list[tuple[dict[str, Any], dict[str, Any]]] = []
        cur_b = 0
        for j in todo:
            cid = f"{stem}__{j['item_id']}"
            line_obj = {
                "custom_id": cid,
                "method": "POST",
                "url": "/v1/responses",
                "body": build_body(j, img_dir, model, max_output_tokens=max_output_tokens),
            }
            sz = len(json.dumps(line_obj))
            if cur and (len(cur) >= MAX_REQS_PER_BATCH or cur_b + sz > MAX_BYTES_PER_BATCH):
                chunks.append(cur)
                cur, cur_b = [], 0
            cur.append((j, line_obj))
            cur_b += sz
        if cur:
            chunks.append(cur)
        for i, ch in enumerate(chunks, 1):
            pending_chunks.append((stem, i, len(chunks), ch))

    for stem, idx, n_tot, ch in pending_chunks:
        while inflight >= max_inflight:
            if not wait_drain:
                print(
                    f"Reached max_inflight={max_inflight}; re-run submit later to send remaining chunks.",
                    flush=True,
                )
                return
            time.sleep(30)
            inflight = collect_finished(client, raw_dir, ledger_path, collect=True)

        fpath = tmp_dir / f"{stem}__chunk{idx}of{n_tot}_{int(time.time())}.jsonl"
        with fpath.open("w", encoding="utf-8") as f:
            for _, obj in ch:
                f.write(json.dumps(obj, ensure_ascii=False) + "\n")
        with fpath.open("rb") as fh:
            up = client.files.create(file=fh, purpose="batch")
        batch = client.batches.create(input_file_id=up.id, endpoint="/v1/responses", completion_window="24h")
        fpath.unlink(missing_ok=True)
        rec = {
            "batch_id": batch.id,
            "input_file_id": up.id,
            "model": model,
            "stem": stem,
            "chunk": f"{idx}/{n_tot}",
            "n_reqs": len(ch),
            "item_ids": [j["item_id"] for j, _ in ch],
            "cid_to_iid": {obj["custom_id"]: j["item_id"] for j, obj in ch},
            "status": batch.status,
            "submitted_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "collected": False,
        }
        ledger = load_ledger(ledger_path)
        ledger.append(rec)
        save_ledger(ledger_path, ledger)
        inflight += 1
        print(f"  SUBMITTED [openai] {stem} {idx}/{n_tot} ({len(ch)} reqs) -> {batch.id}", flush=True)

    if wait_drain:
        while inflight > 0:
            time.sleep(30)
            inflight = collect_finished(client, raw_dir, ledger_path, collect=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="OpenAI Batch API runner for BioMedTaxonomy-Bench.")
    ap.add_argument("cmd", choices=["canary", "submit", "poll", "collect"])
    ap.add_argument("--model", default="gpt-6.2-astra", help="OpenAI model ID (default: gpt-6.2-astra)")
    ap.add_argument(
        "--stems",
        default="open_hier_v72_img,closed_v72_text,closed_v72_img",
        help="Comma-separated job file stems inside --jobs-dir",
    )
    ap.add_argument("--jobs-dir", type=Path, default=Path("work"), help="Directory containing job JSONL files")
    ap.add_argument("--images-dir", type=Path, default=Path("data/images"), help="Directory containing images")
    ap.add_argument("--out-dir", type=Path, default=Path("work/raw"), help="Directory for collected raw outputs")
    ap.add_argument("--state-dir", type=Path, default=Path("work/batch_state"), help="Directory for batch ledger state")
    ap.add_argument("--max-output-tokens", type=int, default=1024, help="Max output tokens per request")
    ap.add_argument("--max-inflight", type=int, default=4, help="Maximum concurrent in-flight batches")
    ap.add_argument("--wait", action="store_true", help="Poll until all batches complete")
    ap.add_argument("--env-file", type=Path, default=None, help="Optional .env file containing OPENAI_API_KEY")
    args = ap.parse_args()

    api_key = load_api_key(("OPENAI_API_KEY",), env_file=args.env_file)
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
            args.max_inflight,
            args.wait,
        )
    elif args.cmd in ("poll", "collect"):
        from openai import OpenAI

        client = OpenAI(api_key=api_key, max_retries=2, timeout=180)
        ledger_path = args.state_dir / "openai_batches.jsonl"
        while True:
            rem = collect_finished(client, args.out_dir, ledger_path, collect=(args.cmd == "collect"))
            if not args.wait or rem == 0:
                break
            time.sleep(30)


if __name__ == "__main__":
    main()
