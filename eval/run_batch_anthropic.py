#!/usr/bin/env python3
"""Anthropic Message Batches API runner for BioMedTaxonomy-Bench (Claude Opus 5.5 & Sonnet 5.5).

Uses validated low-effort decoding parameters:
  - claude-opus-5-5:   max_tokens=1024, output_config={"effort": "low"}
  - claude-sonnet-5-5: max_tokens=1024, output_config={"effort": "low"}, thinking={"type": "between_tools"}
  - Dual-image input `[img1, img2, text]` whenever `image2` is present.

API key is read from `ANTHROPIC_API_KEY` or an optional `--env-file`.

Example:
  python -m eval.run_batch_anthropic canary --jobs-dir ./work --images-dir ./data/images
  python -m eval.run_batch_anthropic submit --jobs-dir ./work --images-dir ./data/images --stem open_hier_v72_img
  python -m eval.run_batch_anthropic collect --out-dir ./work/raw --state-dir ./work/batch_state --wait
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

MAX_REQS_PER_BATCH = 400
MAX_BYTES_PER_BATCH = 5 * 1024 * 1024


def enc_img(img_dir: Path, name: str) -> dict[str, Any]:
    p = img_dir / name
    mt = mimetypes.guess_type(str(p))[0] or "image/jpeg"
    if mt not in ("image/jpeg", "image/png", "image/gif", "image/webp"):
        mt = "image/jpeg"
    return {
        "type": "image",
        "source": {
            "type": "base64",
            "media_type": mt,
            "data": base64.b64encode(p.read_bytes()).decode("ascii"),
        },
    }


def build_params(model: str, job: dict[str, Any], img_dir: Path, max_tokens: int = 1024) -> dict[str, Any]:
    content: list[dict[str, Any]] = []
    if job.get("image"):
        content.append(enc_img(img_dir, job["image"]))
    if job.get("image2"):
        content.append(enc_img(img_dir, job["image2"]))
    content.append({"type": "text", "text": job["prompt"]})
    params: dict[str, Any] = {
        "model": model,
        "max_tokens": max_tokens,
        "output_config": {"effort": "low"},
        "messages": [{"role": "user", "content": content}],
    }
    if "sonnet" in model:
        params["thinking"] = {"type": "between_tools"}
    return params


def extract_text(content_blocks: Any) -> str:
    parts = []
    for b in content_blocks:
        t = b.get("type") if isinstance(b, dict) else getattr(b, "type", None)
        if t == "text":
            parts.append(b.get("text", "") if isinstance(b, dict) else getattr(b, "text", ""))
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


def cmd_canary(
    models: list[str],
    stem: str,
    jobs_dir: Path,
    img_dir: Path,
    api_key: str,
    max_tokens: int,
    n_canary: int,
) -> None:
    import anthropic

    client = anthropic.Anthropic(api_key=api_key, max_retries=2, timeout=120)
    jobs = [
        json.loads(line)
        for line in (jobs_dir / f"{stem}.jsonl").open(encoding="utf-8")
        if line.strip()
    ][:n_canary]
    for m in models:
        ti = to = 0
        print(f"\n=== Anthropic CANARY: {m} ({stem}, n={len(jobs)}) ===")
        for j in jobs:
            params = build_params(m, j, img_dir, max_tokens=max_tokens)
            msg = client.messages.create(**params)
            ti += msg.usage.input_tokens
            to += msg.usage.output_tokens
            txt = extract_text(msg.content)
            print(
                f"  {j['item_id']} | in={msg.usage.input_tokens:4d} out={msg.usage.output_tokens:3d} | {txt[:80]!r}"
            )
        print(f"  Mean tokens: in={ti / max(1, len(jobs)):.0f}, out={to / max(1, len(jobs)):.0f}")


def cmd_submit(
    models: list[str],
    stem: str,
    jobs_dir: Path,
    img_dir: Path,
    raw_dir: Path,
    state_dir: Path,
    api_key: str,
    max_tokens: int,
) -> None:
    import anthropic

    state_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)
    ledger = state_dir / "anthropic_batches.jsonl"
    client = anthropic.Anthropic(api_key=api_key, max_retries=4, timeout=300)
    jobs = [
        json.loads(line)
        for line in (jobs_dir / f"{stem}.jsonl").open(encoding="utf-8")
        if line.strip()
    ]

    in_flight: dict[tuple[str, str], set[str]] = {}
    for b in load_ledger(ledger):
        if b.get("status") not in ("failed", "canceled"):
            in_flight.setdefault((b["stem"], b["model"]), set()).update(b["item_ids"])

    for m in models:
        done = load_done_ids(raw_dir, stem, m) | in_flight.get((stem, m), set())
        todo = [j for j in jobs if j["item_id"] not in done]
        print(f"[submit {m} | {stem}] total={len(jobs)}, skip={len(done)}, todo={len(todo)}", flush=True)
        if not todo:
            continue

        chunks: list[list[tuple[dict[str, Any], dict[str, Any]]]] = []
        cur: list[tuple[dict[str, Any], dict[str, Any]]] = []
        cur_bytes = 0
        for j in todo:
            cid = f"{stem}__{j['item_id']}".replace("|", "_")[:64]
            req = {"custom_id": cid, "params": build_params(m, j, img_dir, max_tokens=max_tokens)}
            sz = len(json.dumps(req))
            if cur and (len(cur) >= MAX_REQS_PER_BATCH or cur_bytes + sz > MAX_BYTES_PER_BATCH):
                chunks.append(cur)
                cur, cur_bytes = [], 0
            cur.append((j, req))
            cur_bytes += sz
        if cur:
            chunks.append(cur)

        for idx, ch in enumerate(chunks, 1):
            reqs = [r for _, r in ch]
            iids = [j["item_id"] for j, _ in ch]
            cids = {r["custom_id"]: j["item_id"] for j, r in ch}
            batch = client.messages.batches.create(requests=reqs)
            rec = {
                "batch_id": batch.id,
                "model": m,
                "stem": stem,
                "chunk": f"{idx}/{len(chunks)}",
                "n_reqs": len(reqs),
                "item_ids": iids,
                "cid_to_iid": cids,
                "submitted_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "collected": False,
            }
            with ledger.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"  SUBMITTED {m} chunk {idx}/{len(chunks)} ({len(reqs)} reqs) -> {batch.id}", flush=True)


def cmd_poll_collect(
    raw_dir: Path,
    state_dir: Path,
    api_key: str,
    *,
    wait: bool,
    collect: bool,
) -> None:
    import anthropic

    ledger = state_dir / "anthropic_batches.jsonl"
    client = anthropic.Anthropic(api_key=api_key, max_retries=2, timeout=180)
    while True:
        rows = load_ledger(ledger)
        if not rows:
            print("No Anthropic batches in ledger.")
            return
        pending = 0
        updated = False
        for rec in rows:
            if rec.get("collected"):
                continue
            b = client.messages.batches.retrieve(rec["batch_id"])
            rc = b.request_counts
            print(
                f"  {rec['batch_id']} | {rec['model']:18s} {rec['chunk']:5s} | status={b.processing_status:11s} "
                f"ok={rc.succeeded} err={rc.errored} proc={rc.processing}",
                flush=True,
            )
            if b.processing_status == "ended":
                if collect:
                    raw_dir.mkdir(parents=True, exist_ok=True)
                    out_p = raw_dir / f"{rec['stem']}__{rec['model']}.jsonl"
                    existing = load_done_ids(raw_dir, rec["stem"], rec["model"])
                    n_new = n_err = 0
                    with out_p.open("a", encoding="utf-8") as fo:
                        for entry in client.messages.batches.results(rec["batch_id"]):
                            iid = rec["cid_to_iid"][entry.custom_id]
                            if iid in existing:
                                continue
                            if entry.result.type == "succeeded":
                                msg = entry.result.message
                                fo.write(
                                    json.dumps(
                                        {
                                            "item_id": iid,
                                            "ladder_id": iid if "open_hier" in rec["stem"] else None,
                                            "model": rec["model"],
                                            "text": extract_text(msg.content),
                                            "n_input_tokens": msg.usage.input_tokens,
                                            "n_output_tokens": msg.usage.output_tokens,
                                            "stop_reason": msg.stop_reason,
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
                    updated = True
                    print(
                        f"    -> COLLECTED {n_new} rows (errors={n_err}) into {out_p.name}",
                        flush=True,
                    )
            else:
                pending += 1

        if updated:
            with ledger.open("w", encoding="utf-8") as f:
                for r in rows:
                    f.write(json.dumps(r) + "\n")
        if not wait or pending == 0:
            break
        time.sleep(20)


def main() -> None:
    ap = argparse.ArgumentParser(description="Anthropic Batch API runner for BioMedTaxonomy-Bench.")
    ap.add_argument("cmd", choices=["canary", "submit", "poll", "collect"])
    ap.add_argument("--models", default="claude-opus-5-5,claude-sonnet-5-5", help="Comma-separated model IDs")
    ap.add_argument("--stem", default="open_hier_v72_img", help="Job JSONL file stem inside --jobs-dir")
    ap.add_argument("--jobs-dir", type=Path, default=Path("work"), help="Directory containing job JSONL files")
    ap.add_argument("--images-dir", type=Path, default=Path("data/images"), help="Directory containing images")
    ap.add_argument("--out-dir", type=Path, default=Path("work/raw"), help="Directory for collected raw outputs")
    ap.add_argument("--state-dir", type=Path, default=Path("work/batch_state"), help="Directory for batch ledger state")
    ap.add_argument("--max-tokens", type=int, default=1024, help="Max output tokens per request")
    ap.add_argument("--canary-n", type=int, default=5, help="Number of requests for canary subcommand")
    ap.add_argument("--wait", action="store_true", help="Poll until all batches complete")
    ap.add_argument("--env-file", type=Path, default=None, help="Optional .env file containing ANTHROPIC_API_KEY")
    args = ap.parse_args()

    api_key = load_api_key(("ANTHROPIC_API_KEY",), env_file=args.env_file)
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    if args.cmd == "canary":
        cmd_canary(models, args.stem, args.jobs_dir, args.images_dir, api_key, args.max_tokens, args.canary_n)
    elif args.cmd == "submit":
        cmd_submit(models, args.stem, args.jobs_dir, args.images_dir, args.out_dir, args.state_dir, api_key, args.max_tokens)
    elif args.cmd == "poll":
        cmd_poll_collect(args.out_dir, args.state_dir, api_key, wait=args.wait, collect=False)
    elif args.cmd == "collect":
        cmd_poll_collect(args.out_dir, args.state_dir, api_key, wait=args.wait, collect=True)


if __name__ == "__main__":
    main()
