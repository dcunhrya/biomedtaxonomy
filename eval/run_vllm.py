#!/usr/bin/env python3
"""Single-GPU vLLM runner for BioMedTaxonomy-Bench open-weight VLMs (11 pinned models).

Features:
  - Supports dual-image items (`image` + `image2`) via `limit_mm_per_prompt={"image": 2}`.
  - Transparently patches OctoMed-7B's missing `preprocessor_config.json` from
    `Qwen/Qwen2.5-VL-7B-Instruct` inside a temporary directory (or `--patch-dir`).
  - Uses pinned Hugging Face revisions and greedy decoding (`temperature=0.0`, `seed=0`).
  - Model-aware `max_tokens` (256 for concise instruct models, 1024-1536 for reasoning models)
    and prefix caching for high throughput.

Example:
  CUDA_VISIBLE_DEVICES=0 python -m eval.run_vllm \\
      --images-dir ./data/images \\
      --jobs ./work/open_hier_v72_img.jsonl \\
      --out-dir ./work/raw \\
      --model Qwen3-VL-8B-Instruct
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
import time
from pathlib import Path

# (repo_id, revision, max_model_len, max_tokens, gpu_memory_utilization)
MODELS: dict[str, tuple[str, str, int, int, float]] = {
    "Qwen2.5-VL-7B-Instruct": ("Qwen/Qwen2.5-VL-7B-Instruct", "cc594898137f460bfe9f0759e9844b3ce807cfb5", 8192, 256, 0.90),
    "OctoMed-7B": ("OctoMed/OctoMed-7B", "f84fa4b60dc8104273ac2bf3b341f870b74f90c4", 8192, 1536, 0.90),
    "QoQ-Med-VL-7B": ("ddvd233/QoQ-Med-VL-7B", "aedfc42114c42fed85e5eef91466131e9597d750", 8192, 1536, 0.90),
    "Qwen3-VL-8B-Instruct": ("Qwen/Qwen3-VL-8B-Instruct", "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b", 8192, 256, 0.90),
    "OctoMed-8B": ("OctoMed/OctoMed-8B", "f5d8be54bd51", 8192, 1536, 0.90),
    "MediX-R1-8B": ("MBZUAI/MediX-R1-8B", "d24f465972b7f807fd87fb58a1e4a9d7c90a4945", 8192, 1536, 0.90),
    "gemma-4-26B-A4B-it": ("google/gemma-4-26B-A4B-it", "4d7ae4984b7d", 8192, 1024, 0.90),
    "medgemma-2-26b-a4b-it": ("google/medgemma-2-26b-a4b-it", "7b3cfd24a901", 8192, 1024, 0.90),
    "Qwen3-VL-32B-Instruct": ("Qwen/Qwen3-VL-32B-Instruct", "0cfaf48183f594c314753d30a4c4974bc75f3ccb", 8192, 256, 0.94),
    "Lingshu-32B": ("lingshu-medical-mllm/Lingshu-32B", "36b98277cacb", 8192, 256, 0.94),
    "MediX-R1-30B": ("MBZUAI/MediX-R1-30B", "8c232c99c3ad", 8192, 1536, 0.90),
}


def prepare_octomed_7b(patch_dir: Path | None = None) -> tuple[Path, bool]:
    """Create a local symlinked snapshot of OctoMed-7B with Qwen2.5-VL preprocessor files."""
    import huggingface_hub as hub

    repo, rev, *_ = MODELS["OctoMed-7B"]
    base_repo, base_rev, *_ = MODELS["Qwen2.5-VL-7B-Instruct"]
    snap = Path(hub.snapshot_download(repo, revision=rev))

    cleanup = patch_dir is None
    if patch_dir is None:
        target = Path(tempfile.mkdtemp(prefix="octomed7b_patched_"))
    else:
        target = patch_dir.expanduser().resolve()
        if target.exists():
            shutil.rmtree(target)
        target.mkdir(parents=True)

    for p in snap.iterdir():
        os.symlink(p, target / p.name)
    base_snap = Path(
        hub.snapshot_download(
            base_repo,
            revision=base_rev,
            allow_patterns=[
                "preprocessor_config.json",
                "video_preprocessor_config.json",
                "chat_template.json",
            ],
        )
    )
    for fn in ("preprocessor_config.json", "video_preprocessor_config.json", "chat_template.json"):
        if not (target / fn).exists():
            src = base_snap / fn
            if src.exists():
                shutil.copy2(src, target / fn)
                print(f"[OctoMed-7B] copied {fn} from {base_repo}", flush=True)
            else:
                print(f"[OctoMed-7B] note: {fn} not present in {base_repo}", flush=True)
    return target, cleanup


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Run pinned open-weight VLMs via vLLM on BioMedTaxonomy-Bench jobs."
    )
    ap.add_argument("--images-dir", type=Path, default=Path("data/images"), help="Directory containing benchmark images")
    ap.add_argument("--jobs", type=Path, default=Path("work/open_hier_v72_img.jsonl"), help="Input job JSONL file")
    ap.add_argument("--out-dir", type=Path, default=Path("work/raw"), help="Output directory for raw model JSONL")
    ap.add_argument("--model", choices=sorted(MODELS.keys()), help="Pinned model name to run")
    ap.add_argument("--patch-dir", type=Path, default=None, help="Optional directory for OctoMed-7B preprocessor patch (defaults to tempdir)")
    ap.add_argument("--max-model-len", type=int, default=None, help="Override max_model_len")
    ap.add_argument("--max-tokens", type=int, default=None, help="Override max_tokens")
    ap.add_argument("--gpu-memory-utilization", type=float, default=None, help="Override vLLM gpu_memory_utilization")
    ap.add_argument("--seed", type=int, default=0, help="Sampling seed (default: 0)")
    ap.add_argument("--list-models", action="store_true", help="Print all pinned models and exit")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if args.list_models:
        for name, (repo, rev, max_len, max_tok, util) in MODELS.items():
            print(f"{name:26s}  {repo}@{rev}  max_len={max_len} max_tok={max_tok} util={util}")
        return
    if not args.model:
        raise SystemExit("Error: --model is required (or pass --list-models).")

    from vllm import LLM, SamplingParams

    img_dir = args.images_dir.resolve()
    jobs_path = args.jobs.resolve()
    out_dir = args.out_dir.resolve()
    name = args.model
    out_dir.mkdir(parents=True, exist_ok=True)

    stem = jobs_path.stem
    dest = out_dir / f"{stem}__{name}.jsonl"
    jobs = [json.loads(line) for line in jobs_path.open(encoding="utf-8") if line.strip()]

    if dest.exists():
        n_done = sum(1 for line in dest.open(encoding="utf-8") if line.strip())
        if n_done >= len(jobs):
            print(f"[SKIP] {dest.name} already complete ({n_done}/{len(jobs)})", flush=True)
            return

    repo, rev, default_max_len, default_max_tok, default_util = MODELS[name]
    max_len = args.max_model_len or default_max_len
    max_tok = args.max_tokens or default_max_tok
    util = args.gpu_memory_utilization or default_util

    patch_path: Path | None = None
    cleanup_patch = False
    try:
        t_load = time.time()
        if name == "OctoMed-7B":
            patch_path, cleanup_patch = prepare_octomed_7b(args.patch_dir)
            kw: dict[str, object] = {"model": str(patch_path)}
        else:
            kw = {"model": repo, "revision": rev, "tokenizer_revision": rev}

        extra = {"max_num_seqs": 64} if "32B" in name else {}
        llm = LLM(
            **kw,
            max_model_len=max_len,
            gpu_memory_utilization=util,
            limit_mm_per_prompt={"image": 2},
            allowed_local_media_path=str(img_dir),
            enable_prefix_caching=True,
            seed=args.seed,
            **extra,
        )
        print(
            f"[LOADED] {name} in {time.time() - t_load:.1f}s (max_len={max_len}, max_tok={max_tok})",
            flush=True,
        )

        convs = []
        for j in jobs:
            content = []
            if j.get("image"):
                content.append({"type": "image_url", "image_url": {"url": "file://" + str(img_dir / j["image"])}})
            if j.get("image2"):
                content.append({"type": "image_url", "image_url": {"url": "file://" + str(img_dir / j["image2"])}})
            content.append({"type": "text", "text": j["prompt"]})
            convs.append([{"role": "user", "content": content}])

        sp = SamplingParams(temperature=0.0, max_tokens=max_tok)
        t0 = time.time()
        outs = llm.chat(convs, sp, use_tqdm=True)
        elapsed = time.time() - t0
        per = elapsed / max(1, len(jobs))

        tmp = dest.with_suffix(".tmp")
        with tmp.open("w", encoding="utf-8") as f:
            for j, o in zip(jobs, outs):
                c = o.outputs[0]
                f.write(
                    json.dumps(
                        {
                            "job_id": j["job_id"],
                            "item_id": j["item_id"],
                            "ladder_id": j["ladder_id"],
                            "model": name,
                            "text": c.text,
                            "n_input_tokens": len(o.prompt_token_ids),
                            "n_output_tokens": len(c.token_ids),
                            "finish_reason": c.finish_reason,
                            "error": None,
                            "seconds": round(per, 3),
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
        tmp.rename(dest)
        print(f"[DONE] {name}: {len(jobs)} items in {elapsed:.1f}s ({per:.3f}s/item)", flush=True)
    finally:
        if cleanup_patch and patch_path is not None and patch_path.exists():
            shutil.rmtree(patch_path, ignore_errors=True)


if __name__ == "__main__":
    main()
