"""CPU efficiency benchmark: model size, load time/RAM, TTFT, decode speed, generation RAM.

Example:
    python -m src.measure --dtype bf16 --threads 8 --runs 5 --seed 0
"""

from __future__ import annotations

import argparse
import statistics
from pathlib import Path
from typing import Any

import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from src.utils import (
    PeakMemoryTracker,
    Timer,
    dir_size_mb,
    save_results,
    set_seed,
)

DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16}
WEIGHT_SUFFIXES = {".safetensors", ".bin", ".pt", ".pth"}

# Fixed source text for the prompt. It is tokenized and tiled to the exact length,
# so the prompt depends only on this text, the tokenizer and --prompt-tokens.
PROMPT_SEED_TEXT = (
    "Model compression reduces the memory and compute needed to run a neural "
    "network. Quantization stores weights with fewer bits, pruning removes "
    "weights or structures that contribute little, and distillation trains a "
    "smaller student model to imitate a larger teacher. "
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--dtype", choices=sorted(DTYPES), default="fp32")
    p.add_argument("--threads", type=int, default=None,
                   help="torch intra-op threads (default: leave torch's default)")
    p.add_argument("--prompt-tokens", type=int, default=256)
    p.add_argument("--new-tokens", type=int, default=128)
    p.add_argument("--runs", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    if args.new_tokens < 2:
        p.error("--new-tokens must be >= 2 to measure decode speed")
    if args.runs < 1 or args.prompt_tokens < 1:
        p.error("--runs and --prompt-tokens must be >= 1")
    return args


def configure_runtime(seed: int, threads: int | None) -> int:
    """Seed everything and set torch's thread count; return the count in effect."""
    set_seed(seed)
    if threads is not None:
        torch.set_num_threads(threads)
    return torch.get_num_threads()


def fetch_snapshot(model_id: str) -> Path:
    """Make sure the model is in the HF cache and return its snapshot folder.

    Done before timing, so load time never includes a download.
    """
    # Skip non-PyTorch exports (ONNX, TF, Flax) so they don't inflate snapshot size.
    ignore = ["onnx/*", "*.onnx", "*.h5", "*.msgpack", "*.ot", "*.tflite"]
    return Path(snapshot_download(model_id, ignore_patterns=ignore))


def disk_sizes(snapshot: Path) -> dict[str, float]:
    """Size of the whole snapshot, and of just the weight files, in MB.

    If a repo ships both .safetensors and .bin copies, only the safetensors
    (what transformers loads) are counted, to avoid double-counting.
    """
    files = [f for f in snapshot.rglob("*") if f.is_file() and f.suffix in WEIGHT_SUFFIXES]
    if any(f.suffix == ".safetensors" for f in files):
        files = [f for f in files if f.suffix == ".safetensors"]
    weights = sum(dir_size_mb(f) for f in files)
    return {
        "snapshot_mb": round(dir_size_mb(snapshot), 2),
        "weights_mb": round(weights, 2),
    }


def load_model(snapshot: Path, dtype: torch.dtype) -> tuple[Any, Any, dict[str, Any]]:
    """Load tokenizer and model from the local snapshot, timing and tracking RAM."""
    tokenizer = AutoTokenizer.from_pretrained(snapshot)
    with PeakMemoryTracker() as mem, Timer() as t:
        model = AutoModelForCausalLM.from_pretrained(snapshot, dtype=dtype)
        model.eval()
    stats = {
        "load_s": round(t.elapsed_s, 4),
        "load_memory": mem.as_dict(),
        "num_parameters": sum(p.numel() for p in model.parameters()),
    }
    return model, tokenizer, stats


def build_prompt_ids(tokenizer: Any, n_tokens: int) -> torch.Tensor:
    """Token ids of exactly `n_tokens`, made by tiling a fixed text's ids.

    Works on ids directly: decoding and re-encoding could change the length.
    """
    base = tokenizer(PROMPT_SEED_TEXT, add_special_tokens=False)["input_ids"]
    repeats = n_tokens // len(base) + 1
    ids = (base * repeats)[:n_tokens]
    return torch.tensor([ids], dtype=torch.long)


def make_generation_config(tokenizer: Any, n_new: int) -> GenerationConfig:
    """Greedy, KV-cached, exactly `n_new` tokens.

    A fresh config so the model's own sampling defaults (temperature, top_p...)
    are not inherited.
    """
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    return GenerationConfig(
        do_sample=False,
        max_new_tokens=n_new,
        min_new_tokens=n_new,
        use_cache=True,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=pad_id,
    )


def timed_generate(model: Any, input_ids: torch.Tensor, config: GenerationConfig) -> float:
    """Run one generate call; return wall time in seconds.

    Checks that exactly max_new_tokens were produced.
    """
    attention_mask = torch.ones_like(input_ids)
    with torch.inference_mode(), Timer() as t:
        out = model.generate(input_ids=input_ids, attention_mask=attention_mask,
                             generation_config=config)
    produced = out.shape[1] - input_ids.shape[1]
    if produced != config.max_new_tokens:
        raise RuntimeError(f"expected {config.max_new_tokens} new tokens, got {produced}")
    return t.elapsed_s


def benchmark_run(model: Any, input_ids: torch.Tensor,
                  cfg_one: GenerationConfig, cfg_n: GenerationConfig) -> dict[str, float]:
    """One measurement: TTFT (1 new token), then full N-token generation."""
    ttft = timed_generate(model, input_ids, cfg_one)
    total = timed_generate(model, input_ids, cfg_n)
    n = cfg_n.max_new_tokens
    decode_s = total - ttft
    return {
        "ttft_s": ttft,
        "total_s": total,
        "decode_s_per_token": decode_s / (n - 1),
        "decode_tokens_per_s": (n - 1) / decode_s,
    }


def summarize(runs: list[dict[str, float]]) -> dict[str, dict[str, Any]]:
    """Mean, sample std (0 for a single run) and per-run values for each metric."""
    summary = {}
    for key in runs[0]:
        values = [r[key] for r in runs]
        summary[key] = {
            "mean": statistics.mean(values),
            "std": statistics.stdev(values) if len(values) > 1 else 0.0,
            "values": values,
        }
    return summary


def main() -> None:
    args = parse_args()
    threads = configure_runtime(args.seed, args.threads)

    snapshot = fetch_snapshot(args.model)
    sizes = disk_sizes(snapshot)
    model, tokenizer, load_stats = load_model(snapshot, DTYPES[args.dtype])

    input_ids = build_prompt_ids(tokenizer, args.prompt_tokens)
    cfg_one = make_generation_config(tokenizer, 1)
    cfg_n = make_generation_config(tokenizer, args.new_tokens)

    # Warm-up (timings discarded). Its RAM is tracked: it includes first-call
    # allocations, and keeps the sampler thread out of the timed runs.
    with PeakMemoryTracker() as gen_mem:
        timed_generate(model, input_ids, cfg_one)
        timed_generate(model, input_ids, cfg_n)

    runs = [benchmark_run(model, input_ids, cfg_one, cfg_n) for _ in range(args.runs)]
    summary = summarize(runs)

    results = {
        "args": vars(args),
        "torch_threads_used": threads,
        "disk": sizes,
        **load_stats,
        "generation_memory": gen_mem.as_dict(),
        "prompt_tokens_actual": input_ids.shape[1],
        "timing": summary,
    }
    path = save_results(results, f"measure_{args.model.replace('/', '--')}_{args.dtype}")

    print(f"saved {path}")
    for key in ("ttft_s", "decode_tokens_per_s"):
        s = summary[key]
        print(f"{key}: {s['mean']:.4f} +/- {s['std']:.4f} (n={len(s['values'])})")
    print(f"load: {load_stats['load_s']:.2f} s, peak RAM delta load "
          f"{load_stats['load_memory']['delta_mb']} MB, generation "
          f"{gen_mem.as_dict()['delta_mb']} MB")


if __name__ == "__main__":
    main()
