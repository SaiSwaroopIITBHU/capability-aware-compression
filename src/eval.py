"""WikiText-2 (raw, test split) perplexity with a sliding window.

Example:
    python -m src.eval --model Qwen/Qwen2.5-0.5B-Instruct --dtype fp32
"""

from __future__ import annotations

import argparse
import math
from collections.abc import Iterator
from importlib.metadata import version
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from datasets import load_dataset
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.measure import DTYPES, configure_runtime
from src.utils import RESULTS_DIR, PeakMemoryTracker, Timer, save_results

DATASET = "Salesforce/wikitext"
DATASET_CONFIG = "wikitext-2-raw-v1"
DATASET_REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"  # pinned so the text cannot change
IGNORE_INDEX = -100
LIBRARIES = ("torch", "transformers", "tokenizers", "datasets", "numpy")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--revision", default=None, help="model commit to load (default: latest)")
    p.add_argument("--dtype", choices=sorted(DTYPES), default="fp32")
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--max-len", type=int, default=1024)
    p.add_argument("--stride", type=int, default=512)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limit-tokens", type=int, default=None,
                   help="use only the first N tokens (testing; saved to results/raw/)")
    args = p.parse_args()
    if args.max_len < 2 or not 1 <= args.stride < args.max_len:
        p.error("need --max-len >= 2 and 1 <= --stride < --max-len")
    if args.limit_tokens is not None and args.limit_tokens < 2:
        p.error("--limit-tokens must be >= 2")
    return args


def resolve_commit(model_id: str, revision: str | None) -> str | None:
    """Exact model commit for a Hub id; None for a local folder.

    The HF cache stores files under snapshots/<commit>/, so the folder name is the commit.
    """
    if Path(model_id).is_dir():
        return None
    return Path(hf_hub_download(model_id, "config.json", revision=revision)).parent.name


def load_test_ids(tokenizer: Any, limit: int | None) -> torch.Tensor:
    """Token ids of the whole test split, shape (1, n).

    Lines are joined with a blank line, the usual convention for this benchmark.
    Changing the separator changes the perplexity.
    """
    data = load_dataset(DATASET, DATASET_CONFIG, split="test", revision=DATASET_REVISION)
    ids = tokenizer("\n\n".join(data["text"]), return_tensors="pt")["input_ids"]
    return ids if limit is None else ids[:, :limit]


def sliding_windows(
    ids: torch.Tensor, max_len: int, stride: int
) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    """Yield (input_ids, labels) windows.

    Tokens already scored by the previous window stay in the input as context,
    but their labels are -100, so every token is scored at most once.
    """
    n = ids.shape[1]
    prev_end = 0
    for begin in range(0, n, stride):
        end = min(begin + max_len, n)
        window = ids[:, begin:end]
        labels = window.clone()
        labels[:, : prev_end - begin] = IGNORE_INDEX  # empty slice for the first window
        yield window, labels
        prev_end = end
        if end == n:
            break


def window_nll(model: Any, window: torch.Tensor, labels: torch.Tensor) -> tuple[float, int]:
    """Summed negative log-likelihood (nats) and number of scored tokens."""
    logits = model(input_ids=window, use_cache=False).logits
    targets = labels[0, 1:]  # position i predicts token i + 1
    nll = F.cross_entropy(
        logits[0, :-1].float(), targets, ignore_index=IGNORE_INDEX, reduction="sum"
    )
    return nll.item(), int((targets != IGNORE_INDEX).sum())


@torch.no_grad()
def perplexity(model: Any, ids: torch.Tensor, max_len: int, stride: int) -> dict[str, Any]:
    """Token-weighted perplexity: exp(total NLL / number of scored tokens)."""
    n = ids.shape[1]
    n_windows = 1 + max(0, math.ceil((n - max_len) / stride))
    total_nll, scored, done = 0.0, 0, 0
    with Timer() as total:
        for window, labels in sliding_windows(ids, max_len, stride):
            with Timer() as t:
                nll, count = window_nll(model, window, labels)
            total_nll += nll
            scored += count
            done += 1
            if done == 1 or done % 20 == 0 or done == n_windows:
                print(f"window {done}/{n_windows}  ppl so far {math.exp(total_nll / scored):.3f}  "
                      f"{t.elapsed_s:.2f} s/window  ~{(n_windows - done) * t.elapsed_s / 60:.0f} min left",
                      flush=True)
    # Every token except the first (which has no context) must be scored exactly once.
    if done != n_windows or scored != n - 1:
        raise RuntimeError(f"scored {scored} of {n - 1} tokens in {done}/{n_windows} windows")
    mean_nll = total_nll / scored
    return {
        "perplexity": math.exp(mean_nll),
        "mean_nll_nats": mean_nll,
        "tokens_total": n,
        "tokens_scored": scored,
        "windows": done,
        "eval_s": round(total.elapsed_s, 2),
    }


def main() -> None:
    args = parse_args()
    threads = configure_runtime(args.seed, args.threads)

    commit = resolve_commit(args.model, args.revision)
    load_args = {} if commit is None else {"revision": commit}
    tokenizer = AutoTokenizer.from_pretrained(args.model, **load_args)
    ids = load_test_ids(tokenizer, args.limit_tokens)
    with PeakMemoryTracker() as mem:
        model = AutoModelForCausalLM.from_pretrained(
            args.model, dtype=DTYPES[args.dtype], **load_args
        ).eval()
        metrics = perplexity(model, ids, args.max_len, args.stride)

    results = {
        "task": "wikitext2_perplexity",
        "args": vars(args),
        "seed": args.seed,
        "torch_threads_used": threads,
        "model_commit": commit,
        "dataset": {"path": DATASET, "config": DATASET_CONFIG, "split": "test",
                    "revision": DATASET_REVISION},
        "library_versions": {name: version(name) for name in LIBRARIES},
        "memory": mem.as_dict(),
        "metrics": metrics,
    }
    out_dir: Path = RESULTS_DIR / ("baseline" if args.limit_tokens is None else "raw")
    path = save_results(
        results, f"wikitext2_{args.model.replace('/', '--')}_{args.dtype}", out_dir
    )
    print(f"perplexity {metrics['perplexity']:.4f} over {metrics['tokens_scored']} tokens "
          f"in {metrics['eval_s'] / 60:.1f} min\nsaved {path}")


if __name__ == "__main__":
    main()
