# LLM Compression for CPU Inference

This project studies capability-aware compression of large language models for inference on CPUs and consumer hardware. It covers quantization, pruning and distillation. The aim is to judge a compressed model by which capabilities it keeps, as well as by its size, memory use and speed on an ordinary laptop.

**Status:** early stage. The speed and memory benchmark works, and uncompressed baselines are recorded. Quality evaluation (`src/eval.py`) and the compression methods are not implemented yet.

## Hardware

| Component | Spec |
|---|---|
| CPU | Intel Core i7-12650H (10 cores, 16 threads) |
| RAM | 16 GB |
| GPU | NVIDIA RTX 3050, 4 GB (not used by the benchmark) |
| OS | Windows 11 |

## Setup

The recorded results used Python 3.10.6. In PowerShell, from the repo root:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

`requirements.txt` points pip at the CPU-only PyTorch wheels. On Colab, leave out `torch` and that index line to keep the preinstalled CUDA build.

**Model cache:** Hugging Face stores models under your user profile by default. To keep them elsewhere, set `HF_HOME` before the first download, then open a new terminal:

```powershell
setx HF_HOME "E:\hf_cache"
```

If a download aborts with `memory allocation ... failed`, turn off the Xet downloader for that terminal and retry:

```powershell
$env:HF_HUB_DISABLE_XET = "1"
```

## Run the speed benchmark

Run it as a module from the repo root (`python src/measure.py` fails with an import error):

```powershell
python -m src.measure --model Qwen/Qwen2.5-0.5B-Instruct --dtype fp32 --threads 6 --prompt-tokens 256 --new-tokens 128 --runs 5 --seed 0
```

`--dtype` accepts `fp32` or `bf16`. The first run downloads the model (about 1 GB). Each run writes a timestamped JSON file to `results/` with its arguments, system info and per-run timings.

## Results so far

Qwen2.5-0.5B-Instruct, uncompressed, on the CPU above: 256 prompt tokens, 128 new tokens, greedy decoding, seed 0. Timings are mean ± sample standard deviation over 5 runs in one session, after one warm-up.

| Metric | bf16, 6 threads | fp32, 6 threads | fp32, 10 threads |
|---|---|---|---|
| Time to first token (s) | 4.27 ± 0.15 | 0.52 ± 0.02 | 0.63 ± 0.04 |
| Decode speed (tokens/s) | 21.0 ± 0.6 | 16.5 ± 0.1 | 16.0 ± 0.1 |
| Total generation time (s) | 10.31 ± 0.09 | 8.22 ± 0.05 | 8.56 ± 0.03 |
| Load time (s, single measurement) | 1.21 | 1.51 | 1.48 |
| Peak process RAM, load (MB) | 1331 | 2289 | 2281 |
| Peak process RAM, generation (MB) | 1353 | 2319 | 2322 |
| Quality | TODO | TODO | TODO |

- MB means 2^20 bytes. The weights on disk are 942 MB in every case, because fp32 is converted from the same bf16 checkpoint at load time.
- These runs predate the first commit, so their `git_commit` field is `null`.

| Compressed models | Size | Speed | Quality |
|---|---|---|---|
| Quantized | TODO | TODO | TODO |
| Pruned | TODO | TODO | TODO |
| Distilled | TODO | TODO | TODO |
