# LLM Compression for CPU Inference

This project studies capability-aware compression of large language models for inference on CPUs and consumer hardware. It covers quantization, pruning and distillation. The aim is to judge a compressed model by which capabilities it keeps, as well as by its size, memory use and speed on an ordinary laptop.

**Status:** the uncompressed baselines are complete: speed and memory on the CPU, and quality for each capability. No compression method is implemented yet.

## Hardware

| Component | Spec |
|---|---|
| CPU | Intel Core i7-12650H (10 cores, 16 threads) |
| RAM | 16 GB |
| GPU | NVIDIA RTX 3050, 4 GB (not used for these results) |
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

## Run the quality benchmarks

```powershell
# ARC, HellaSwag, MMLU, GSM8K and IFEval (needs a clean git state; -EstimateOnly prints the expected time)
powershell -ExecutionPolicy Bypass -File scripts\run_baseline.ps1

# WikiText-2 perplexity
python -m src.eval --model Qwen/Qwen2.5-0.5B-Instruct --revision 7ae557604adf67be50417f59c2c2f167def9a775 --dtype fp32
```

HumanEval executes code written by the model, so it runs on a Colab GPU with `notebooks/humaneval_colab.ipynb`.

## Results so far

### Speed and memory

Qwen2.5-0.5B-Instruct, uncompressed, on the CPU above: 256 prompt tokens, 128 new tokens, greedy decoding, seed 0. Timings are mean ± sample standard deviation over 5 runs in one session, after one warm-up.

| Metric | bf16, 6 threads | fp32, 6 threads | fp32, 10 threads |
|---|---|---|---|
| Time to first token (s) | 4.27 ± 0.15 | 0.52 ± 0.02 | 0.63 ± 0.04 |
| Decode speed (tokens/s) | 21.0 ± 0.6 | 16.5 ± 0.1 | 16.0 ± 0.1 |
| Total generation time (s) | 10.31 ± 0.09 | 8.22 ± 0.05 | 8.56 ± 0.03 |
| Load time (s, single measurement) | 1.21 | 1.51 | 1.48 |
| Peak process RAM, load (MB) | 1331 | 2289 | 2281 |
| Peak process RAM, generation (MB) | 1353 | 2319 | 2322 |

- MB means 2^20 bytes. The weights on disk are 942 MB in every case, because fp32 is converted from the same bf16 checkpoint at load time.
- These runs predate the first commit, so their `git_commit` field is `null`.

### Quality by capability

Qwen2.5-0.5B-Instruct, uncompressed, fp32, seed 0. Every number comes from the files in `results/baseline/`.

| Capability | Benchmark and metric | Score | Stderr | n | n-shot | Chat template |
|---|---|---|---|---|---|---|
| Science reasoning | ARC-Challenge, `acc_norm` | 36.5% | 3.4 | 200 | 0 | no |
| Common sense | HellaSwag, `acc_norm` | 49.0% | 3.5 | 200 | 0 | no |
| Knowledge | MMLU clinical knowledge, `acc` | 55.5% | 3.5 | 200 | 5 | no |
| Knowledge | MMLU high school biology, `acc` | 54.0% | 3.5 | 200 | 5 | no |
| Knowledge | MMLU high school macroeconomics, `acc` | 48.0% | 3.5 | 200 | 5 | no |
| Knowledge | MMLU high school mathematics, `acc` | 34.0% | 3.4 | 200 | 5 | no |
| Knowledge | MMLU philosophy, `acc` | 50.5% | 3.5 | 200 | 5 | no |
| Maths | GSM8K, `flexible-extract` | 38.0% | 3.4 | 200 | 5 | yes |
| Maths | GSM8K, `strict-match` | 10.5% | 2.2 | 200 | 5 | yes |
| Instruction following | IFEval, prompt-level strict | 20.0% | 2.8 | 200 | 0 | yes |
| Instruction following | IFEval, prompt-level loose | 22.0% | 2.9 | 200 | 0 | yes |
| Code | HumanEval, pass@1 | 26.2% | 3.4 | 164 | 0 | no |
| Language modelling | WikiText-2 perplexity (lower is better) | 13.65 | n/a | 299,077 tokens | n/a | no |

- **Small samples:** ARC, HellaSwag, GSM8K, IFEval and each MMLU subject use only the first 200 questions. Use these scores to compare models within this project, not with published results.
- **Hardware:** everything ran on the CPU above with 6 threads, except HumanEval, which ran on a Colab Tesla T4.
- **GSM8K:** the scores are from the run with a 512-token answer limit. An earlier run with a 256-token limit cut off 48 of 200 answers, so it is in `results/superseded/`. `strict-match` only accepts answers written as `#### number`, so it mostly measures formatting.
- **WikiText-2:** raw test split, 1,024-token windows, stride 512, each token scored once.
- **Other superseded runs:** ARC and HellaSwag were run twice with identical scores. The official runs are the reruns, which also saved the model's answers. The first runs are also in `results/superseded/`.

### Compressed models

| Method | Size | Speed | Quality |
|---|---|---|---|
| Quantized | TODO | TODO | TODO |
| Pruned | TODO | TODO | TODO |
| Distilled | TODO | TODO | TODO |
