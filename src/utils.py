"""Shared helpers: seeding, system info, memory/time measurement, result saving."""

from __future__ import annotations

import json
import os
import platform
import random
import subprocess
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"

# All "MB" values in this module are 2**20 bytes (MiB), for memory and disk alike.
BYTES_PER_MB = 1024**2


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and PyTorch (CPU and all CUDA devices).

    Note: this does not force deterministic kernels. Some GPU ops stay
    nondeterministic unless torch.use_deterministic_algorithms(True) is set.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # also seeds CUDA devices
    torch.cuda.manual_seed_all(seed)  # no-op without CUDA
    # Only affects subprocesses started after this point, not the running interpreter.
    os.environ["PYTHONHASHSEED"] = str(seed)


def _cpu_name() -> str:
    """Human-readable CPU model name, falling back to platform.processor()."""
    system = platform.system()
    try:
        if system == "Windows":
            import winreg

            key = winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            )
            name, _ = winreg.QueryValueEx(key, "ProcessorNameString")
            return str(name).strip()
        if system == "Linux":
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def get_system_info() -> dict[str, Any]:
    """Describe the machine and runtime that a measurement was taken on."""
    return {
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "cpu": _cpu_name(),
        "physical_cores": psutil.cpu_count(logical=False),
        "logical_threads": psutil.cpu_count(logical=True),
        "total_ram_mb": round(psutil.virtual_memory().total / BYTES_PER_MB, 1),
        "torch_version": torch.__version__,
        "torch_num_threads": torch.get_num_threads(),
        "cuda_available": torch.cuda.is_available(),
    }


class PeakMemoryTracker:
    """Track this process's peak RSS while the `with` block runs.

    A background thread samples RSS every `interval_s` seconds. Results (MB):
    `baseline_mb` (RSS on entry), `peak_mb` (highest sample), and
    `delta_mb` (peak minus baseline).

    Sampling can miss allocations that are freed between two samples. On
    Windows, sleep granularity is often ~15 ms, so the real interval may be
    longer than requested.
    """

    def __init__(self, interval_s: float = 0.01) -> None:
        self.interval_s = interval_s
        self._process = psutil.Process()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._peak_bytes = 0
        self.baseline_mb: float = 0.0
        self.peak_mb: float = 0.0
        self.delta_mb: float = 0.0

    def _rss(self) -> int:
        return self._process.memory_info().rss

    def _sample_loop(self) -> None:
        while not self._stop.is_set():
            self._peak_bytes = max(self._peak_bytes, self._rss())
            self._stop.wait(self.interval_s)

    def __enter__(self) -> PeakMemoryTracker:
        baseline = self._rss()
        self._peak_bytes = baseline
        self.baseline_mb = baseline / BYTES_PER_MB
        self._stop.clear()
        self._thread = threading.Thread(target=self._sample_loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        self._peak_bytes = max(self._peak_bytes, self._rss())  # final sample
        self.peak_mb = self._peak_bytes / BYTES_PER_MB
        self.delta_mb = self.peak_mb - self.baseline_mb

    def as_dict(self) -> dict[str, float]:
        """Results rounded for logging."""
        return {
            "baseline_mb": round(self.baseline_mb, 2),
            "peak_mb": round(self.peak_mb, 2),
            "delta_mb": round(self.delta_mb, 2),
        }


class Timer:
    """Wall-clock timer for a `with` block, using time.perf_counter.

    The duration is available as `elapsed_s` after the block exits.
    """

    def __init__(self) -> None:
        self._start: float = 0.0
        self.elapsed_s: float = 0.0

    def __enter__(self) -> Timer:
        self._start = time.perf_counter()
        return self

    def __exit__(self, *exc: object) -> None:
        self.elapsed_s = time.perf_counter() - self._start


def dir_size_mb(path: str | Path) -> float:
    """Total size in MB of a file, or of every file under a directory."""
    path = Path(path)
    if path.is_file():
        return path.stat().st_size / BYTES_PER_MB
    if not path.is_dir():
        raise FileNotFoundError(path)
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / BYTES_PER_MB


def _git(*args: str) -> str | None:
    """Run a git command in the project root; None if git or the repo is unavailable."""
    try:
        out = subprocess.run(
            ["git", *args],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.stdout.strip()


def get_git_info() -> dict[str, Any]:
    """Current commit hash (None before the first commit) and whether files are uncommitted."""
    status = _git("status", "--porcelain")
    return {
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": bool(status) if status is not None else None,
    }


def save_results(
    results: dict[str, Any],
    name: str,
    results_dir: str | Path = RESULTS_DIR,
) -> Path:
    """Write `results` plus system and git info to `<results_dir>/<name>_<timestamp>.json`.

    Returns the path written. Values JSON cannot encode (e.g. Path) are
    stored as strings.
    """
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    now = datetime.now()
    payload = {
        "name": name,
        "timestamp": now.isoformat(timespec="seconds"),
        **get_git_info(),
        "system": get_system_info(),
        "results": results,
    }
    path = results_dir / f"{name}_{now:%Y%m%d_%H%M%S}.json"
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    return path


if __name__ == "__main__":
    import tempfile

    # Seeding: the same seed must give the same draws.
    set_seed(0)
    a = (random.random(), np.random.rand(), torch.rand(1).item())
    set_seed(0)
    b = (random.random(), np.random.rand(), torch.rand(1).item())
    assert a == b, "set_seed is not reproducible"
    print("set_seed: OK")

    print("system info:", json.dumps(get_system_info(), indent=2))

    with Timer() as t:
        time.sleep(0.2)
    assert 0.19 <= t.elapsed_s < 0.5, t.elapsed_s
    print(f"Timer: slept 0.2 s, measured {t.elapsed_s:.3f} s")

    # Allocate and touch ~200 MB, then free it inside the block.
    with PeakMemoryTracker() as mem:
        buf = np.ones(200 * BYTES_PER_MB // 8, dtype=np.float64)
        time.sleep(0.1)
        del buf
    print("PeakMemoryTracker:", mem.as_dict())
    assert mem.delta_mb > 150, "expected a ~200 MB peak"

    print(f"dir_size_mb(src): {dir_size_mb(Path(__file__).parent):.4f} MB")

    with tempfile.TemporaryDirectory() as tmp:
        out = save_results({"check": 1, "path": Path(tmp)}, "selftest", results_dir=tmp)
        saved = json.loads(out.read_text(encoding="utf-8"))
        assert saved["results"]["check"] == 1
        print(f"save_results: OK ({out.name}, git_commit={saved['git_commit']})")

    print("All self-tests passed.")
