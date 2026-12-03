"""Measurement: stage timers, background resource sampling, hardware + dependency fingerprint.

Notes on measurement boundaries:
- Timings use time.perf_counter() (monotonic, high resolution); GPU work is synchronized first.
- Memory for Pipeline B includes the separate Ollama server/runner processes, not only Python.
- GPU memory is device-wide (nvidia-smi), so it includes other processes on the GPU; the
  baseline before a run is recorded so the delta can be read separately.
- Provider-side (Anthropic) hardware usage is not observable and is never estimated.
"""
from __future__ import annotations

import os
import platform
import shutil
import subprocess
import threading
import time
from contextlib import contextmanager
from importlib import metadata

import psutil


class StageTimer:
    def __init__(self):
        self.stages: dict[str, float] = {}

    @contextmanager
    def stage(self, name: str, sync_fn=None):
        t0 = time.perf_counter()
        try:
            yield
        finally:
            if sync_fn:
                sync_fn()
            self.stages[name] = self.stages.get(name, 0.0) + time.perf_counter() - t0

    def total(self, exclude: tuple[str, ...] = ("model_loading",)) -> float:
        return sum(v for k, v in self.stages.items() if k not in exclude)


def _ollama_procs() -> list[psutil.Process]:
    out = []
    for p in psutil.process_iter(["name"]):
        try:
            if p.info["name"] and "ollama" in p.info["name"].lower():
                out.append(p)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return out


def gpu_memory_used_mb() -> float | None:
    if not shutil.which("nvidia-smi"):
        return None
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=5,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        return float(r.stdout.strip().splitlines()[0])
    except Exception:
        return None


def gpu_temperature_c() -> float | None:
    if not shutil.which("nvidia-smi"):
        return None
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=5,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        return float(r.stdout.strip().splitlines()[0])
    except Exception:
        return None


class ResourceMonitor:
    """Samples memory/CPU of this Python process and (optionally) Ollama processes."""

    def __init__(self, include_ollama: bool = False, interval_s: float = 0.25, gpu_every: int = 4):
        self.include_ollama = include_ollama
        self.interval_s = interval_s
        self.gpu_every = gpu_every
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.samples: list[dict] = []
        self.gpu_baseline_mb = None

    def __enter__(self):
        self.proc = psutil.Process(os.getpid())
        self.proc.cpu_percent(None)
        self.gpu_baseline_mb = gpu_memory_used_mb()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
        except Exception:
            pass
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def _run(self):
        i = 0
        ollama = _ollama_procs() if self.include_ollama else []
        for p in ollama:
            try:
                p.cpu_percent(None)
            except psutil.Error:
                pass
        while not self._stop.is_set():
            s = {"t": time.perf_counter()}
            try:
                s["py_rss_mb"] = self.proc.memory_info().rss / 2**20
                s["py_cpu_pct"] = self.proc.cpu_percent(None)
            except psutil.Error:
                pass
            if self.include_ollama:
                rss = cpu = 0.0
                for p in ollama:
                    try:
                        rss += p.memory_info().rss / 2**20
                        cpu += p.cpu_percent(None)
                    except psutil.Error:
                        continue
                s["ollama_rss_mb"], s["ollama_cpu_pct"] = rss, cpu
            if i % self.gpu_every == 0:
                s["gpu_used_mb"] = gpu_memory_used_mb()
            s["sys_cpu_pct"] = psutil.cpu_percent(None)
            self.samples.append(s)
            i += 1
            self._stop.wait(self.interval_s)

    def __exit__(self, *exc):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)

    def summary(self) -> dict:
        def peak(k):
            v = [s[k] for s in self.samples if s.get(k) is not None]
            return round(max(v), 1) if v else None

        def mean(k):
            v = [s[k] for s in self.samples if s.get(k) is not None]
            return round(sum(v) / len(v), 1) if v else None

        out = {"n_samples": len(self.samples), "python_peak_rss_mb": peak("py_rss_mb"),
               "python_mean_cpu_pct": mean("py_cpu_pct"), "system_mean_cpu_pct": mean("sys_cpu_pct"),
               "gpu_device_peak_used_mb": peak("gpu_used_mb"), "gpu_device_baseline_mb": self.gpu_baseline_mb}
        if self.include_ollama:
            out["ollama_peak_rss_mb"] = peak("ollama_rss_mb")
            out["ollama_mean_cpu_pct"] = mean("ollama_cpu_pct")
        try:
            import torch

            if torch.cuda.is_available():
                out["torch_peak_allocated_mb"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
        except Exception:
            pass
        py = out.get("python_peak_rss_mb") or 0
        ol = out.get("ollama_peak_rss_mb") or 0
        out["combined_local_peak_rss_mb"] = round(py + ol, 1)
        return out


def hardware_info() -> dict:
    info = {"os": f"{platform.system()} {platform.release()} ({platform.version()})",
            "machine": platform.machine(), "python": platform.python_version(),
            "cpu": platform.processor(), "cpu_physical_cores": psutil.cpu_count(logical=False),
            "cpu_logical_cores": psutil.cpu_count(logical=True),
            "ram_gb": round(psutil.virtual_memory().total / 2**30, 1),
            "disk_free_gb": round(shutil.disk_usage(os.getcwd()).free / 2**30, 1)}
    try:
        import torch

        info["torch_cuda"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            info["gpu"] = props.name
            info["gpu_vram_gb"] = round(props.total_memory / 2**30, 1)
            info["cuda_version"] = torch.version.cuda
    except Exception:
        info["torch_cuda"] = False
    if platform.system() == "Windows":
        try:
            r = subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
                               capture_output=True, text=True, timeout=10,
                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            if r.stdout.strip():
                info["cpu"] = r.stdout.strip()
        except Exception:
            pass
    return info


PACKAGES = ["torch", "transformers", "sentence-transformers", "hdbscan", "scikit-learn", "scipy", "statsmodels",
            "pandas", "numpy", "anthropic", "streamlit", "plotly", "psutil", "google-play-scraper", "httpx"]


def dependency_versions() -> dict:
    out = {}
    for p in PACKAGES:
        try:
            out[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            out[p] = None
    return out


def dir_size_mb(path) -> float | None:
    try:
        total = 0
        for root, _, files in os.walk(path):
            for f in files:
                try:
                    total += os.path.getsize(os.path.join(root, f))
                except OSError:
                    pass
        return round(total / 2**20, 1)
    except Exception:
        return None


def hf_model_size_mb(model_id: str) -> float | None:
    """Size of a model in the local Hugging Face cache (snapshot blobs)."""
    from pathlib import Path

    home = Path(os.getenv("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
    d = home / ("models--" + model_id.replace("/", "--")) / "blobs"
    return dir_size_mb(d) if d.exists() else None


def electricity_cost_usd(seconds: float, watts: float, usd_per_kwh: float) -> float:
    """ASSUMED-power estimate: duration (measured) x average draw (assumed) x price (assumed)."""
    return seconds / 3600 * watts / 1000 * usd_per_kwh
