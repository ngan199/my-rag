"""
Hardware probes.

The M1 has one 16 GB unified memory shared by CPU, GPU and the Ollama server, so
  - the generator server's memory comes from Ollama (/api/ps)
  - this process's GPU memory comes from torch.mps
  - free system memory comes from macOS (memory_pressure)
"""
import json
import re
import subprocess

import requests
import torch

from common.config import CFG


def get_device() -> torch.device:
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def _sh(cmd: list[str]) -> str:
    return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()


def system_free_pct() -> float:
    """macOS's own 'System-wide memory free percentage'."""
    try:
        m = re.search(r"free percentage:\s*(\d+)%", _sh(["memory_pressure"]))
        return float(m.group(1)) if m else float("nan")
    except Exception:
        return float("nan")


def server_memory_gb() -> float:
    """Memory held by models loaded in the Ollama server."""
    try:
        models = requests.get(f"{CFG.GEN_ENDPOINT}/api/ps", timeout=5).json().get("models", [])
        return round(sum(m.get("size_vram", 0) for m in models) / 1024**3, 2)
    except Exception:
        return float("nan")


def gpu_report() -> dict:
    """Return chip / memory / GPU backend, and assert the hardware the full run was planned for."""
    chip = _sh(["sysctl", "-n", "machdep.cpu.brand_string"])
    total = int(_sh(["sysctl", "-n", "hw.memsize"])) / 1024**3
    rep = {
        "chip": chip,
        "total_gb": round(total, 1),            # unified memory: CPU + GPU + Ollama share it
        "free_pct": system_free_pct(),
        "gpu_backend": "mps" if torch.backends.mps.is_available() else "cpu",
        "torch": torch.__version__,
    }
    print(json.dumps(rep, indent=2))
    if not CFG.SMOKE_TEST:      # full runs are planned for the M1 16 GB
        assert rep["gpu_backend"] == "mps", "expected the Apple GPU (MPS) to be available"
        assert total >= 15.5, f"expected ~16 GB unified memory, got {total:.1f} GB"
    return rep


def memory_snapshot(tag: str) -> dict:
    """Log server-side and this-process memory after a load step."""
    kernel = round(torch.mps.current_allocated_memory() / 1024**3, 2) if torch.backends.mps.is_available() else 0.0
    snap = {"tag": tag, "server_gb": server_memory_gb(), "kernel_gb": kernel, "free_pct": system_free_pct()}
    print(f"[mem] {tag:22} ollama={snap['server_gb']}GB  kernel={snap['kernel_gb']}GB  free={snap['free_pct']}%")
    return snap
