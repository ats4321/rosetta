"""Run manifest: code version, libraries and hardware behind a results file."""

import platform
import subprocess
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

LIBRARIES = ("torch", "transformer-lens", "sae-lens", "transformers", "numpy", "safetensors")


def _run(*command: str) -> str:
    try:
        return subprocess.run(command, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def run_manifest(device: str) -> dict:
    """Refuses to describe a run made from uncommitted code."""
    root = str(Path(__file__).parents[2])
    if _run("git", "-C", root, "status", "--porcelain", "--", "src", "scripts", "uv.lock"):
        raise RuntimeError("commit src/, scripts/ and uv.lock first: results record a git SHA")
    sha = _run("git", "-C", root, "rev-parse", "HEAD")
    if not sha:
        raise RuntimeError("results must be produced from a git checkout")
    hardware = {"machine": platform.machine(), "os": platform.platform(), "device": device}
    if platform.system() == "Darwin":
        hardware["chip"] = _run("sysctl", "-n", "machdep.cpu.brand_string")
        hardware["memory_bytes"] = int(_run("sysctl", "-n", "hw.memsize"))
    elif device == "cuda":
        import torch

        hardware["chip"] = torch.cuda.get_device_name()
    return {
        "git_sha": sha,
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "libraries": {name: version(name) for name in LIBRARIES},
        "hardware": hardware,
    }
