"""
Automatic hardware-aware installer for PassLLM Inference.
Detects NVIDIA (CUDA), AMD (ROCm on Linux/WSL or DirectML on Windows),
Apple Silicon (MPS), Google Colab, or CPU, and installs the optimal PyTorch
and dependency packages automatically.

Usage:
    python install.py
    python install.py --dry-run
"""

import argparse
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent
REQUIREMENTS_FILE = ROOT_DIR / "requirements.txt"


def _run_cmd(cmd, dry_run=False):
    pretty = " ".join(cmd)
    if dry_run:
        print(f"[DRY-RUN] {pretty}")
        return
    print(f"[+] Running: {pretty}")
    subprocess.check_call(cmd)


def _cmd_succeeds(cmd) -> bool:
    try:
        res = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=5,
        )
        return res.returncode == 0
    except Exception:
        return False


def _detect_windows_gpu_names() -> str:
    try:
        res = subprocess.run(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "(Get-CimInstance Win32_VideoController).Name -join '; '",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=8,
        )
        if res.returncode == 0:
            return res.stdout.strip()
    except Exception:
        pass
    return ""


def _detect_linux_amd_gpu() -> bool:
    if Path("/dev/kfd").exists():
        return True
    if shutil.which("rocminfo") and _cmd_succeeds(["rocminfo"]):
        return True
    if shutil.which("lspci"):
        try:
            res = subprocess.run(
                ["lspci"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=5
            )
            out = res.stdout.lower()
            if "amd" in out and ("vga" in out or "display" in out or "3d" in out):
                return True
        except Exception:
            pass
    return False


def detect_platform() -> str:
    if "COLAB_RELEASE_TAG" in os.environ or "COLAB_GPU" in os.environ:
        return "colab"

    system = platform.system()

    if shutil.which("nvidia-smi") and _cmd_succeeds(["nvidia-smi"]):
        return "nvidia"

    if system == "Darwin":
        return "mps" if platform.machine().lower() in ("arm64", "aarch64") else "cpu"

    if system == "Linux":
        if _detect_linux_amd_gpu():
            return "amd_rocm"
        return "cpu"

    if system == "Windows":
        gpu_names = _detect_windows_gpu_names()
        lower = gpu_names.lower()
        if "nvidia" in lower:
            return "nvidia"
        if "amd" in lower or "radeon" in lower:
            return "amd_dml"
        return "cpu"

    return "cpu"


def load_requirements(exclude_names):
    if not REQUIREMENTS_FILE.exists():
        return []
    pkgs = []
    for raw in REQUIREMENTS_FILE.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        base_name = line.split(">=")[0].split("<=")[0].split("==")[0].split("<")[0].split(">")[0].strip().lower()
        if base_name not in exclude_names:
            pkgs.append(line)
    return pkgs


def main():
    parser = argparse.ArgumentParser(description="PassLLM Automatic Hardware Installer")
    parser.add_argument("--dry-run", action="store_true", help="Print install commands without running them")
    args = parser.parse_args()

    target = detect_platform()
    pip_base = [sys.executable, "-m", "pip", "install"]

    print(f"[+] Detected platform: {target} ({platform.system()} / {platform.machine()})")

    if target == "colab":
        print("[+] Google Colab detected — preserving pre-matched CUDA PyTorch.")
        pkgs = load_requirements(exclude_names={"torch"})
        if pkgs:
            _run_cmd(pip_base + pkgs, dry_run=args.dry_run)

    elif target == "nvidia":
        print("[+] NVIDIA GPU detected — installing CUDA 12.4 PyTorch + bitsandbytes.")
        _run_cmd(
            pip_base + ["torch", "--index-url", "https://download.pytorch.org/whl/cu124"],
            dry_run=args.dry_run,
        )
        pkgs = load_requirements(exclude_names={"torch"})
        if pkgs:
            _run_cmd(pip_base + pkgs, dry_run=args.dry_run)

    elif target == "amd_rocm":
        print("[+] AMD GPU on Linux/WSL detected — installing ROCm 6.2 PyTorch.")
        _run_cmd(
            pip_base + ["torch", "--index-url", "https://download.pytorch.org/whl/rocm6.2"],
            dry_run=args.dry_run,
        )
        pkgs = load_requirements(exclude_names={"torch", "bitsandbytes"})
        if pkgs:
            _run_cmd(pip_base + pkgs, dry_run=args.dry_run)

    elif target == "amd_dml":
        print("[+] AMD GPU on Windows detected — installing torch-directml.")
        _run_cmd(pip_base + ["torch-directml"], dry_run=args.dry_run)
        pkgs = load_requirements(exclude_names={"torch", "bitsandbytes"})
        if pkgs:
            _run_cmd(pip_base + pkgs, dry_run=args.dry_run)

    elif target == "mps":
        print("[+] Apple Silicon detected — installing PyTorch with MPS support.")
        _run_cmd(pip_base + ["torch"], dry_run=args.dry_run)
        pkgs = load_requirements(exclude_names={"torch", "bitsandbytes"})
        if pkgs:
            _run_cmd(pip_base + pkgs, dry_run=args.dry_run)

    else:
        print("[+] No supported GPU detected — installing CPU PyTorch.")
        _run_cmd(pip_base + ["torch"], dry_run=args.dry_run)
        pkgs = load_requirements(exclude_names={"torch", "bitsandbytes"})
        if pkgs:
            _run_cmd(pip_base + pkgs, dry_run=args.dry_run)

    print("[+] Installation complete!")


if __name__ == "__main__":
    main()
