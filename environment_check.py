from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-cpu", action="store_true", help="For local correctness tests only.")
    parser.add_argument("--output", type=Path, default=Path("runs/environment.json"))
    args = parser.parse_args()
    import torch
    import torchvision

    device_ok = torch.cuda.is_available()
    report = {
        "recorded_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "torch_cuda": torch.version.cuda,
        "cuda_available": device_ok,
        "cpu_count": os.cpu_count(),
        "torch_cpu_threads": torch.get_num_threads(),
        "devices": [],
        "packages": {},
    }
    for name in ("numpy", "scipy", "matplotlib", "pandas", "pyarrow", "Pillow", "requests", "click", "tqdm", "psutil"):
        report["packages"][name] = importlib.metadata.version(name)
    for index in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(index)
        with torch.cuda.device(index):
            x = torch.arange(16, dtype=torch.float32, device=f"cuda:{index}")
            value = float((x * x).sum().cpu())
        if value != 1240.0:
            raise RuntimeError(f"CUDA arithmetic check failed on device {index}")
        report["devices"].append({
            "index": index,
            "name": props.name,
            "total_memory_gib": round(props.total_memory / 1024**3, 2),
            "compute_capability": list(torch.cuda.get_device_capability(index)),
        })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    frozen = subprocess.run([sys.executable, "-m", "pip", "freeze"], check=True, capture_output=True, text=True)
    args.output.with_name("requirements-runtime.txt").write_text(frozen.stdout, encoding="utf-8")
    print(json.dumps(report, indent=2))
    if not device_ok and not args.allow_cpu:
        print("CUDA is unavailable. This is not a submission run; use a GPU runtime with CUDA-enabled PyTorch.", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

