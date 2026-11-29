"""Verify Python dependencies, CUDA availability, model registry, and dataset manifests."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main() -> int:
    missing: list[str] = []
    versions: dict[str, str] = {}
    for mod in ("torch", "torchvision", "cv2", "PIL", "numpy", "yaml", "pydantic", "fastapi", "open_clip", "faiss", "piexif", "reportlab", "pytest", "imagetrace"):
        try:
            m = __import__(mod)
            versions[mod] = str(getattr(m, "__version__", "installed"))
        except Exception as exc:
            missing.append(f"{mod}: {exc}")

    import torch
    from imagetrace.models.registry import ModelRegistry

    cuda_ok = torch.cuda.is_available()
    gpu_info: dict[str, object] = {"cuda_available": cuda_ok}
    if cuda_ok:
        free_b, total_b = torch.cuda.mem_get_info()
        gpu_info.update({
            "device_name": torch.cuda.get_device_name(0),
            "free_vram_mb": round(free_b / 1048576, 1),
            "total_vram_mb": round(total_b / 1048576, 1),
        })

    models = {m.model_id: m.status for m in ModelRegistry(ROOT).list_verified()}
    manifests = sorted(p.relative_to(ROOT).as_posix() for p in (ROOT / "datasets" / "manifests").glob("*/*.jsonl"))

    report = {
        "project_root": str(ROOT),
        "versions": versions,
        "missing": missing,
        "hardware": gpu_info,
        "models": models,
        "manifests": manifests,
    }
    print(json.dumps(report, indent=2))
    return 1 if missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
