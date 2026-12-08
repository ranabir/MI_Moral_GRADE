#!/usr/bin/env python3
"""
Step 00 — Setup check.

Validates that all dependencies, directories, and configs are in place.
Run this first to verify the environment before any experiments.

Usage:
    python scripts/00_setup_check.py
"""

import importlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))


def check_python_version():
    v = sys.version_info
    ok = v.major == 3 and v.minor >= 10
    print(f"{'✅' if ok else '❌'} Python {v.major}.{v.minor}.{v.micro} (need >=3.10)")
    return ok


def check_package(name, import_name=None):
    try:
        mod = importlib.import_module(import_name or name)
        version = getattr(mod, "__version__", "?")
        print(f"  ✅ {name} {version}")
        return True
    except ImportError:
        print(f"  ❌ {name} — not installed")
        return False


def check_dependencies():
    print("\n📦 Core dependencies:")
    packages = [
        ("torch", "torch"),
        ("transformers", "transformers"),
        ("accelerate", "accelerate"),
        ("pydantic", "pydantic"),
        ("pandas", "pandas"),
        ("numpy", "numpy"),
        ("scipy", "scipy"),
        ("sklearn", "sklearn"),
        ("matplotlib", "matplotlib"),
        ("seaborn", "seaborn"),
        ("yaml", "yaml"),
        ("tqdm", "tqdm"),
        ("rich", "rich"),
        ("jsonlines", "jsonlines"),
    ]
    results = {}
    for name, imp in packages:
        results[name] = check_package(name, imp)
    return results


def check_device():
    print("\n🖥️  Device info:")
    import torch
    print(f"  PyTorch: {torch.__version__}")
    print(f"  CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"  CUDA device: {torch.cuda.get_device_name(0)}")
    mps = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    print(f"  MPS available: {mps}")
    return {"cuda": torch.cuda.is_available(), "mps": mps}


def check_directories():
    print("\n📁 Directory structure:")
    required_dirs = [
        "configs/models", "configs/experiments",
        "src/moral_strain", "scripts",
        "data/prompts",
        "results", "experiment_logs", "docs", "tests",
    ]
    all_ok = True
    for d in required_dirs:
        path = PROJECT_ROOT / d
        ok = path.exists()
        if not ok:
            all_ok = False
        print(f"  {'✅' if ok else '❌'} {d}")
    return all_ok


def check_configs():
    print("\n⚙️  Configs:")
    configs = list((PROJECT_ROOT / "configs").rglob("*.yaml"))
    for c in sorted(configs):
        print(f"  ✅ {c.relative_to(PROJECT_ROOT)}")
    return len(configs) > 0


def check_moral_strain_package():
    print("\n🧪 Package import:")
    try:
        import moral_strain
        print(f"  ✅ moral_strain {moral_strain.__version__}")
        from moral_strain.utils import set_seed, setup_logger
        print("  ✅ moral_strain.utils imports OK")
        from moral_strain.data.schema import MoralStrainExample
        print("  ✅ moral_strain.data.schema imports OK")
        from moral_strain.gradients.stable_rank import stable_rank
        print("  ✅ moral_strain.gradients.stable_rank imports OK")
        return True
    except Exception as e:
        print(f"  ❌ Import failed: {e}")
        return False


def check_hf_token():
    print("\n🔑 HuggingFace token:")
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if token:
        print(f"  ✅ HF_TOKEN set ({len(token)} chars)")
    else:
        print("  ⚠️  HF_TOKEN not set — gated models (Gemma, Llama) won't load")
    return token is not None


def main():
    print("=" * 60)
    print("Moral Strain Circuits — Setup Check")
    print("=" * 60)
    print(f"Timestamp: {datetime.now(timezone.utc).isoformat()}")
    print(f"Project root: {PROJECT_ROOT}")
    
    results = {}
    results["python"] = check_python_version()
    results["deps"] = check_dependencies()
    results["device"] = check_device()
    results["dirs"] = check_directories()
    results["configs"] = check_configs()
    results["package"] = check_moral_strain_package()
    results["hf_token"] = check_hf_token()
    
    # Save results
    log_dir = PROJECT_ROOT / "experiment_logs"
    log_dir.mkdir(exist_ok=True)
    log_file = log_dir / "setup_check.json"
    with open(log_file, "w") as f:
        json.dump({
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "python_ok": results["python"],
            "dirs_ok": results["dirs"],
            "configs_ok": results["configs"],
            "package_ok": results["package"],
            "hf_token_set": results["hf_token"],
        }, f, indent=2, default=str)
    
    print(f"\n📝 Results saved to {log_file}")
    
    all_ok = results["python"] and results["dirs"] and results["package"]
    if all_ok:
        print("\n✅ Setup check passed! Ready to run experiments.")
    else:
        print("\n❌ Setup check found issues. Fix them before proceeding.")
    
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
