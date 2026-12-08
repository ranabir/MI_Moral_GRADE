"""
Experiment tracker — records metadata for every run.

Appends to experiment_logs/master_log.jsonl and updates run_index.md.
Captures: command, timestamp, git commit, model, config, seed, device, runtime,
output paths, and failure trace if applicable.
"""

import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import torch


def get_git_commit() -> Optional[str]:
    """Get current git commit hash, or None if not in a git repo."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if result.returncode == 0:
            return result.stdout.strip()
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass
    return None


def get_device_info() -> dict:
    """Collect device and platform information."""
    info = {
        "platform": platform.platform(),
        "python_version": sys.version,
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "mps_available": hasattr(torch.backends, "mps") and torch.backends.mps.is_available(),
    }
    if torch.cuda.is_available():
        info["cuda_device"] = torch.cuda.get_device_name(0)
        info["cuda_memory_gb"] = round(
            torch.cuda.get_device_properties(0).total_mem / 1e9, 2
        )
    return info


class ExperimentTracker:
    """Tracks experiment runs with structured metadata logging.
    
    Usage:
        tracker = ExperimentTracker(
            experiment_name="03_gradient_strain",
            log_dir=Path("experiment_logs"),
        )
        tracker.start(
            command=" ".join(sys.argv),
            model_name="qwen2_5_1_5b_instruct",
            config_path="configs/experiments/03_gradient_strain.yaml",
            seed=42,
        )
        # ... do experiment ...
        tracker.finish(
            output_paths=["results/qwen2_5_1_5b_instruct/gradient_strain/"],
            metrics={"mean_strain": 0.42},
        )
    """
    
    def __init__(
        self,
        experiment_name: str,
        log_dir: str | Path = "experiment_logs",
    ):
        self.experiment_name = experiment_name
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.master_log = self.log_dir / "master_log.jsonl"
        self.run_index = self.log_dir / "run_index.md"
        self.failures_log = self.log_dir / "failures.md"
        
        self._start_time: Optional[float] = None
        self._record: dict[str, Any] = {}
    
    def start(
        self,
        command: str,
        model_name: str = "",
        config_path: str = "",
        dataset_version: str = "v1",
        seed: int = 42,
        extra: Optional[dict] = None,
    ) -> None:
        """Record experiment start metadata.
        
        Args:
            command: CLI command string used to launch the experiment.
            model_name: Model identifier.
            config_path: Path to experiment config.
            dataset_version: Dataset version string.
            seed: Random seed used.
            extra: Additional metadata.
        """
        self._start_time = time.time()
        self._record = {
            "experiment_name": self.experiment_name,
            "command": command,
            "timestamp_start": datetime.now(timezone.utc).isoformat(),
            "git_commit": get_git_commit(),
            "model_name": model_name,
            "config_path": str(config_path),
            "dataset_version": dataset_version,
            "seed": seed,
            "device_info": get_device_info(),
            "status": "running",
            "extra": extra or {},
        }
    
    def finish(
        self,
        output_paths: Optional[list[str]] = None,
        metrics: Optional[dict] = None,
        notes: str = "",
    ) -> dict:
        """Record experiment completion and write to logs.
        
        Args:
            output_paths: List of output file/directory paths.
            metrics: Summary metrics dict.
            notes: Free-text notes.
            
        Returns:
            Complete run record.
        """
        runtime = time.time() - self._start_time if self._start_time else 0
        self._record.update({
            "timestamp_end": datetime.now(timezone.utc).isoformat(),
            "runtime_seconds": round(runtime, 2),
            "status": "completed",
            "output_paths": output_paths or [],
            "metrics": metrics or {},
            "notes": notes,
        })
        self._write_master_log()
        self._update_run_index()
        return self._record
    
    def fail(self, error: Exception, context: Optional[dict] = None) -> dict:
        """Record experiment failure and write to logs.
        
        Args:
            error: Exception that caused the failure.
            context: Additional context about the failure.
            
        Returns:
            Complete run record with failure info.
        """
        import traceback
        
        runtime = time.time() - self._start_time if self._start_time else 0
        self._record.update({
            "timestamp_end": datetime.now(timezone.utc).isoformat(),
            "runtime_seconds": round(runtime, 2),
            "status": "failed",
            "error_type": type(error).__name__,
            "error_message": str(error),
            "traceback": traceback.format_exc(),
            "failure_context": context or {},
        })
        self._write_master_log()
        self._update_run_index()
        self._update_failures_log(error)
        return self._record
    
    def _write_master_log(self) -> None:
        """Append record to master JSONL log."""
        with open(self.master_log, "a", encoding="utf-8") as f:
            f.write(json.dumps(self._record, default=str) + "\n")
    
    def _update_run_index(self) -> None:
        """Update the human-readable run index markdown."""
        status = self._record.get("status", "unknown")
        emoji = "✅" if status == "completed" else "❌"
        timestamp = self._record.get("timestamp_start", "")
        runtime = self._record.get("runtime_seconds", 0)
        model = self._record.get("model_name", "")
        
        entry = (
            f"| {emoji} | {self.experiment_name} | {model} | "
            f"{timestamp} | {runtime:.1f}s | {status} |\n"
        )
        
        # Create header if file doesn't exist
        if not self.run_index.exists():
            header = (
                "# Run Index\n\n"
                "| Status | Experiment | Model | Timestamp | Runtime | Result |\n"
                "|--------|-----------|-------|-----------|---------|--------|\n"
            )
            with open(self.run_index, "w", encoding="utf-8") as f:
                f.write(header)
        
        with open(self.run_index, "a", encoding="utf-8") as f:
            f.write(entry)
    
    def _update_failures_log(self, error: Exception) -> None:
        """Append failure details to failures markdown."""
        timestamp = self._record.get("timestamp_start", "")
        tb = self._record.get("traceback", "")
        
        entry = (
            f"\n## {self.experiment_name} — {timestamp}\n\n"
            f"**Error:** {type(error).__name__}: {error}\n\n"
            f"**Model:** {self._record.get('model_name', 'N/A')}\n\n"
            f"```\n{tb}\n```\n\n---\n"
        )
        
        if not self.failures_log.exists():
            with open(self.failures_log, "w", encoding="utf-8") as f:
                f.write("# Failure Log\n\n")
        
        with open(self.failures_log, "a", encoding="utf-8") as f:
            f.write(entry)
