"""
Logging utilities for experiment tracking.

Provides structured logging with both console (rich) and file output.
Every experiment run gets a unique log file and appends to the master log.
"""

import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from rich.console import Console
from rich.logging import RichHandler

# Module-level console for rich output
console = Console()


def setup_logger(
    name: str,
    log_dir: Optional[Path] = None,
    level: int = logging.INFO,
    log_to_file: bool = True,
) -> logging.Logger:
    """Create a configured logger with rich console + file handlers.
    
    Args:
        name: Logger name (typically experiment name).
        log_dir: Directory for log files. If None, logs only to console.
        level: Logging level.
        log_to_file: Whether to also write to a file.
        
    Returns:
        Configured logger instance.
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.handlers.clear()
    
    # Rich console handler
    console_handler = RichHandler(
        console=console,
        show_time=True,
        show_path=False,
        markup=True,
    )
    console_handler.setLevel(level)
    logger.addHandler(console_handler)
    
    # File handler
    if log_to_file and log_dir is not None:
        log_dir = Path(log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        log_file = log_dir / f"{name}_{timestamp}.log"
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setLevel(level)
        file_formatter = logging.Formatter(
            "%(asctime)s | %(name)s | %(levelname)s | %(message)s"
        )
        file_handler.setFormatter(file_formatter)
        logger.addHandler(file_handler)
        logger.info(f"Log file: {log_file}")
    
    return logger


def log_to_jsonl(filepath: Path, record: dict[str, Any]) -> None:
    """Append a JSON record to a JSONL file.
    
    Args:
        filepath: Path to the JSONL file.
        record: Dictionary to serialize as JSON.
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, default=str, ensure_ascii=False) + "\n")


def log_to_json(filepath: Path, data: Any) -> None:
    """Write data to a JSON file (overwrites).
    
    Args:
        filepath: Path to the JSON file.
        data: Data to serialize.
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=str, ensure_ascii=False)


def log_failure(
    failure_log: Path,
    experiment: str,
    error: Exception,
    context: Optional[dict] = None,
) -> None:
    """Log a failure with traceback to the failures file.
    
    Args:
        failure_log: Path to failures JSONL file.
        experiment: Experiment name.
        error: Exception that occurred.
        context: Additional context dict.
    """
    import traceback
    
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "experiment": experiment,
        "error_type": type(error).__name__,
        "error_message": str(error),
        "traceback": traceback.format_exc(),
        "context": context or {},
    }
    log_to_jsonl(failure_log, record)
