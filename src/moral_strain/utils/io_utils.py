"""
I/O utilities for config loading, path management, and data serialization.
"""

import json
from pathlib import Path
from typing import Any, Optional

import yaml


def load_yaml(path: str | Path) -> dict:
    """Load a YAML config file.
    
    Args:
        path: Path to YAML file.
        
    Returns:
        Parsed config dictionary.
        
    Raises:
        FileNotFoundError: If config file doesn't exist.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_jsonl(path: str | Path) -> list[dict]:
    """Load all records from a JSONL file.
    
    Args:
        path: Path to JSONL file.
        
    Returns:
        List of parsed dictionaries.
    """
    path = Path(path)
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def save_jsonl(path: str | Path, records: list[dict]) -> None:
    """Write records to a JSONL file (overwrites).
    
    Args:
        path: Output path.
        records: List of dicts to serialize.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, default=str, ensure_ascii=False) + "\n")


def load_json(path: str | Path) -> Any:
    """Load a JSON file.
    
    Args:
        path: Path to JSON file.
        
    Returns:
        Parsed data.
    """
    path = Path(path)
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: str | Path, data: Any) -> None:
    """Save data to a JSON file.
    
    Args:
        path: Output path.
        data: Data to serialize.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=str, ensure_ascii=False)


def ensure_dir(path: str | Path) -> Path:
    """Create directory if it doesn't exist.
    
    Args:
        path: Directory path.
        
    Returns:
        Path object.
    """
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_output_dir(
    base_dir: str | Path,
    model_name: str,
    experiment_name: str,
) -> Path:
    """Construct the standard output directory path.
    
    Args:
        base_dir: Base results directory.
        model_name: Model identifier.
        experiment_name: Experiment identifier.
        
    Returns:
        Path like results/<model_name>/<experiment_name>/
    """
    path = Path(base_dir) / model_name / experiment_name
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_model_name_from_config(model_config: dict) -> str:
    """Extract the model name from a model config dict.
    
    Args:
        model_config: Parsed model config.
        
    Returns:
        Model name string.
    """
    return model_config.get("model", {}).get("name", "unknown_model")
