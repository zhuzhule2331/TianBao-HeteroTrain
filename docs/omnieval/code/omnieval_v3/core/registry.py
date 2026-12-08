"""Model registry loading and read-only validation."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

from .recorder import file_sha256


class RegistryError(RuntimeError):
    pass


def load_yaml(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    if not path.is_file():
        raise RegistryError(f"configuration not found: {path}")
    with path.open(encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise RegistryError(f"top-level YAML must be a mapping: {path}")
    return data


def _hash_if_present(path: Path, wanted: str | None) -> dict[str, Any]:
    result: dict[str, Any] = {"present": path.is_file()}
    if path.is_file() and wanted:
        actual = file_sha256(path)
        result.update({"sha256": actual, "expected": wanted, "match": actual == wanted})
    return result


def validate_model(spec: dict[str, Any], hash_shards: bool = False) -> dict[str, Any]:
    """Validate one model entry without loading weights."""
    model_id = spec.get("id", "<missing-id>")
    path = Path(spec.get("path", ""))
    kind = spec.get("kind", "unknown")
    result: dict[str, Any] = {
        "id": model_id,
        "path": str(path),
        "kind": kind,
        "exists": path.is_dir(),
        "checks": {},
        "errors": [],
    }
    if not path.is_dir():
        result["errors"].append("model path does not exist")
        return result

    checks = result["checks"]
    checks["config.json"] = _hash_if_present(path / "config.json", spec.get("config_sha256"))
    index_path = path / "model.safetensors.index.json"
    checks["model.safetensors.index.json"] = _hash_if_present(
        index_path, spec.get("index_sha256")
    )
    checks["tokenizer.json"] = _hash_if_present(path / "tokenizer.json", spec.get("tokenizer_sha256"))
    checks["tokenizer_config.json"] = _hash_if_present(
        path / "tokenizer_config.json", spec.get("tokenizer_config_sha256")
    )

    if kind in {"merged_full_weights", "incomplete_export_no_weights"}:
        if not index_path.is_file():
            result["errors"].append("missing model.safetensors.index.json")
            return result
        weight_map = json.loads(index_path.read_text(encoding="utf-8")).get("weight_map", {})
        shard_names = sorted(set(weight_map.values()))
        shard_results = []
        missing_shards = []
        total_bytes = 0
        expected_missing = kind == "incomplete_export_no_weights"
        for name in shard_names:
            shard = path / name
            entry = {"name": name, "present": shard.is_file(), "bytes": 0}
            if shard.is_file():
                entry["bytes"] = shard.stat().st_size
                total_bytes += entry["bytes"]
                if hash_shards:
                    entry["sha256"] = file_sha256(shard)
            else:
                missing_shards.append(name)
                if not expected_missing:
                    result["errors"].append(f"missing shard {name}")
            shard_results.append(entry)
        checks["shards"] = shard_results
        checks["missing_shards"] = missing_shards
        checks["complete"] = not missing_shards
        checks["expected_incomplete"] = expected_missing
        checks["tensor_count"] = len(weight_map)
        checks["shard_count"] = len(shard_names)
        checks["safetensors_bytes"] = total_bytes
        expected = spec.get("shard_sha256") or {}
        if expected and hash_shards:
            for entry in shard_results:
                if "sha256" in entry:
                    entry["expected_sha256"] = expected.get(entry["name"])
                    entry["sha256_match"] = entry["sha256"] == expected.get(entry["name"])
                    if not entry["sha256_match"]:
                        result["errors"].append(f"shard hash mismatch: {entry['name']}")
        if kind == "merged_full_weights" and not shard_names:
            result["errors"].append("merged model has no safetensors shards")

    elif kind == "lora_adapter":
        checks["adapter_config.json"] = _hash_if_present(
            path / "adapter_config.json", spec.get("adapter_config_sha256")
        )
        checks["adapter_model.safetensors"] = _hash_if_present(
            path / "adapter_model.safetensors", spec.get("adapter_sha256")
        )
        config_path = path / "adapter_config.json"
        if config_path.is_file():
            config = json.loads(config_path.read_text(encoding="utf-8"))
            checks["adapter_config"] = {
                "r": config.get("r"),
                "lora_alpha": config.get("lora_alpha"),
                "target_modules": config.get("target_modules"),
                "base_model_name_or_path": config.get("base_model_name_or_path"),
            }
            checks["base_model_exists"] = Path(
                str(config.get("base_model_name_or_path", ""))
            ).is_dir()
            if not checks["base_model_exists"]:
                result["errors"].append("adapter base model path does not exist")
        else:
            result["errors"].append("missing adapter_config.json")

    elif kind == "train_state":
        entries = list(path.iterdir()) if path.exists() else []
        if not entries:
            result["errors"].append("empty training state path")
        else:
            checks["entries"] = len(entries)

    else:
        if not any(path.iterdir()):
            result["errors"].append("empty or unknown model directory")

    result["ok"] = not result["errors"]
    return result


def validate_registry(path: str | Path, hash_shards: bool = False) -> dict[str, Any]:
    config = load_yaml(path)
    models = config.get("models", {})
    if not isinstance(models, dict):
        raise RegistryError("models must be a mapping")
    results = {key: validate_model(value, hash_shards=hash_shards) for key, value in models.items()}
    order = config.get("model_order", [])
    required_ok = all(results.get(name, {}).get("ok") for name in order) if order else all(
        item.get("ok") for item in results.values()
    )
    return {
        "registry": str(path),
        "protocol": config.get("protocol"),
        "model_order": order,
        "models": results,
        "required_models_ok": required_ok,
        "ok": required_ok,
    }
