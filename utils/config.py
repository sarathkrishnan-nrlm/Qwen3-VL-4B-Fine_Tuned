"""Loads configs/config.yaml, with optional environment-variable overrides.

Same pattern as bedrock_finetuning/utils/config.py -- kept separate
(not cross-imported) so this folder stays fully standalone.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"

_ENV_OVERRIDES: dict[str, tuple[str, ...]] = {
    "AWS_REGION": ("aws", "region"),
    "AWS_PROFILE": ("aws", "profile"),
    "SAGEMAKER_S3_BUCKET": ("s3", "bucket"),
    "SAGEMAKER_S3_PREFIX": ("s3", "prefix"),
    "SAGEMAKER_EXECUTION_ROLE_ARN": ("sagemaker", "execution_role_arn"),
    "BEDROCK_IMPORT_ROLE_ARN": ("bedrock_import", "role_arn"),
}


def _set_nested(config: dict[str, Any], keys: tuple[str, ...], value: Any) -> None:
    node = config
    for key in keys[:-1]:
        node = node.setdefault(key, {})
    node[keys[-1]] = value


def load_config(config_path: Path | str = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as f:
        config: dict[str, Any] = yaml.safe_load(f) or {}
    for env_var, keys in _ENV_OVERRIDES.items():
        value = os.getenv(env_var)
        if value:
            _set_nested(config, keys, value)
    return config


def s3_uri(bucket: str, *parts: str) -> str:
    key = "/".join(p.strip("/") for p in parts if p)
    return f"s3://{bucket}/{key}" if key else f"s3://{bucket}"


def resolve_path(relative_path: str) -> Path:
    """Resolve a path from config.yaml, relative to the project root (sagemaker_finetuning/), to an absolute Path."""
    return (PROJECT_ROOT / relative_path).resolve()
