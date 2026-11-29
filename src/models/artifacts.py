"""Atomic model registry, integrity checks and explicit promotion."""

import hashlib
import json
import os
from pathlib import Path

import joblib
from filelock import FileLock

from src.config import get_settings


def atomic_json(path: Path, value: dict) -> None:
    """Replace metadata atomically so API readers never see half a document."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    os.replace(temporary, path)


def save_bundle(bundle: dict, manifest: dict) -> str:
    """Persist a candidate version; promotion is a separate explicit operation."""
    root = get_settings().artifact_dir
    version = manifest["version"]
    directory = root / "models" / version
    directory.mkdir(parents=True, exist_ok=False)
    path = directory / "bundle.joblib"
    joblib.dump(bundle, path, compress=3)
    manifest["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    atomic_json(directory / "manifest.json", manifest)
    atomic_json(root / "candidate.json", {"version": version})
    return version


def load_bundle(version: str | None = None) -> tuple[dict, dict]:
    """Load only locally generated trusted artifacts; joblib is not a safe upload format."""
    root = get_settings().artifact_dir
    if version is None:
        pointer = root / "active.json"
        if not pointer.exists():
            raise FileNotFoundError("No active model. Train and run 'promote' first.")
        version = json.loads(pointer.read_text(encoding="utf-8"))["version"]
    if (
        not version
        or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_." for c in version)
        or version in {".", ".."}
    ):
        raise ValueError("Invalid model version")
    directory = root / "models" / version
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    path = directory / "bundle.joblib"
    if hashlib.sha256(path.read_bytes()).hexdigest() != manifest["sha256"]:
        raise RuntimeError("Model artifact integrity check failed")
    return joblib.load(path), manifest


def promote(version: str | None = None) -> str:
    """Validate candidate integrity and atomically switch the serving pointer."""
    root = get_settings().artifact_dir
    if version is None:
        version = json.loads((root / "candidate.json").read_text(encoding="utf-8"))["version"]
    load_bundle(version)
    with FileLock(str(root / "promotion.lock")):
        atomic_json(root / "active.json", {"version": version})
    return version
