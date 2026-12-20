"""Validated, centralized pipeline configuration."""

from pathlib import Path
import hashlib
import json
import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"
NAMES = ("baseline_trivial", "baseline_simple", "A", "B", "C")


def read_config(source):
    """Read a mapping, YAML/JSON file, or inline JSON object."""
    if source is None:
        return {}
    if isinstance(source, dict):
        return dict(source)
    if str(source).lstrip().startswith("{"):
        data = json.loads(source)
    else:
        data = yaml.safe_load(Path(source).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Configuration must be a mapping")
    return data


def pipeline_config(name, overrides=None):
    """Merge per-pipeline defaults and validate recognized parameters."""
    if name not in NAMES:
        raise ValueError(f"Unknown pipeline: {name}")
    if name.startswith("baseline"):
        return {}
    cfg = read_config(CONFIGS / f"{name}.yaml")
    changes = read_config(overrides)
    changes = changes.get("parameters", changes)
    unknown = changes.keys() - cfg.keys()
    if unknown:
        raise ValueError(f"Unknown parameters: {sorted(unknown)}")
    cfg.update(changes)
    for key in ("med_k", "close_size", "bh_size", "block"):
        if key in cfg and (
            not isinstance(cfg[key], int) or cfg[key] <= 0 or cfg[key] % 2 == 0
        ):
            raise ValueError(f"{key} must be a positive odd integer")
    if "block" in cfg and cfg["block"] < 3:
        raise ValueError("block must be >= 3")
    if cfg.get("min_area", 0) < 0 or cfg.get("cutoff", 1) <= 0:
        raise ValueError("Invalid area or frequency cutoff")
    if cfg.get("smoothing", "median") not in {
        "none",
        "mean",
        "gaussian",
        "median",
        "frequency",
    }:
        raise ValueError("Unsupported smoothing method")
    return cfg


def final_config(source=None, require_frozen=False):
    """Load selected pipeline; reject provisional configs during held-out evaluation."""
    data = read_config(source or CONFIGS / "final.yaml")
    if "pipeline" not in data or "parameters" not in data:
        raise ValueError("Final config requires pipeline and parameters fields")
    if require_frozen and data.get("status") != "frozen":
        raise ValueError("Final config is provisional; run development experiments first")
    name = data["pipeline"]
    return name, pipeline_config(name, data["parameters"])


def config_fingerprint(path):
    """Fingerprint the exact configuration text with normalized LF line endings."""
    raw = Path(path).read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(raw).hexdigest()


def verify_frozen_marker(config_path, marker_path):
    """Accept legacy Windows/Unix line endings, but no configuration edits."""
    path, marker = Path(config_path), Path(marker_path)
    if not marker.is_file():
        raise FileNotFoundError(f"Missing held-out freeze marker: {marker}")
    raw = path.read_bytes()
    lf = raw.replace(b"\r\n", b"\n")
    hashes = {hashlib.sha256(b).hexdigest() for b in (raw, lf, lf.replace(b"\n", b"\r\n"))}
    if marker.read_text(encoding="utf-8").strip() not in hashes:
        raise ValueError("Test was opened with a different config. Do not retune on test.")
    return config_fingerprint(path)
