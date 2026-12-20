"""Regression checks for cross-platform freeze verification."""
import hashlib
import pytest
from src.config import config_fingerprint, verify_frozen_marker


def test_legacy_windows_freeze_survives_linux_checkout(tmp_path):
    config = tmp_path / "final.yaml"
    marker = tmp_path / ".test_opened"
    raw = b"pipeline: C\r\nstatus: frozen\r\n"
    marker.write_text(hashlib.sha256(raw).hexdigest())
    config.write_bytes(raw.replace(b"\r\n", b"\n"))
    assert verify_frozen_marker(config, marker) == config_fingerprint(config)
    config.write_bytes(b"pipeline: B\nstatus: frozen\n")
    with pytest.raises(ValueError, match="different config"):
        verify_frozen_marker(config, marker)


def test_freeze_requires_marker(tmp_path):
    config = tmp_path / "final.yaml"
    config.write_text("pipeline: C\n")
    with pytest.raises(FileNotFoundError):
        verify_frozen_marker(config, tmp_path / ".test_opened")
