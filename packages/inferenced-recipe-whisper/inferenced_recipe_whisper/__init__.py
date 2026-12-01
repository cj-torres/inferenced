"""Trusted whisper recipe stages for inferenced."""
from pathlib import Path


def fixture_directory(override=None):
    """Locate the fixtures installed with this worker, or use an explicit directory."""
    return Path(override) if override is not None else Path(__file__).parent / 'fixtures'
