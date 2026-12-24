"""Process-wide access to the inference engine.

The engine lives in seismic/inference.py so that the API and the command line share it.
"""

from __future__ import annotations

import threading

from seismic.inference import SeismicInferenceEngine

__all__ = ["SeismicInferenceEngine", "get_engine", "reset_engine"]

_engine: SeismicInferenceEngine | None = None
_lock = threading.Lock()


def get_engine(artifact_dir: str) -> SeismicInferenceEngine:
    """Return the singleton engine, loading it on first use. Thread-safe."""
    global _engine
    if _engine is None:
        with _lock:
            if _engine is None:
                _engine = SeismicInferenceEngine(artifact_dir)
    return _engine


def reset_engine() -> None:
    """Reset the singleton (for testing only)."""
    global _engine
    with _lock:
        _engine = None
