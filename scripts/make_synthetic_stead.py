"""Create a small synthetic dataset in the exact STEAD layout.

Lets anyone run the full train -> evaluate -> export -> predict pipeline without the 85 GB
download, and gives CI an end-to-end test. The physics is deliberately simple (P and S wave
trains, S-P time and amplitude tied to distance and magnitude, coloured noise). Scores on
this data say whether the pipeline works, NOT how the model performs on real earthquakes.

Usage:
    python scripts/make_synthetic_stead.py --output-dir data/synthetic --events 400
"""

from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfilt

FS = 100
N_SAMPLES = 6000


def _bandpassed(rng: np.random.Generator, low: float, high: float, n: int) -> np.ndarray:
    """Unit-variance band-limited Gaussian noise, [3, n]."""
    sos = butter(2, [low, min(high, 45.0)], btype="band", fs=FS, output="sos")
    x = sosfilt(sos, rng.normal(size=(3, n + 500)), axis=-1)[:, 500:]
    return x / x.std(axis=-1, keepdims=True)


def _wave_train(rng: np.random.Generator, onset: int, corner_hz: float, decay_s: float) -> np.ndarray:
    """A wave train that starts sharply at `onset` and decays exponentially."""
    t = (np.arange(N_SAMPLES) - onset) / FS
    envelope = np.where(t >= 0, (1 - np.exp(-np.maximum(t, 0) / 0.05)) * np.exp(-np.maximum(t, 0) / decay_s), 0.0)
    return _bandpassed(rng, max(1.0, corner_hz / 3), corner_hz * 2, N_SAMPLES) * envelope


def make_earthquake(rng: np.random.Generator, magnitude: float, distance_km: float) -> tuple[np.ndarray, int, int]:
    """Return ([3, 6000] counts in E, N, Z order, P sample, S sample)."""
    p = int(rng.integers(400, 1200))
    s = p + int(distance_km / 8.0 * FS)
    corner = float(np.clip(20 * 10 ** (-0.3 * magnitude), 1.5, 20))
    amplitude = 10 ** (magnitude - 1.6 * np.log10(distance_km) + 3.0 + rng.normal(0, 0.15))
    decay = 1.0 + 0.04 * distance_km + 0.5 * magnitude
    p_pol, s_pol = np.array([[0.4], [0.4], [1.0]]), np.array([[1.0], [1.0], [0.5]])
    wave = 0.35 * p_pol * _wave_train(rng, p, corner, decay) + s_pol * _wave_train(rng, s, corner * 0.7, decay * 1.5)
    return amplitude * wave, p, s


def make_dataset(output_dir: Path, n_events: int, seed: int = 0, stations_per_event: int = 3) -> None:
    """Write raw/synthetic.hdf5 and raw/metadata.csv; one third as many noise traces as earthquake ones."""
    rng = np.random.default_rng(seed)
    raw = output_dir / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    rows = []
    stations = [f"S{i:03d}" for i in range(40)]
    with h5py.File(raw / "synthetic.hdf5", "w") as f:

        def add(name: str, wave: np.ndarray, **meta: object) -> None:
            background = _bandpassed(rng, 0.2, rng.uniform(2, 40), N_SAMPLES) * 10 ** rng.uniform(1.0, 2.2)
            data = wave + background + rng.normal(0, 200, size=(3, 1))
            f.create_dataset(f"data/{name}", data=data.T.astype(np.float32))
            rows.append({"network_code": "SY", **meta, "trace_name": name})

        for event in range(n_events):
            magnitude = float(np.clip(rng.exponential(1.4) + 0.8, 0.5, 7.0))
            depth = float(rng.uniform(1, 40))
            for station in rng.choice(stations, stations_per_event, replace=False):
                wave, p, s = make_earthquake(rng, magnitude, float(np.hypot(rng.uniform(5, 150), depth)))
                add(
                    f"{station}.SY_{event:06d}_EV",
                    wave,
                    receiver_code=station,
                    p_arrival_sample=p,
                    s_arrival_sample=s,
                    source_id=f"ev{event:06d}",
                    source_magnitude=round(magnitude, 2),
                    source_depth_km="None" if rng.random() < 0.02 else round(depth, 2),
                    trace_category="earthquake_local",
                )
        for i in range(n_events * stations_per_event // 3):
            wave = np.zeros((3, N_SAMPLES))
            if rng.random() < 0.3:  # cultural spike, so that "any transient" is not enough to detect
                wave += _wave_train(rng, int(rng.integers(500, 5500)), 15.0, 0.15) * 10 ** rng.uniform(2, 4)
            station = str(rng.choice(stations))
            add(f"{station}.SY_{i:06d}_NO", wave, receiver_code=station, trace_category="noise")
    pd.DataFrame(rows).to_csv(raw / "metadata.csv", index=False)
    print(f"Wrote {len(rows)} traces to {raw}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output-dir", type=Path, default=Path("data/synthetic"))
    parser.add_argument("--events", type=int, default=400)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    make_dataset(args.output_dir, args.events, args.seed)
