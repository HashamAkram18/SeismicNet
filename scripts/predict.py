"""Analyse MiniSEED files with an exported model, without the web server.

Usage:
    python scripts/predict.py --artifact-dir exported_models/seismic_v1 record.mseed
    python scripts/predict.py --artifact-dir exported_models/seismic_v1 record.mseed --plot out.png
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from seismic.inference import SeismicInferenceEngine


def plot(result: dict, path: Path) -> None:
    """Save the analysed window with its picks."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    r, preview = result["results"], result["results"]["waveform_preview"]
    fig, axes = plt.subplots(3, 1, figsize=(11, 6), sharex=True, sharey=True)
    time = preview["start_time_s"] + np.arange(len(preview["Z"])) * preview["sample_interval_s"]
    for ax, component in zip(axes, "ZNE", strict=True):
        ax.plot(time, preview[component], color="#475569", linewidth=0.6)
        ax.set_ylabel(component)
        if r["detection"]["is_seismic"]:
            for phase, color in (("p", "#2563eb"), ("s", "#dc2626")):
                ax.axvline(r["phase_picks"][f"{phase}_arrival_time_s"], color=color, label=phase.upper())
    axes[-1].set_xlabel("Time from start of record (s)")
    title = f"Earthquake probability {r['detection']['confidence']:.1%}"
    if r["detection"]["is_seismic"]:
        axes[0].legend(loc="upper right")
        title += f"  |  Ml {r['magnitude']['ml']:.1f}  |  risk: {r['risk']['level']}"
    axes[0].set_title(title, loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=120)


def main() -> None:
    """CLI entry point. Prints one JSON object per input file."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("files", type=Path, nargs="+")
    parser.add_argument("--artifact-dir", type=Path, required=True)
    parser.add_argument("--p-arrival-sample", type=int, default=None, help="Approximate P sample at 100 Hz, if known")
    parser.add_argument("--stationxml", type=Path, default=None)
    parser.add_argument("--plot", type=Path, default=None, help="Save a plot (single input file only)")
    args = parser.parse_args()
    if args.plot and len(args.files) > 1:
        parser.error("--plot takes a single input file")

    engine = SeismicInferenceEngine(args.artifact_dir)
    stationxml = args.stationxml.read_bytes() if args.stationxml else None
    failed = False
    for path in args.files:
        try:
            waveform, rate, _, warnings = engine.load_from_mseed(path.read_bytes(), stationxml)
            result = engine.predict(waveform, rate, args.p_arrival_sample)
        except (ValueError, OSError) as e:
            print(json.dumps({"file": str(path), "error": str(e)}))
            failed = True
            continue
        if args.plot:
            plot(result, args.plot)
        del result["results"]["waveform_preview"]
        result["warnings"] = warnings + result["warnings"]
        print(json.dumps({"file": str(path), **result}, indent=2))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
