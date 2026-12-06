"""Run or review the isolated feature pilot without executing a notebook."""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.feature_pilot import (  # noqa: E402
    PilotConfig, display_summary, export_figures, load_pilot, run_pilot,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="Enable real PCA/classical fitting.")
    parser.add_argument("--download", action="store_true", help="Explicitly allow MNIST download.")
    parser.add_argument("--force", action="store_true", help="Create a separate fresh attempt.")
    parser.add_argument("--source-archive", type=Path)
    args = parser.parse_args()
    if (args.force or args.download) and not args.run:
        parser.error("--force and --download require --run")
    config = PilotConfig()
    if args.run:
        result = run_pilot(config, root=ROOT, download=args.download,
                           force=args.force, source_archive=args.source_archive)
    else:
        result = load_pilot(root=ROOT, config=config)
    print(display_summary(result).round(4).to_string(index=False), flush=True)
    print("Selection:", result["selection"], flush=True)
    print("Saved study:", result["directory"], flush=True)
    print("Figures:", export_figures(result), flush=True)


if __name__ == "__main__":
    main()
