"""Execute or resume the synthetic benchmark."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.experiments import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("smoke", "standard", "extended"), default="standard")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--force", action="store_true")
    options = parser.parse_args()
    output = options.output or ROOT / "outputs" / options.profile
    summary = run(options.profile, output, seed=options.seed, force=options.force)
    counts = {key: value for key, value in summary.items() if key != "output_files"}
    counts["output_file_count"] = len(summary["output_files"])
    print(json.dumps(counts, indent=2, default=str))


if __name__ == "__main__":
    main()
