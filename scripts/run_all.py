"""Run the research pipeline from any working directory."""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
STAGES = ("audit", "data", "baseline", "contribution", "ablation", "robustness",
          "external-benchmark", "zenodo", "visuals", "animations", "dashboard", "notebooks",
          "report", "presentation", "test", "verify", "all")


def run_command(log_dir, name, *args):
    log_dir.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, *args]
    start = time.perf_counter()
    log = log_dir / f"{name}.log"
    sequence = 2
    while log.exists():
        log = log_dir / f"{name}-{sequence}.log"
        sequence += 1
    with log.open("w", encoding="utf-8") as handle:
        result = subprocess.run(command, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT)
    record = {"command": command, "exit_code": result.returncode,
              "seconds": round(time.perf_counter() - start, 3), "log": str(log)}
    with (log_dir / "commands.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")
    print(f"{name}: exit {result.returncode}, {record['seconds']} s, {log}", flush=True)
    result.check_returncode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("smoke", "standard", "extended"), default="standard")
    parser.add_argument("--stage", choices=STAGES, default="all")
    parser.add_argument("--output", type=Path, help="Experiment output directory")
    parser.add_argument("--delivery", type=Path)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--force", action="store_true")
    options = parser.parse_args()
    default_output = ROOT / "outputs" / options.profile
    if options.seed is not None:
        default_output = default_output.with_name(f"{options.profile}-seed-{options.seed}")
    output = (options.output or default_output).resolve()
    official = options.profile == "standard" and options.seed is None and output == ROOT / "outputs/standard"
    delivery = (options.delivery or (ROOT / "delivery" if official else output / "delivery")).resolve()
    logs = output / "commands"
    stage = options.stage
    if stage in ("audit", "all"):
        run_command(logs, "audit", "-m", "src.audit_verifier")
    if stage in ("data", "baseline", "contribution", "ablation", "robustness", "all"):
        args = ["scripts/run_experiments.py", "--profile", options.profile, "--output", str(output)]
        if options.seed is not None:
            args.extend(["--seed", str(options.seed)])
        if options.force:
            args.append("--force")
        run_command(logs, "experiments", *args)
    if stage in ("all", "external-benchmark") and (options.profile != "smoke" or stage != "all"):
        run_command(logs, "external", "scripts/run_external_benchmark.py")
    if stage in ("zenodo", "all"):
        args = ["scripts/run_zenodo_benchmark.py", "--profile", options.profile, "--output", str(output)]
        if options.seed is not None:
            args.extend(["--seed", str(options.seed)])
        if options.force:
            args.append("--force")
        run_command(logs, "zenodo", *args)
    if stage in ("visuals", "animations", "dashboard", "notebooks", "report", "presentation", "all"):
        run_command(logs, "artifacts", "scripts/build_artifacts.py", "--input", str(output),
                    "--delivery", str(delivery), "--profile", options.profile, "--stage", stage)
    if stage in ("all", "test"):
        run_command(logs, "tests", "-m", "unittest", "discover", "-s", "tests", "-v")
    if stage in ("verify", "all"):
        run_command(logs, "verify", "scripts/verify_artifacts.py", "--input", str(output),
                    "--delivery", str(delivery))


if __name__ == "__main__":
    main()
