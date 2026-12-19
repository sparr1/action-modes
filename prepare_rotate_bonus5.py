"""Write a bonus-5 RotateMove experiment using an existing trial's saved settings."""
import argparse
import json
from pathlib import Path

from init import latest_run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, help="Source run (default: latest HumanoidRotateMove in logs/)")
    parser.add_argument("--trial", default="LocomotionSAC_0", help="Source trial inside the run")
    parser.add_argument("--steps", type=int, default=5_000_000, help="Fresh run's total interaction budget")
    parser.add_argument("--out", type=Path, default=Path("configs/experiments/HumanoidRotateMoveBonus5.json"))
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    try:
        run_dir = args.run_dir or latest_run(Path("logs"), "HumanoidRotateMove")
        experiment = json.loads((run_dir / "settings.json").read_text())
        saved = json.loads((run_dir / args.trial / "alg_settings.json").read_text())
        algorithm = saved.pop("name")
        tasks = [w["wrapper_params"] for w in saved["env_wrappers"]
                 if w.get("wrapper_params", {}).get("task") == "domains.Maze:RotateMove"]
        if len(tasks) != 1 or saved.get("alg") != "baselines/SAC":
            parser.error("Select a saved SAC RotateMove trial")
        params = tasks[0]["task_params"]
        params["survival_bonus"] = 5.0
        saved["total_steps"] = args.steps
        experiment.update(configs=[algorithm], overrides_alg=saved)
        with args.out.open("x") as out:
            out.write(json.dumps(experiment, indent=2) + "\n")
    except (OSError, KeyError, ValueError) as exc:
        parser.error(str(exc))
    print(f"Copied settings from {run_dir / args.trial}")
    print(f"Wrote {args.out} with {args.steps:,} steps and task parameters {json.dumps(params)}")


if __name__ == "__main__":
    main()
