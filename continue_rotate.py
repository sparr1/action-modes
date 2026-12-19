"""Extend a launcher RotateMove SAC trial. Run from the action_modes project root."""
import argparse
import json
import random
from datetime import datetime
from pathlib import Path
from zipfile import BadZipFile, ZipFile

from init import latest_checkpoint, latest_run


def read_json(path):
    return json.loads(path.read_text())


def write_new_json(path, data):
    with path.open("x") as stream:
        json.dump(data, stream, indent=2)
        stream.write("\n")


def source_settings(run, trial):
    experiment = read_json(run / "settings.json")
    settings = read_json(run / trial / "alg_settings.json")
    tasks = [w["wrapper_params"]["task_params"] for w in settings["env_wrappers"]
             if w.get("wrapper_params", {}).get("task") == "domains.Maze:RotateMove"]
    if settings["alg"] != "baselines/SAC" or settings.get("blocks") or len(tasks) != 1:
        raise ValueError(f"{run / trial} must be an isolated RotateMove SAC trial")
    return experiment, settings, tasks[0]


def prepare(args):
    run = args.run_dir or latest_run(Path("logs"), "HumanoidRotateMoveBonus5")
    run = run.resolve()
    experiment, settings, task = source_settings(run, args.trial)
    checkpoint = latest_checkpoint(run, args.trial)
    with ZipFile(checkpoint) as archive:
        source_step = json.loads(archive.read("data"))["num_timesteps"]
    if (source_step, task["min_command"], task["max_command"], task["survival_bonus"]) != (5_000_000, -2, 2, 5):
        raise ValueError(f"Selected {checkpoint} at {source_step:,} with {task}. "
                         "Select the finished bonus-5, [-2, 2] run using --run-dir.")
    plan = {
        "source_run": str(run), "source_trial": args.trial, "checkpoint": checkpoint.name,
        "source_timesteps": source_step, "target_total_timesteps": 10_000_000,
        "checkpoint_every": experiment["checkpoint_every"],
        "replay_refill": {"actions": "stochastic_checkpoint_policy",
                          "transitions_before_updates": settings["alg_params"]["learning_starts"]},
    }
    write_new_json(args.out, plan)
    print(f"Wrote {args.out}\n{json.dumps(plan, indent=2)}")
    print(f"Inherited environment: {experiment['env_params']}\nRotateMove: {task}")


def train(plan_path, check_only=False):
    import numpy as np
    from log import TrainingLogger
    from main import build_domain
    from RL.baselines import TrajectoryLoggerCallback
    from stable_baselines3 import SAC
    from stable_baselines3.common.callbacks import CheckpointCallback

    plan = read_json(plan_path)
    run, trial = Path(plan["source_run"]), plan["source_trial"]
    experiment, settings, task = source_settings(run, trial)
    checkpoint = run / "models" / plan["checkpoint"]
    target, frequency = plan["target_total_timesteps"], plan["checkpoint_every"]
    refill = plan["replay_refill"]["transitions_before_updates"]
    if plan["replay_refill"]["actions"] != "stochastic_checkpoint_policy":
        raise ValueError("This continuation supports stochastic_checkpoint_policy for replay refill")
    if any(type(value) is not int or value < 1 for value in (target, frequency, refill)):
        raise ValueError("target_total_timesteps, checkpoint_every and transitions_before_updates must be positive integers")

    class ContinuingSAC(SAC):
        def train(self, gradient_steps, batch_size=64):
            # num_timesteps is cumulative. Replay size counts fresh interactions.
            if self.replay_buffer.size() >= refill:
                super().train(gradient_steps=gradient_steps, batch_size=batch_size)

    random.seed(settings["seed"])
    np.random.seed(settings["seed"])
    env = build_domain(settings, experiment["env_params"])
    try:
        model = ContinuingSAC.load(checkpoint, env=env, force_reset=True,
                                   device=settings["alg_params"].get("device", "auto"))
        start = model.num_timesteps
        additional = target - start
        if start != plan["source_timesteps"] or additional <= 0:
            raise ValueError(f"Loaded step {start:,}; check source_timesteps and target_total_timesteps")
        if model.n_envs != 1 or start < model.learning_starts:
            raise ValueError("Expected a single environment and a checkpoint past SAC's initial random exploration")
        if refill > model.buffer_size or refill >= additional:
            raise ValueError("Refill must fit in replay and leave time for training")
        print(f"Checkpoint: {checkpoint}\n{start:,} + {additional:,} = {target:,} total steps")
        print(f"Refill: {refill:,} policy transitions in fresh replay. Checkpoints every {frequency:,}.")
        print(f"Environment: {experiment['env_params']}\nRotateMove: {task}")
        if check_only:
            return

        output = run.parent / f"{plan_path.stem}_{datetime.now():%Y-%m-%d_%H-%M-%S}"
        output.mkdir(exist_ok=False)
        models = output / "models"
        models.mkdir()
        trial_dir = output / trial
        trial_dir.mkdir()
        saved = dict(settings, total_steps=target)
        write_new_json(output / "settings.json", dict(experiment, overrides_alg=saved,
                       checkpoint_every=frequency, trials=1, save_trials="all", continuation=plan))
        write_new_json(trial_dir / "alg_settings.json", saved)
        logger = TrainingLogger(log_info=experiment.get("log_info", True),
                                log_type=experiment.get("log_type", "detailed"))
        logger.set_log_dir(str(trial_dir))
        prefix = f"model:{trial}"
        callbacks = [TrajectoryLoggerCallback(logger),
                     CheckpointCallback(save_freq=frequency, save_path=str(models), name_prefix=prefix)]
        print(f"Writing continuation to {output}", flush=True)
        model.learn(total_timesteps=additional, reset_num_timesteps=False, callback=callbacks)
        model.save(models / prefix)
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    make = commands.add_parser("prepare", help="Write a continuation plan; no training")
    make.add_argument("--run-dir", type=Path, help="Source run (defaults to latest HumanoidRotateMoveBonus5)")
    make.add_argument("--trial", default="LocomotionSAC_0")
    make.add_argument("--out", type=Path, default=Path("configs/experiments/HumanoidRotateMoveTo10M.json"))
    launch = commands.add_parser("train", help="Load the checkpoint and execute the plan")
    launch.add_argument("plan", type=Path)
    launch.add_argument("--check-only", action="store_true", help="Verify checkpoint and environment without training")
    args = parser.parse_args()
    try:
        if args.action == "prepare":
            prepare(args)
        else:
            train(args.plan, args.check_only)
    except (OSError, BadZipFile, ValueError, KeyError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
