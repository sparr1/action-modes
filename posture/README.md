# Humanoid posture training

Use your existing `modes` environment with Gymnasium MuJoCo (`Humanoid-v4`), Stable-Baselines3, PyTorch and NumPy. Extract the archive into a directory of its own. Run the commands below from that directory. Keep the Python modules together when opening checkpoints.

## StandP in isolation

```bash
python -m unittest -v test_postures
python train_postures.py stand --steps 250000 --out runs/standp
python train_postures.py stand --evaluate runs/standp/model.zip --render --episodes 1
```

The unit tests check planted standing, airborne and spinning poses, hands and knees, and reward and replay handling across switches. They run without training. StandP rewards torso height up to 1.27 m, upright torso orientation, a foot near the floor, low COM speed and low root angular speed. It gives partial credit while rising. Its reward lies in [0, 1], so the highest possible 200-step return is 200.

StandP training uses 200-step episodes. Each reset chooses the usual near-standing spawn with probability 0.75. Otherwise the simulator advances from spawn for 150 zero-control steps before the episode starts. Evaluation reports upright starts and fallen starts separately so that balancing at spawn and recovering from a fall are distinguishable. The step budget shown is adjustable. Inspect a saved checkpoint before choosing the budget for joint training.

## Shared StandP and CrawlP policy

```bash
python train_postures.py joint --start-from runs/standp/model.zip --steps 2000000 --out runs/postures_joint
python train_postures.py joint --evaluate runs/postures_joint/model.zip --render --episodes 1
```

The shared SAC actor and both critics receive the 378 native Humanoid-v4 observations (root x/y included) and a two-entry one-hot task code. A fixed `asinh` transform compresses large force channels. Both postures use the same 17 actuators. `--start-from` loads model and optimizer state from a compatible checkpoint produced by this trainer and initializes a fresh replay buffer. Omit it to train jointly from scratch. Use a fresh output directory for each run.

A joint episode begins near standing. It consists of five 200-step blocks by default. Each block, including the first, draws a posture independently and uniformly with replacement. The four ordered pairs are equiprobable at each handoff. Physics continues at the boundary. The last action of a block earns its active posture's reward on the state it reaches. The next action sees the newly sampled task. For the SAC target, replay pairs the actual next physical state with the previous task, so that each critic learns the return for continuing that skill. The block schedule controls experience collection. The threshold is an evaluation criterion and does not trigger a switch.

## Inspecting results

Each training run writes `episodes.monitor.csv` with per-episode return and length, periodic `postures_N_steps.zip` checkpoints (default every 50,000 aggregate environment steps), final `model.zip`, `run.json` and `evaluation.json`. Use `--evaluate` with any of its checkpoints. Training defaults to eight environments and one gradient update per vector step. `--envs`, `--updates`, `--steps`, `--checkpoint-every` and `--device` are configurable. `--help` lists all options.

Joint evaluation runs two blocks for each ordered pair, including self-transitions, using matched seeds and deterministic actions. By default, success requires 20 consecutive rewards of at least 0.90. For CrawlP → StandP, `qualified_sources` counts trials holding crawl at the handoff. `acquired_from_qualified` counts how many of those trials established standing. `held_from_qualified` counts how many held it at the end. An empty denominator means that this evaluation did not measure get-up success from established crawling. `mean_return` and `mean_score` describe the destination block. Both threshold and dwell are configurable.

## Using StandP with the existing Subtask runner

The standalone trainer works immediately after extraction. To also use `domains.Maze:StandP` in your `action_modes` configs, apply `standp-maze.patch` from the project root and put the bundled `humanoid_plane_task_info.py` in `domains/`. In `HumanoidPlane.get_task_info`, return `humanoid_plane_task_info(self, incl_xy)` as in the earlier crawl setup. The patch adds StandP and routes the existing CrawlPosture through the same scoring function used here. `target_height` is an optional StandP parameter in metres. In your configs the target is fixed for the posture run.

From `action_modes`, if you extracted the bundle in its `humanoid_postures` subdirectory, the commands are

```bash
git apply --check humanoid_postures/standp-maze.patch
git apply humanoid_postures/standp-maze.patch
cp humanoid_postures/humanoid_plane_task_info.py domains/humanoid_plane_task_info.py
```

If your local Maze.py has diverged, use the patch as a reference for the StandP and CrawlPosture changes. Preserve any local extensions to your geometry helper when bringing over its new measurements.

