# Humanoid WalkForward and Rotate

Each experiment trains a separate command-conditioned SAC policy on Humanoid-v4. A rollout begins near upright, with pelvic yaw uniform over a full revolution. One command applies for all 1,000 actions in WalkForward and Rotate, or 400 in RotateMove. Falls leave time to recover. The default budget is 2.5 million steps per experiment, with checkpoints every 250,000.

| Mode | Command per episode | Motion the policy should produce |
| --- | --- | --- |
| WalkForward | Uniform forward speed, 0.5–1.5 m/s | Travel along the current horizontal pelvic +x axis, with little sideways drift or sustained turning |
| Rotate | Uniform signed yaw rate, −1.5 to +1.5 rad/s | Turn about gravity near the initial whole-body COM. Positive yaw is counterclockwise viewed from above |

Rotate and RotateMove sample one command uniformly between the literal `min_command` and `max_command` at reset and pass it to the policy in `desired_goal`. For both turn directions through zero, use `[-1.5, 1.5]`. The interval `[0.5, 1.5]` commands only counterclockwise turns. Equal bounds fix the command, including `[0, 0]` for a stop. The viewer tests the endpoints and their midpoint by default.

## Step reward

Let $h$ be torso height above the floor and $z$ the torso's up-axis component along world vertical. The posture factor is $P=\mathrm{clip}(h/1.20,0,1)[0.30+0.70((1+z)/2)^2]$. Both modes receive $P(0.15+0.85TD)$, where $T$ measures command tracking and $D$ measures direction or pivot drift. An upright stationary agent earns about 0.24 per action at the default commands. Steady, accurate motion can approach 1.

The rates come from differences of consecutive whole-body COM positions and projected pelvis headings over the simulator's control interval. The displacement is resolved along the midpoint heading and its leftward perpendicular. The shortest signed change in heading handles the crossing at ±π. Exponential filtering with a 0.25 s time constant smooths ordinary footfall sway. If the horizontal projection of pelvic +x has length below 0.25, motion credit pauses and the filter restarts when a measurable heading returns.

Write $K(e,w)=1/(1+(e/w)^2)$. Use $f$, $l$ and $y$ for filtered forward speed, lateral speed and yaw rate.

- **WalkForward** with command $u$ uses $T=K(f-u,\max(0.12,0.35u))$ and $D=K(l,0.35)[0.65+0.35K(y,0.50)]$. A turn changes what counts as forward on the next action.
- **Rotate** with command $\omega$ uses $T=K(y-\omega,\max(0.15,0.35|\omega|))$. For horizontal COM distance $d$ from the episode start, $D=K(\max(0,d-0.20),0.30)$. A 20 cm radius allows weight transfer at full credit.

The observation dictionary contains the 378 physical values in `observation`, the scalar command in `desired_goal`, and the three filtered rates in `motion`. Rotate appends the forward and left components of the COM offset from the starting point to `motion`. The controller can therefore observe the pivot error. Command ranges, pivot radius and drift width are in the experiment configs. The task constructors also accept `filter_seconds` and `target_height`.

## Train and inspect

From the project root, launch each experiment separately.

```bash
python main.py -r configs/experiments/HumanoidWalkForward.json
python main.py -r configs/experiments/HumanoidRotate.json
```

The viewer selects the latest completed checkpoint from the matching run. A short visual check can use one command and one heading.

```bash
python init.py --walk-forward --headings 45 --commands 1
python init.py --rotate --headings 90 --commands -1 1
```

For the full grid, use `python init.py --walk-forward --headless --episodes 3` or substitute `--rotate` or `--rotate-move`. By default the evaluator tests 0°, 90°, 180° and 270° using the configured velocity bounds. It pairs the reset seeds across cases and prints a JSON row for each rollout. Use `--checkpoint PATH` to compare particular checkpoints.

For walking, compare the achieved forward speed with the command and inspect the world displacement as the initial heading changes. Sideways drift and yaw are reported as mean absolute filtered rates. For rotation, compare signed achieved yaw rate, COM displacement per completed commanded revolution, and maximum excursion from the pivot. A large circle can have small displacement after a complete turn. The per-turn measure is `null` until a full commanded turn has occurred. Both tasks report the fraction of steps with torso height at least 1.05 m and torso up-axis projection at least 0.80. All steps, including falls and initial acceleration, enter the metrics.

The reward and MuJoCo integration checks run with `python -m unittest discover -s tests -p test_humanoid_locomotion.py`.
