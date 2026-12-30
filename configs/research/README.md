# Frozen-checkpoint AMBI research

The [soft/soft J12/J16 extension](AUX_SOFT_J1216_625K.md) adds six C16
H1/H2/H3 configurations and two H3/C32 controls, with uniform full replay.
It reuses historical J8 and prior episodes and logs paired `comparison/j8_gain_*`.
The J10/C16 follow-up uses `ambi_aux_soft_j10_625k.json` and partitions the five
evaluation seeds into three workers per horizon, consolidating complete panels
through the existing strict seed merger before publication.

Opt-in [whole-round ERE](../../RL/tdmpc2_core/README.md#whole-round-ere-replay)
changes inner SAC's replay sampling while keeping collection/update budgets
fixed. Set `inner_replay_strategy="ere"`; final fraction defaults to 0.25 and
minimum eligible rounds to one. Uniform replay remains the default, so existing
presets and historical control identities are unchanged.

`ambi_aux_ere_625k.json` evaluates soft/soft H1/H2/H3 at J8, C8/C16/C32,
and ERE final fractions 0.5/0.25, with N128/B256/A4 and minimum one round.
`slurm/ambi_aux_ere.py` verifies and reuses the nine matching published uniform
controls from the critic-budget and J6/J8 campaigns; it schedules only the 18
new settings. Paired full-episode gains versus uniform use
`comparison/uniform_gain_*`, alongside the existing prior comparisons.
Replay and horizon diagnostics are retained at every update. The separate CPU
preparation job audits reference hashes before GPU smoke/production submission.

`ambi_aux_ere_actor_625k.json` adds only H3/J8/C16/A4 with critic ERE
fraction 0.25 and `inner_ere_actor=false`. Its launcher reuses the matching
uniform/uniform and ERE/ERE five-episode results; it does not rerun controls.
`comparison/ere_both_gain_*` adds the paired comparison against the original
both-component ERE condition. Actor/temperature replay windows remain full,
while critic windows follow the existing whole-round schedule.

The campaign watcher treats failed or timed-out Slurm queries as unknown state
and retries; a scheduler outage is not evidence that GPU jobs have finished.
After confirming a previous watcher has stopped, restart its CPU launcher with
`--resume-watch` to resume the same W&B overview and preserve completed cell
publications. A filesystem lock prevents concurrent recovery watchers. Existing
publication journals still require inspection before retrying an uncertain cell
publication; recovery does not bypass those guards or rerun GPU evaluation.

The frozen evaluator supports finite-horizon inner SAC and transition-based
update counts. It rejects `inner_outer_replay_fraction > 0` because these model
snapshots do not include real replay. Test replay mixing through a populated
training agent. See the [inner SAC options](../../RL/tdmpc2_core/README.md#finite-horizon-inner-sac-and-real-replay-mixing)
for the target convention and schedule restrictions.

The active end-to-end configs live directly under `configs/ambi/`.
The frozen-checkpoint matrix is
`configs/research/ambi_inner_decoupling.json`, outside the active AMBI training
tree so it cannot be confused with the independently trained branch and horizon
comparisons.

### Critic-only LoRA-RL comparisons

The [LoRA-RL implementation contract](../../RL/tdmpc2_core/README.md#critic-only-lora-rl)
keeps the actor dense and applies low-rank updates only to selected critic
matrices. The initial reference is rank 96, direct scale one, and AdamW adapter
weight decay `2e-4`. Output heads, biases, and normalization parameters remain
trainable. All scientific inner state resets at each real decision.

The frozen-checkpoint matrix `ambi_inner_decoupling.json` provides these
explicit selectors without changing its default operator comparison:

- `critic_lora_placement/clone`: full actor and critic adaptation.
- `critic_lora_placement/input_hidden_r96`: LoRA on the critic input and hidden
  matrices; the default placement for AMBI's learned-latent input.
- `critic_lora_placement/hidden_r96`: LoRA on hidden matrices only, closer to
  the paper's placement, with a normally trainable input projection.
- `critic_lora_rank/rank_64`, `rank_96`, and `rank_128`: input-and-hidden
  placement with identical scale, decay, actor adaptation, and SAC budgets.

These replace the old `adaptation_mechanism` and `lora_capacity` axes. Old
selectors and active `"lora"` configurations do not silently select the new
method. Reproducing a historical run requires its historical source; start a
new evaluation attempt when adopting `"lora_rl"`.

Four matching algorithm/experiment pairs under `configs/dmcontrol/` provide
single-seed Humanoid Walk training screens:

- `ambi_humanoid_walk_base_v2_lora_rl_input_hidden_r64`
- `ambi_humanoid_walk_base_v2_lora_rl_input_hidden_r96`
- `ambi_humanoid_walk_base_v2_lora_rl_input_hidden_r128`
- `ambi_humanoid_walk_base_v2_lora_rl_hidden_r96`

Each retains the base-v2 recipe: seed 55, 14 million real decisions, J=8, N=32,
H=3, G=1, replay capacity 768, and the original evaluation/checkpoint settings.
Only critic adaptation and descriptive run identity change. These are full
training configurations, not smoke tests; no sweep runs by adding them. Rank 96
and decay `2e-4` borrow the paper's DMC SimbaV2 settings, while the rank and
placement alternatives test the transfer to AMBI. The trained prior and zero-B
initialization deliberately differ from the paper's main setup. Neither a
return improvement nor a speedup has been established for these configurations.

# Frozen-checkpoint preset workflow

`ambi_inner_decoupling.json` is a compact matrix of one-axis-at-a-time overrides
based on `configs/algs/AntAMBITDMPC2.json`. The canonical AMBI reference is
fresh, action-local, fully cloned inner SAC.
The remaining operators, LoRA and persistence settings below deliberately test
auxiliary ablations or comparators; they are not alternative definitions of
AMBI. The matrix covers:

- none, SAC, TD3, and compute-matched MPPI inner operators;
- the reference five-head distributional-Q model and a scalar twin-Q ablation;
- actor, critic, and temperature adaptation controls;
- train-only actor, online-critic, and joint prior writeback at beta 0.01, 0.1,
  and 1.0, plus the no-writeback reference;
- temperature, imagined behavior, and returned-action exploration;
- explicit J/N/H/G collection and joint-update schedules;
- action, episode, and run lifecycles;
- replay sampling, bootstrap source, rollout horizon, critic-only LoRA-RL placement and rank,
  and outer-policy anchoring controls.

Within a variant's `alg_params`, `null` removes an inherited base key. The
operator comparison uses this to keep SAC's J/N/G controls out of MPPI and
no-improvement configurations.

List the matrix without importing the training stack:

```bash
python3 evaluate_ambi_checkpoint.py --list-presets
```

Materialize ordinary algorithm configs that can be referenced by the existing
`main.py --run ... --alg-dir ...` workflow:

```bash
python3 evaluate_ambi_checkpoint.py \
  --comparison inner_operator \
  --materialize-dir configs/algs/generated
```

Materialization also writes `AMBIResearchExperiment.json`, preserving the
matrix's environment parameters. Run it with both paths pointed at that output:

```bash
python3 main.py \
  --run configs/algs/generated/AMBIResearchExperiment.json \
  --alg-dir configs/algs/generated
```

Evaluate the default operator comparison from one frozen checkpoint:

```bash
python3 evaluate_ambi_checkpoint.py \
  --checkpoint /path/to/ambi-checkpoint.pt \
  --device cuda \
  --seeds 101 102 103 104 105 \
  --output logs/ambi_inner_operator_eval.json
```

Select individual presets with repeatable `--preset comparison/variant`, or an
entire axis with repeatable `--comparison comparison`. The evaluator creates a
fresh model for every preset, uses paired environment seeds, always returns the
policy mean to the real environment, never calls the outer update, and hashes
outer model/optimizer/temperature state before and after each run. Its output
contains per-episode real returns and all finite model-predicted inner metrics.
Output is written atomically, and an existing `--output` path is preserved
unless `--overwrite` is supplied explicitly.
When a comparison's reference preset is selected, it also reports seed-paired
return deltas for every selected variant.

An existing evaluation curve that omitted its prior reference can be backfilled
without repeating planner episodes. Evaluate the frozen SAC policy mean on the
same checkpoint files, environment seeds, controller seed, and full-episode
protocol. For the auxiliary-return MPPI matrix, use
`ambi_aux_return_prior_reference.json` and
`slurm/run_ambi_aux_return_prior_oscar.sbatch`. Wait for the original curve's
publisher to finish, then validate the complete reference grid:

```bash
python backfill_eval_series.py /path/to/authoritative/run \
  --prior-bundles /path/to/prior/step_*/bundle \
  --checkpoint-inventory /path/to/checkpoint-manifest.json \
  --owner oscar-rgao48
```

Add `--publish --receipt /path/to/backfill-receipt.json` to append verified
`eval/paired_gain_mean`, sample standard deviation, paired episode count, and
prior return statistics to that same run. Gains are planner return minus prior
return, matched by seed. The adapter verifies checkpoint hashes, backbone,
scientific implementation, episode protocol, solver seeds, and frozen-state
checks. Original return/runtime rows and checkpoint artifacts remain unchanged;
supplemental rows share their checkpoint x coordinate and have separate
`evaluation-reference` artifacts. Publication uses the existing exclusive-owner
lock, immutable journal, and remote acknowledgement checks. Repeating the same
backfill is idempotent; a different reference for an already paired point is
rejected.

Q representation is part of the checkpoint architecture. The reference
checkpoint uses five distributional heads. It can compare checkpoint-compatible
inner operators and controls, but it cannot be evaluated as a scalar twin model
(or vice versa). Train and supply a matching checkpoint for each side of the
Q-representation comparison, using one preset per invocation:

```bash
python3 evaluate_ambi_checkpoint.py --checkpoint distributional.pt \
  --preset q_representation/distributional_five --output distributional-eval.json
python3 evaluate_ambi_checkpoint.py --checkpoint scalar.pt \
  --preset q_representation/scalar_twin --output scalar-eval.json
```

The evaluator rejects a mixed-architecture selection before running either
side. It also rejects the train-only `execution_noise` and `prior_writeback`
axes. Deterministic evaluation returns the policy mean, which collapses the
execution-noise variants. Prior writeback is deliberately disabled outside
training, so its variants would likewise collapse under a frozen outer
checkpoint. Materialize and train those axes instead.

The [625k matched-budget interleaving screen](AUX_INTERLEAVED_625K.md) compares
actor/alpha updates spaced through the critic steps with the completed
critic-first H2/H3, J1, C32, A4/A8/A16 screen.

The original 625k H/J table extends to J6/J8 for its two soft-inner arms in
[`AUX_J68_625K.md`](AUX_J68_625K.md) and `ambi_aux_j68_625k.json`. Existing J4
results are reused, and replay capacity grows to retain all H3/J8 transitions.

The [soft/soft critic-budget comparison](AUX_SOFT_CRITIC_BUDGET_625K.md) adds
C8/C16 at H1/H2/H3 and J2/J4/J8, with fixed tau and learning rates, full replay,
and strict pairing to the corresponding historical C32 results.

The [critic learning-rate screen](AUX_CRITIC_LR_625K.md) adds four H3/J8
C8/C16 panels at critic LR0.0006/0.001. Actor LR stays0.0003; matching
LR0.0003 controls and the prior are reused with their original W&B IDs.

## Horizon-conditioned SAC comparison

[ambi_aux_horizon_conditioning_625k.json](ambi_aux_horizon_conditioning_625k.json)
prepares eight conditioned soft/soft settings (H2/H3 × J1/J2/J4/J8) and two
missing unconditioned J1 controls
with C16/A4 and per-horizon diagnostics. Reuse the completed unconditioned C16
J2/J4/J8 baselines; H1 is deferred. See
[HORIZON_SAC_DIAGNOSTICS.md](HORIZON_SAC_DIAGNOSTICS.md) for metric definitions,
checkpoint compatibility and the separate three-decision Oscar smoke. Merely
preparing this matrix does not launch full evaluations.

### Soft/soft rollout and batch screen

`ambi_aux_rollout_batch_625k.json` adds six H1/H3 J8/C16/A4 N/B panels and reuses
the two completed N128/B256 references with their original W&B run IDs. See
[AUX_ROLLOUT_BATCH_625K.md](AUX_ROLLOUT_BATCH_625K.md) for exact scope, pairing,
work accounting and launch restrictions.

### Matched-budget stepwise updates

[ambi_aux_step_timing_625k.json](ambi_aux_step_timing_625k.json) adds two H3/J8
soft/soft evaluations at N32/N128, retaining C16/A4/B256 while distributing
updates across imagined timesteps. Existing round-timing controls are reused
with their original W&B IDs. See [AUX_STEP_TIMING_625K.md](AUX_STEP_TIMING_625K.md).

## Official TD-MPC2 warm-start evaluation

This comparison uses frozen, single-task [TD-MPC2 weights](https://huggingface.co/nicklashansen/tdmpc2/tree/8fb2a82efb3bae96941da440128fe1332e4394fd/dmcontrol).
The manifest in `slurm/tdmpc2_weights.py` pins each file by size and SHA-256.
The loader validates the task, training seed and architecture, names older
sequential layers, and unpacks the stacked online and target critics.
Run from the repository root using the locked DMControl Python 3.10 runtime.
Set ROOT to a new absolute output directory outside the checkout and PYTHON
to the absolute interpreter path.

```bash
"$PYTHON" slurm/tdmpc2_weights.py --root "$ROOT/weights"
"$PYTHON" slurm/tdmpc2_weights.py --root "$ROOT/weights" --verify-only
# Submit on Hydra after measuring CPU, RAM and time with a smoke job.
# Set CPUS, MEMORY (Slurm units), WALL and ARRAY to the measured requests
# and chosen indices. A single array can cover 0-83, or split by GPU type.
mkdir -p "$ROOT/logs"
sbatch -p gpus --gres=gpu:1 --cpus-per-task="$CPUS" --mem="$MEMORY" \
  --time="$WALL" --array="$ARRAY" --output="$ROOT/logs/%A_%a.log" \
  slurm/tdmpc2_warmstart.sbatch "$ROOT" "$PYTHON" "$(git rev-parse HEAD)"
"$PYTHON" slurm/tdmpc2_warmstart_report.py "$ROOT" --require-complete
```

Passing a fourth launcher argument between 2 and 499 runs a short, separate
smoke pair of that many decisions per arm. Omit `--require-complete` to
summarize partial progress. Completed pairs appear under `report/` as HTML,
JSON and CSV. Each task uses three independent released training seeds.
The 84 jobs cover Dog Stand/Walk/Trot/Run and Humanoid Stand/Walk/Run,
each at 1, 2, 4 and 8 actual MPPI iterations. The native high-dimensional
action adjustment runs before the test overrides the effective count. Indices
are defined by PAIRS in `slurm/tdmpc2_warmstart.py`. Each 28-index block
contains one checkpoint per task at all four budgets, in descending order.

A job compares both arms on the same GPU. Each starts with seed 55 for both
environment and controller, then advances both RNG streams through ten
consecutive 500-decision episodes with action repeat two. Episode starts clear
the plan. Warm mode shifts the previous optimized action means. Cold mode
clears only the mean before each decision. Both use native evaluation-mode
elite selection, 512 candidates, 24 policy sequences, 64 elites, horizon 3,
temperature 0.5 and std bounds 0.05–2. No training, extra action noise,
or W&B logging occurs. Runtime includes action selection through CPU readback
after one untimed warmup, excluding simulation. Compare times within a GPU
model. The primary contrast is warm minus cold episode return, paired within
each checkpoint before aggregation across the three training seeds.

### Legacy Humanoid input diagnostic

The three Humanoid seed 3 weights use an older Sequential encoder whose first
learned layer has index 1. The preceding operation is absent from the state
dictionary. [Upstream issue 23](https://github.com/nicklashansen/tdmpc2/issues/23)
describes poor returns after remapping the Run checkpoint. On held-out real
transitions, applying signed log(1 + |observation|) before the encoder reduced
one-step latent prediction error for all three files. This preprocessing is
inferred. The authors have not specified it in the checkpoint metadata.

Keep the raw evaluation and record a separate sensitivity analysis with exactly
the same input transform for both arms of each affected pair. Use a separate
output directory with access to the same verified weights. The wrapper arguments
after the source revision are `0 --legacy-symlog` for a full run. The only
eligible pair indices are 5,12,19,26 for Walk, 32,39,46,53 for Stand, and
62,69,76,83 for Run. The fourth positional argument is the smoke length.

For the original raw campaign at `a360141011bbfb7f021fa207aecc1bc3f39614bc`,
combine the 72 unaffected pairs with the 12 reruns using the following command.

```bash
"$PYTHON" slurm/tdmpc2_warmstart_report.py "$ROOT" --legacy-root "$SYMLOG_ROOT" --require-complete
```

The combined report goes in `$SYMLOG_ROOT/report`. It keeps the main report
intact, records input transforms and source revisions, and leaves missing
reruns pending. Do not pool the two analyses as independent samples.
