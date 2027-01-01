# Frozen-checkpoint AMBI research

`ambi_checkpoint_graph_eval_consecutive.json` selects ten consecutive full
episodes per checkpoint, matching TD-MPC2's episode sampling and return
averaging convention. The environment starts with `reset(seed=55)` exactly
once, followed by nine ordinary `reset()` calls. The controller stream is also
seeded once with 55 and advances across episode boundaries, including the
private CUDA graph stream. Episode-local controller state still resets, and
each real decision uses fresh prior-initialized inner adaptation. Compilation
and warmup use the initial observation without stepping the environment; their
controller draws are discarded before scoring.

The Dog Trot ablation matrix `ambi_dog_trot_posttanh_ablations.json` applies the
Humanoid Walk iteration, critic-update, and actor-update sweeps to the seed-55
post-tanh sampled checkpoints at 500,000 and 1,000,000 decisions. Each checkpoint
has 16 settings with a shared J8/H3/C16/A4 reference, 128 imagined trajectories
per round and 10 consecutive full episodes per setting. Use
`slurm/humanoid_walk_ablation.py --task dog-trot --checkpoint-step <step>` with
the verified weight and sidecar SHA-256 sums and a separate output directory
per checkpoint and setting. `--preflight` verifies the checkpoint and lists
the allowed settings before evaluation.

Use `--dmc-posttanh-sweep --task <task> --training-seed <55|56|57>
--source-run <entity/project/run_id>` to run those same 16 settings at the
1M checkpoints for Humanoid Walk, Run and Stand, and Dog Walk, Trot, Run and
Stand. Pass the checkpoint and both verified SHA-256 values, then select
one setting per worker. The horizon stays at 3 and the rollouts per round
stay at 128, with one shared J8/C16/A4 reference.

Add `--factorial` to evaluate the four additional 1M Dog Trot combinations
for the J2/J8, C4/C16, A1/A4 factorial. The other four combinations come from
the completed one-axis sweeps. The factorial matrix pins the 1M checkpoint and
retains the original horizon, rollout count, seeds and episode protocol.

Use `--factorial-grid` for the 16 unevaluated cells of the expanded 1M Dog Trot
grid with J2/J4/J8, C4/C8/C16 and A1/A2/A4. The other 11 cells come from the
original factorial and one-axis sweeps. The expanded matrix pins the same
checkpoint, rollout budget and ten-episode evaluation.

The 1M Humanoid Walk factorial uses the same 27-cell grid and evaluates
Post-tanh sampled training seeds 55, 56 and 57. Use
`--task humanoid-walk --walk-factorial-grid --training-seed <seed>` with the
verified weights and sidecar hashes. The training seed selects the checkpoint
and source run. All cells share environment and controller seed 55 and execute
mean actions over ten consecutive full episodes.

Use `--task humanoid-walk --walk-rollout-sweep --training-seed <seed>` for the
N32/N64/N192/N256/N384/N512 rollout sweep at J8/H3/C16/A4. The sweep uses the
same pinned 1M checkpoints and episode stream as the grid. The N128 cell comes
from the grid. The original settings use 5,120 replay slots. N256, N384 and
N512 share 12,288 slots to retain every rollout transition through all eight
rounds. Sampling with replacement keeps the saved batch size of 256 when the
first round supplies 96 or 192 transitions.

The prior and inner SAC each receive their own environment initialized with
the same seed. Episode indices (0–9 in artifacts, 1–10 in plots) identify the
paired observations; hashes of the initial observations must agree before
paired gains can be published. The report averages all ten returns, records
sample SD and retains every episode point. Each Humanoid Walk episode has 500
decisions, preserving the action repeat and bounded 0–1000 return convention.

Each checkpoint restarts these streams, so independent checkpoint tasks remain
parallel and repeatable. This matches the standalone evaluation convention;
it does not reconstruct the historical RNG position of the official online
trainer, which shares its environment with training. Our prior and H3/J8 SAC
continue to execute actor means; this change does not replace them with the
TD-MPC2 planner.

The frozen graph accepts checkpoints trained with either sampled or mean final
action execution. It retains that saved configuration and explicitly executes
means during evaluation; the training graph's execution restrictions are unchanged.

Select the new matrix for direct evaluation:

```bash
python evaluate_ambi_checkpoint.py \
  --matrix configs/research/ambi_checkpoint_graph_eval_consecutive.json \
  --checkpoint /path/to/model --device cuda \
  --bundle-dir /path/to/new-evaluation --output /path/to/new-evaluation.json
```

For `slurm/graph_checkpoint_campaign.py plan` and `prepare`, add
`--episode-sampling consecutive` to the usual campaign arguments. The chosen
matrix and its hash are pinned in the campaign; workers and publishers recover
that choice automatically. Smoke checks shorten it to two consecutive episodes
without W&B. Direct `--num-episodes` and `--environment-seed` overrides apply
only to a consecutive matrix and change the scientific protocol identity.
`--seeds` is rejected for this mode. It supports return-only prior/SAC mean
execution, including the graph backend; banks and temperature chains are
separate protocols. An external prior reference must match the entire stream
protocol and all starting-observation hashes.

The ten-episode protocol requires new evaluation series. It cannot append to
or reuse the old five-seed results. The legacy matrix and existing campaigns
retain their settings:

`ambi_checkpoint_graph_eval.json` compares the saved controller with its frozen
mean-action prior using five paired full episodes (seeds 101–105, controller
seed 55). It inherits the checkpoint's inner dose, entropy and normalization.
The SAC arm explicitly selects `frozen_mean_cuda_graph_v1`: one complete captured
fresh solve per decision, strict compilation, vectorized critics and mean-action
execution. Return-only bundles retain per-episode returns, scalar controller
metrics, pairing and frozen-state checks, without inner traces or model probes.
Its isolated graph RNG is a separate evaluation identity from native execution.
Warmup/capture is reported separately and discarded before the seeded episodes.
Unsupported lifetimes, sampled execution, traces and probes fail explicitly.
`slurm/graph_checkpoint_campaign.py` prepares a pinned checkpoint inventory and
two new evaluation series, runs checkpoint tasks, and publishes through the
single-owner registry. Its CPU publisher installs and verifies a dedicated W&B
workspace before uploading results, and reports missing/failed cells.
The return chart shows all measured episode returns at each checkpoint
with a mean line for each controller. Dots have small horizontal offsets so
overlapping episodes remain visible; their returns are unchanged. The private
custom-chart preset queries an episode table maintained in each run summary.
Updating that table adds no scalar history rows and preserves result identity.

The [joint entropy and prior-KL evaluation](ENTROPY_KL_EVAL.md) keeps automatic
temperature learning enabled while testing two fixed prior-KL penalties on
the same saved roots and sampled full episodes.

The [inner temperature learning-rate diagnostic](ALPHA_LR_PROBE.md) tests faster
log-alpha adaptation on identical saved roots and paired sampled episodes while
keeping actor/critic learning rates, initialization and update counts fixed.

The [prior-KL entropy mitigation diagnostic](PRIOR_KL_PROBE.md) compares
entropy-regularized inner SAC with KL-to-base refinement on identical saved
roots, followed by a separately identified sampled-action episode evaluation.

The [inherited-critic gradient diagnostic](BOOTSTRAP_DIAGNOSTICS.md) compares
reward-Q gradients, differentiable model gradients, and paired real-simulator
action interventions at common states across backbones. It supports the
auxiliary SAC-return critic and complements full-episode refinement evaluation.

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
fresh model for every preset, uses paired environment seeds, defaults to the
policy mean in the real environment, never calls the outer update, and hashes
outer model/optimizer/temperature state before and after each run. Its output
contains per-episode real returns and all finite model-predicted inner metrics.
Output is written atomically, and an existing `--output` path is preserved
unless `--overwrite` is supplied explicitly.
When a comparison's reference preset is selected, it also reports seed-paired
return deltas for every selected variant.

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

## Early H3/J8 checkpoint diagnosis

`ambi_early_h3_j8.json` applies the production fresh H3/J8 inner SAC recipe
(C16/A4/N128/B256, auxiliary return critic initialization and horizon tail,
reward-only targets, and automatic temperature initialized from the saved
outer temperature) to checkpoint-derived configurations. The campaign pins
the MPPI-aux and SAC-aux source runs and checkpoint hashes externally; the
matrix preserves each checkpoint's outer networks, optimizer state, learned
temperature and environment. MPPI schedule controls are explicitly removed
before selecting inner SAC. This is frozen evaluation, with no outer learning
or weight writeback.

The `early_h3_j8/mean` and `early_h3_j8/sample` selectors differ only in real
action execution. The latter explicitly sets variant
`evaluation.execution_action="sample"`, which invokes the public prediction
API with `deterministic=False`; imagined learning still uses the same recipe.
Sampled execution uses the actor's squashed Gaussian, as in training. Protocol
identity records `tanh_sample`, keeping these results distinct from
`tanh_mean`. Evaluate the selectors in separate invocations and bundle
directories because one benchmark bundle has one action protocol. This
sampled variant is an explicit extension to the mean-action closed-loop
refinement procedure.

Five paired environment seeds (101–105), controller seed 55, and complete
500-decision episodes are the defaults. Bundles retain optimizer and decision
metrics throughout each episode. At decisions 0, 100, 200, 300 and 400, 32
paired model rollouts measure reward prefix, auxiliary online-Q horizon tail,
total predicted return and change from initialization, initially and after
each of the eight rounds. The probe uses independent fixed noise and critic
pairs; its time and model steps are reported separately. The generic
`evaluation.togo_return_every` option defaults to 1, preserving older matrix
behavior. Model predictions are diagnostics, not measured real policy gains.

`ambi_entropy_probe.json` pins a smaller follow-up diagnosis on SAC-aux 100k
and MPPI-aux 400k. It first saves fresh mean-action H3/J8 trajectory prefixes,
then measures exact inner-solver entropy dynamics and paired fixed-replay actor
updates at roots 0, 10, 50, 100 and 250. See
[ENTROPY_PROBE.md](ENTROPY_PROBE.md) for checkpoint hashes, source/probe RNG
separation, frozen-state checks, output ownership and the per-seed worker CLI.

## Calibrated BOOM likelihood checkpoint campaign

`ambi_boom_likelihood_calibrated.json` trains the same 400k-decision, seed55
outer-adapt H3/J8/K1 recipe as the likelihood pilot, changing only the fixed
BOOM coefficient and publication labels. The gate remains S>2, the detached
weights use Q/S, and alignment is divided by S. Choose the coefficient from
valid diagnostic batches and retain the supporting history and selection
receipt beside the launch manifest; gradient balance is not a return optimum.

The November 7 pilot (`ambi/8b8130452c1741e580fd69487eb7f7c2`, lambda0.0042)
supplied 71 valid probes from decisions 3,100–10,100. Thirteen had S>=1.5,
including three with S>2. The selected fixed lambda0.000042 is the largest
logged candidate that keeps every observed near-threshold prospective
alignment/SAC gradient ratio below one: median0.240, maximum0.735. The three
active probes alone project to ratios0.0097–0.0122. Including batches within
25% below the gate protects against its sharp activation transients; this
analysis window does not change the S>2 training gate. These are fixed-state
counterfactual gradient ratios, not predictions of Adam steps or later returns.

`slurm/boom_likelihood_calibrated_oscar.py gate` runs fresh CUDA correctness
checks and pairs a prior with the graph controller after checkpoint reload.
The evaluator sizing benchmark uses 1 and 2 physical CPUs with W&B disabled;
its untrained snapshot never enters scientific result series. The prior
selector removes inactive SAC compute controls while retaining BOOM's outer
checkpoint identity. Training retains all acceleration and critic geometry.

For every 25k checkpoint in reverse order, invoke
`slurm/graph_checkpoint_campaign.py plan` with `--max-step 400000
--checkpoint-every 25000 --descending`. This creates a pending workload and
workspace without fabricating weights, metrics, or W&B result runs. Run
`prepare --available-only` with the same arguments once at least one checkpoint
exists; it verifies available checkpoint/metadata pairs and allocates two
evaluation series for the full grid. Array index 0 remains 400k and index 15
remains 25k, including while later checkpoints are missing. Without
`--available-only`, preparation still requires the complete grid.

Submit the GPU array with `--hold`, then run the finite CPU `release` command
with `--compute-job ARRAY_ID --training-job TRAINING_ID --timeout-seconds N`.
It inventories new checkpoints and releases only available tasks, newest first,
once a minute. Set its deadline and CPU walltime from remaining training time
plus a measured margin. Missing checkpoints hold no GPU resources. On training
failure or its deadline it cancels only unreleased held tasks, leaving completed
and running evaluations intact. Independent checkpoints can run concurrently;
choose the array cap from live QOS headroom.

Each evaluates five paired full episodes (101–105; controller seed55), prior
versus saved H3/J8 inner SAC, with mean real actions and a frozen outer model.
GPU workers pin a separate immutable checkpoint inventory per result, so later
checkpoint discovery cannot change publication fingerprints. Start one finite
CPU `publish` process per selector alongside the release controller, passing the
same array ID. Results and progress panels update after each checkpoint rather
than waiting for training or the whole array to finish. Publishers verify all
16 points before exiting. No recurring agent is required.

## DMC Q10 refinement ablations

Use `slurm/humanoid_walk_ablation.py --dmc-q10-sweep` for the iteration, critic
update, and actor update sweeps on the seven Humanoid and Dog tasks. Use
`--dmc-q10-horizon` for the H=1, 3, and 5 sweep on Humanoid Walk, Run, and Stand.
For Humanoid Walk, `--walk-q10-grid` crosses 2, 4, or 8 iterations with
4, 8, 12, or 16 critic updates and 1, 2, or 4 actor updates per iteration.
The [36-setting grid](ambi_humanoid_walk_q10_1m_factorial_grid.json) uses
`--setting j8-c16-a4` as the reference. At 1M, eight settings per seed overlap the
one-axis sweep. Reuse matching results after checking the checkpoint, resolved
budget and episode protocol.

All three modes default to a 1M-decision Q10 checkpoint for training seed 55, 56, or
57, its W&B source run, and SHA-256 hashes for the weights and sidecar. Use
`--list-settings` to see the selector names and `--preflight` to verify inputs
without CUDA.

Only `--walk-q10-grid` also accepts `--checkpoint-step 300000`. Pass this
option to both preflight and evaluation, with the weights and sidecar from
300,000 training decisions. The grid uses the same matrix and episode protocol
at both steps. Keep separate output directories for each checkpoint, training
seed and setting.

Each matrix uses one fresh inner solve per real decision, 128 imagined
rollouts per iteration, and action-local replay with capacity for 5,120 transitions.
The nonswept reference uses eight iterations, horizon three, 16 critic updates,
and four actor updates per iteration. Both the outer and inner Q10 critics
preserve all ten trained heads, with the mean for the actor and minimum for
targets. Evaluation uses ten consecutive 500-decision episodes and mean real
actions. Environment and controller RNG streams both start at seed 55 and
advance continuously across episodes. The J=0 setting executes the frozen
prior mean. Active refinement uses strict compiled vmap CUDA graphs with
TF32-high precision.

### Eight-update critic ablations

Use `slurm/humanoid_walk_ablation.py --dmc-q10-replay` with either
`--task humanoid-walk --checkpoint-step 300000` or
`--task humanoid-run --checkpoint-step 1000000`. Supply the training seed
(55, 56 or 57), source run, checkpoint, and both hashes as above. Verify
`--preflight`, then give each `--setting` its own output directory and
the allocated CUDA device name via `--gpu-type`. Set `WANDB_MODE=disabled`.
The [matrix](ambi_humanoid_q10_critic_replay.json) retains the ten-episode
protocol and uses eight rounds with eight critic and four actor steps each.
Compare with the existing C8, C12 and C16 results on the same checkpoints.

| Setting | Single change from C8 |
|---|---|
| `shuffle` | Shuffle all available critic replay rows at the start of each round and after every complete pass. Consume the permutation across minibatches and discard the unfinished pass at round end. |
| `b384`, `b512` | Draw 384 or 512 rows per critic update, matching the critic sample counts at C12 or C16. |
| `n64` | Generate 64 trajectories per round, leaving 1,536 rows for both components in the last round. |
| `lr6` | Raise the critic learning rate from 0.0003 to 0.0006. |
| `tau199` | Change critic target interpolation from 0.01 to 0.0199, matching C16's per-round decay of the previous target. |

`inner_critic_batch_size` defaults to the shared `inner_batch_size`.
`inner_critic_shuffled_passes` defaults to false. These overrides apply
to separate critic phases of canonical one-step SAC with round updates,
action-local replay, no explorer or real replay mixture, and base sampling
with replacement. The actor continues to draw 256 rows with replacement
in all six settings. Controller random draws can diverge across variants.
Check episode start hashes before pairing returns. Compare decision times
on the same GPU model and exclude compilation and simulator time.

## Deterministic actor and critic transfer at decision time

Run `python -m slurm.q10_transfer ROOT INDEX CLUSTER` using the locked GPU environment,
with W&B disabled, through [the Slurm wrapper](../../slurm/q10_transfer.sbatch).
ROOT/checkpoints contains each model and its adjacent metadata file. The [input
manifest](checkpoints/q10_transfer.json) pins all six pairs. The [base
matrix](ambi_q10_transfer.json) defines the fresh solve. Only the dedicated
driver implements the cross-decision intervention.

Indices 0–215 enumerate the Cartesian product, last axis varying fastest, of
Humanoid Walk at 300k and Run at 1M, seeds 55–57, J = 1/2/4/8, actor retention
0/0.5/1 and critic retention 0/0.5/1. All evaluations are new. Start each
episode from the frozen prior. Thereafter interpolate each learned parameter
between the prior and the previous adapted network, giving the latter weight
rho. Copy the new online critic to its target. Optimizers, replay and
temperature reset at each decision. Keep Q10 mean actor and minimum target
reductions, H3/N128/C16/A4/B256, mean action execution, and the frozen outer
state. One graph RNG and environment stream start at 55 per evaluation and
advance across 10 consecutive 500-decision episodes.

Use the same execution backend for a matched comparison. Both compiled and
explicit eager modes capture the solve in a CUDA graph. Eager mode avoids
Inductor on older hardware. Keep device and backend labels with latency.
Measure the action call separately from simulation, compilation and probes.
Short checks use the optional fifth wrapper argument (e.g. 16 decisions
per episode for two episodes), and outputs stay separate from results.
The sixth argument selects compiled or eager.

At decisions 0, 1, every 25 and 499 in each episode, compare the prior, actual
pre-update initialization and final networks using one independent imagined
batch at the visited observation. Diagnostics use the saved pre-update snapshot.
Critic errors use common frozen-prior model returns. Actor gradients use Q
without entropy and compare to a differentiable model return and to the
post-solve critic at the same actor. See [the probes](../../RL/tdmpc2_core/transfer_probes.py)
for target and cosine validity details. Compare real returns at fixed J, and
against fresh J8, paired by task, training seed and episode. Later visited
observations can differ. Agreement with the model alone cannot establish
real performance or convergence of the optimization objective.

### Critic-only Bernoulli transfer across refinement budgets

Use `--bernoulli-study --backend eager` with the same evaluator, or pass
`bernoulli` as the sixth wrapper argument. This [Walk matrix](ambi_q10_bernoulli.json)
uses the three frozen 300k checkpoints and initializes both evaluation streams
once at 155. Each decision starts with a fresh actor. After the first solve of
an episode, the critic either starts fresh, blends every parameter with the
prior, or independently retains each scalar with probability p. The mask runs
before CUDA graph replay using a private generator seeded at 810000 plus the
training seed. The graph's internal Bernoulli option stays zero.

The [cell map](../../slurm/q10_bernoulli.py) reserves indices 0–23 for the
original J2 and fresh J3 controls. Indices 24–44, 45–65 and 66–86 add J1, J4
and J8 respectively. Within each new block, training seeds 55, 56 and 57 each
have seven consecutive cells. The first is fresh, followed by blend and mask
pairs in order of 50%, 25% and 75% retention. Preserve the same device model
within a checkpoint and budget. Check first actions and planner RNG states
within these groups. Compare return gains against the fresh solve at the same
budget and at twice the budget where available. Compare latency only on
matching hardware. Report paired differences between ten-episode means, with
sample standard deviations across the three training seeds.

### Deterministic critic interpolation and held-out evaluation

The [grid definition](../../slurm/q10_critic_grid.py) uses the [same frozen
Walk settings](ambi_q10_bernoulli.json) and the eager CUDA graph backend.
Pass `--critic-grid --backend eager` to the transfer evaluator or `critic-grid`
as the sixth argument of the Slurm wrapper. The actor starts fresh and the
critic takes a fraction ρ of the previous solve, resetting at episode starts.
Use one GPU model per training checkpoint across all budgets and both streams.

- Indices 0–53 use environment and planner seed 155. Iterate over J = 2 and
  4, training seeds 55–57, then ρ = 0 to 1 by eighths. Indices 69–71 supply
  fresh J8 references. For the existing Q10 budget sweep at commit 829b5d5,
  the `REUSED` map identifies matching J4 and J8 results to link into the
  new results directory. J2 requires matched hardware.
- For each positive coefficient, average the difference in ten-episode means
  versus fresh across all six checkpoint and budget pairs. Choose the highest
  average, breaking exact ties toward the smaller coefficient. Only screen
  results 0–53 enter selection. Selection verifies provenance, workload,
  hardware, controller streams and first actions before using a score.
- On fresh environment and planner seed 255, indices 54–62 are the fresh
  controls in J = 2, 4, 8 order with training seed varying fastest. Indices
  63–68 evaluate the selected coefficient at J = 2, 4 in that order, again
  with seed varying fastest. Launch these six jobs with a successful Slurm
  dependency on all newly computed screen cells. Each records the selection
  scores. Report paired differences versus fresh at J and 2J separately for
  each stream. Use the sample standard deviation over three training seeds.
  This tests new evaluation randomness on the same trained checkpoints.
