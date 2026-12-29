import json
from itertools import product

import pytest

from slurm.humanoid_walk_ablation import (
    DMC_POSTTANH_TASKS, DOG_TROT_FACTORIAL_GRID_MATRIX, DOG_TROT_FACTORIAL_MATRIX, DOG_TROT_MATRIX, GRAPH, MATRIX,
    Q10_REPLAY_MATRIX, Q10_TAU_MATRIX, WALK_FACTORIAL_GRID_MATRIX, WALK_GRID_CHECKPOINTS, WALK_Q10_GRID_MATRIX,
    WALK_ROLLOUT_SWEEP_MATRIX,
    expected_workload, main, validate_checkpoint, validate_dmc_posttanh_checkpoint, validate_result,
)
from utils.ambi_research import load_preset_matrix, resolve_preset
from utils.eval_series import _file_digest
from utils.evaluation_episodes import consecutive_protocol


@pytest.fixture
def checkpoint(tmp_path):
    weight = tmp_path / "walk.pth"
    weight.write_bytes(b"test weights")
    metadata = tmp_path / "walk.pth.metadata.json"
    metadata.write_text(json.dumps({
        "schema_version": 1,
        "checkpoint": {"kind": "step", "step": 1_000_000, "episode": 2000, "best_window": 20},
        "trial_run_params": {
            "name": "ambi_inner_entropy_posttanh_outer_adapt",
            "seed": 55, "env": "DMControl-v0", "alg": "AMBITDMPC2/AMBITDMPC2",
            "alg_params": {
                "inner_operator": "sac", "inner_solve_interval": 1,
                "inner_replay_sampling": "with_replacement", "inner_replay_capacity": 3072, "inner_batch_size": 256,
                "inner_critic_initialization": "prior", "inner_temperature_mode": "inherit_outer",
                "inner_q_actor_reduction": "mean_pair", "inner_q_target_reduction": "min_pair",
                "train_unroll_horizon": 3,
            },
        },
        "experiment_params": {"env_params": {"task": "humanoid-walk", "obs": "state"}},
    }))
    return weight, _file_digest(weight), _file_digest(metadata)


def test_matrix_resolves_18_unique_workloads(checkpoint):
    context = validate_checkpoint(*checkpoint)
    matrix = load_preset_matrix(MATRIX)
    ablation = matrix["comparisons"]["ablation"]
    assert ablation["reference"] == "j8"
    assert list(ablation["variants"]) == [
        "j0", "j1", "j2", "j4", "j6", "j8", "j10", "j12",
        "c0", "c4", "c8", "c12", "a1", "a2", "a6", "a8", "h1", "h5",
    ]
    fields = {
        "j": "inner_rounds", "c": "inner_critic_updates_per_round",
        "a": "inner_actor_updates_per_round", "h": "inner_rollout_horizon",
    }
    outcomes = set()
    for name, variant in ablation["variants"].items():
        resolved = resolve_preset(MATRIX, f"ablation/{name}", matrix=matrix, checkpoint_context=context)
        evaluation = resolved["evaluation"]
        assert evaluation["num_episodes"] == 10
        assert evaluation["max_steps"] == 500
        assert evaluation["controller_seed"] == evaluation["environment_seed"] == 55
        assert evaluation["execution_action"] == "mean"
        assert evaluation["recording"] == "returns"
        parameters = resolved["algorithm_config"]["alg_params"]
        workload = expected_workload(parameters)
        outcomes.add(tuple(workload.values()))
        assert parameters["inner_replay_capacity"] == 5120
        assert parameters["train_unroll_horizon"] == 3
        if name == "j0":
            assert evaluation["execution_backend"] == "native"
            assert parameters["inner_operator"] == "none"
            assert workload["inner_model_steps"] == 0
            continue
        assert evaluation["execution_backend"] == GRAPH
        assert parameters["compile"] and parameters["compile_strict"]
        assert parameters["critic_ensemble_backend"] == "vmap"
        assert parameters["inner_rollouts_per_round"] == 128
        assert parameters["inner_replay_sampling"] == "with_replacement"
        assert parameters["inner_temperature_mode"] == "inherit_outer"
        assert parameters["inner_q_actor_reduction"] == "mean_pair"
        assert parameters["inner_q_target_reduction"] == "min_pair"
        assert workload["inner_model_steps"] <= parameters["inner_replay_capacity"]
        assert parameters[fields[name[0]]] == int(name[1:])
        if name != "j8":
            assert variant["alg_params"] == {fields[name[0]]: int(name[1:])}
    assert len(outcomes) == 18


def test_checkpoint_hash_must_match(checkpoint):
    weight, _, metadata_hash = checkpoint
    with pytest.raises(ValueError, match="SHA-256"):
        validate_checkpoint(weight, "0" * 64, metadata_hash)


def q10_checkpoint(checkpoint, task, seed, *, step=1_000_000, **overrides):
    weight, weight_hash, _ = checkpoint
    sidecar = weight.with_suffix(weight.suffix + ".metadata.json")
    metadata = json.loads(sidecar.read_text())
    metadata["checkpoint"].update(step=step, episode=step // 500)
    run = metadata["trial_run_params"]
    run["name"] = f"ambi_{task.replace('-', '_')}_mrsq_q10_seed{seed}"
    run["seed"] = seed
    run["alg_params"].update({
        "num_q": 10, "q_pair_size": 10, "q_representation": "distributional",
        "outer_q_actor_reduction": "mean_all", "outer_q_target_reduction": "min_all",
        "inner_q_actor_reduction": "mean_all", "inner_q_target_reduction": "min_all",
        "outer_actor_entropy_mode": "squashed", "inner_actor_entropy_mode": "squashed",
        "inner_rounds": 8, "inner_rollout_horizon": 3, "inner_rollouts_per_round": 128,
        "inner_critic_updates_per_round": 16, "inner_actor_updates_per_round": 4,
        "inner_finite_horizon": True, "inner_behavior_action": "policy_sample",
        "inner_execution_action": "policy_sample", **overrides,
    })
    metadata["experiment_params"]["env_params"]["task"] = task
    sidecar.write_text(json.dumps(metadata))
    return weight, weight_hash, _file_digest(sidecar)


@pytest.mark.parametrize("task,seed", product(DMC_POSTTANH_TASKS, (55, 56, 57)))
def test_dmc_q10_preflight_and_horizon_scope(checkpoint, capsys, task, seed):
    weight, weight_hash, sidecar_hash = q10_checkpoint(checkpoint, task, seed)
    source = f"entity/ambi/{task}-{seed}"
    arguments = [
        "--task", task, "--preflight", "--training-seed", str(seed), "--source-run", source,
        "--checkpoint", str(weight), "--checkpoint-sha256", weight_hash, "--metadata-sha256", sidecar_hash,
    ]
    main(["--dmc-q10-sweep", *arguments])
    assert json.loads(capsys.readouterr().out) == {
        "checkpoint_step": 1_000_000, "source_run": source, "training_seed": seed, "task": task,
        "settings": ["j0", "j1", "j2", "j4", "j6", "j8", "j10", "j12",
                     "c0", "c4", "c8", "c12", "a1", "a2", "a6", "a8"],
    }
    if task.startswith("humanoid-"):
        main(["--dmc-q10-horizon", *arguments])
        assert json.loads(capsys.readouterr().out)["settings"] == ["h1", "j8", "h5"]
    else:
        with pytest.raises(SystemExit, match="2"):
            main(["--dmc-q10-horizon", *arguments])
        assert "requires a Humanoid task" in capsys.readouterr().err


def test_dmc_q10_requires_the_trained_reductions(checkpoint):
    task, seed = "humanoid-walk", 55
    checkpoint = q10_checkpoint(checkpoint, task, seed, inner_q_target_reduction="min_pair")
    with pytest.raises(ValueError, match="Q10 inner_q_target_reduction='min_all'"):
        validate_dmc_posttanh_checkpoint(*checkpoint, task=task, training_seed=seed, q10=True)


@pytest.mark.parametrize("seed", [55, 56, 57])
@pytest.mark.parametrize("step", [300_000, 1_000_000])
def test_walk_q10_grid_preserves_one_axis_protocol(checkpoint, capsys, seed, step):
    task = "humanoid-walk"
    weight, weight_hash, metadata_hash = q10_checkpoint(checkpoint, task, seed, step=step)
    source = f"entity/ambi/{task}-{seed}"
    expected = {f"j{j}-c{c}-a{a}": (j, c, a) for j, c, a in product((2, 4, 8), (4, 8, 12, 16), (1, 2, 4))}
    grid_args = ["--walk-q10-grid"]
    if step != 1_000_000:
        grid_args.extend(["--checkpoint-step", str(step)])
    main([*grid_args, "--list-settings"])
    assert capsys.readouterr().out.splitlines() == list(expected)
    main([
        *grid_args, "--task", task, "--preflight", "--training-seed", str(seed), "--source-run", source,
        "--checkpoint", str(weight), "--checkpoint-sha256", weight_hash, "--metadata-sha256", metadata_hash,
    ])
    assert json.loads(capsys.readouterr().out) == {
        "checkpoint_step": step, "source_run": source, "training_seed": seed, "task": task,
        "settings": list(expected),
    }
    context = validate_dmc_posttanh_checkpoint(
        weight, weight_hash, metadata_hash, task=task, training_seed=seed, q10=True, step=step,
    )
    matrix = load_preset_matrix(WALK_Q10_GRID_MATRIX)
    assert matrix["comparisons"]["ablation"]["reference"] == "j8-c16-a4"
    assert list(matrix["comparisons"]["ablation"]["variants"]) == list(expected)
    baseline = resolve_preset(MATRIX, "ablation/j8", checkpoint_context=context)
    for setting, (j, c, a) in expected.items():
        resolved = resolve_preset(
            WALK_Q10_GRID_MATRIX, f"ablation/{setting}", matrix=matrix, checkpoint_context=context,
        )
        assert {k: v for k, v in resolved["evaluation"].items() if k != "default_presets"} == baseline["evaluation"]
        params = resolved["algorithm_config"]["alg_params"]
        assert params == {
            **baseline["algorithm_config"]["alg_params"], "inner_rounds": j,
            "inner_critic_updates_per_round": c, "inner_actor_updates_per_round": a,
        }
        assert expected_workload(params) == {
            "inner_rounds": j, "inner_model_steps": j * 128 * 3,
            "inner_critic_optimizer_steps": j * c, "inner_actor_optimizer_steps": j * a,
            "inner_cuda_graph_used": 1, "inner_compile_fallback": 0,
        }


@pytest.mark.parametrize("task,step", [("humanoid-walk", 300_000), ("humanoid-run", 1_000_000)])
@pytest.mark.parametrize("seed", [55, 56, 57])
def test_q10_replay_preserves_c8_protocol(checkpoint, capsys, task, step, seed):
    from tests.test_ambi_root_local_sac import _build_cfg

    weights, weight_hash, metadata_hash = q10_checkpoint(
        checkpoint, task, seed, step=step, inner_actor_lr=0.0003, inner_critic_lr=0.0003,
        inner_critic_target_tau=0.01, inner_critic_target_update_interval=1,
        wandb=True, wandb_mode="online",
    )
    expected = {
        "shuffle": {"inner_critic_shuffled_passes": True},
        "b384": {"inner_critic_batch_size": 384},
        "b512": {"inner_critic_batch_size": 512},
        "n64": {"inner_rollouts_per_round": 64},
        "lr6": {"inner_critic_lr": 0.0006},
        "tau199": {"inner_critic_target_tau": 0.0199},
    }
    args = ["--dmc-q10-replay", "--task", task, "--checkpoint-step", str(step)]
    main([*args, "--list-settings"])
    assert capsys.readouterr().out.splitlines() == list(expected)
    main([
        *args, "--preflight", "--training-seed", str(seed), "--source-run", f"entity/ambi/{task}-{seed}",
        "--checkpoint", str(weights), "--checkpoint-sha256", weight_hash, "--metadata-sha256", metadata_hash,
    ])
    assert json.loads(capsys.readouterr().out)["settings"] == list(expected)
    context = validate_dmc_posttanh_checkpoint(
        weights, weight_hash, metadata_hash, task=task, training_seed=seed, q10=True, step=step,
    )
    baseline = resolve_preset(MATRIX, "ablation/c8", checkpoint_context=context)
    for setting, change in expected.items():
        resolved = resolve_preset(Q10_REPLAY_MATRIX, f"ablation/{setting}", checkpoint_context=context)
        assert {k: v for k, v in resolved["evaluation"].items() if k != "default_presets"} == baseline["evaluation"]
        params = resolved["algorithm_config"]["alg_params"]
        assert params == {
            **baseline["algorithm_config"]["alg_params"], "inner_critic_batch_size": 256,
            "inner_critic_shuffled_passes": False, "inner_actor_target_tau": 0.01, **change,
        }
        cfg = _build_cfg(**params)
        assert cfg.inner_actor_lr == 0.0003 and cfg.inner_batch_size == 256
        assert cfg.inner_critic_lr == params["inner_critic_lr"]
        assert cfg.inner_tau == cfg.inner_critic_target_tau == params["inner_critic_target_tau"]
        assert cfg.inner_critic_batch_size == params["inner_critic_batch_size"]
        assert cfg.inner_critic_shuffled_passes is params["inner_critic_shuffled_passes"]
        assert not cfg.wandb and cfg.wandb_mode == "disabled"
        assert expected_workload(params) == {
            "inner_rounds": 8, "inner_model_steps": 1536 if setting == "n64" else 3072,
            "inner_critic_optimizer_steps": 64, "inner_actor_optimizer_steps": 32,
            "inner_cuda_graph_used": 1, "inner_compile_fallback": 0,
        }


TAU_SETTINGS = {
    "c8-t004": (8, 0.04), "c8-t008": (8, 0.08), "c8-t016": (8, 0.16),
    "c16-t0005": (16, 0.005), "c16-t002": (16, 0.02), "c16-t004": (16, 0.04),
}


@pytest.mark.parametrize("task,step", [("humanoid-walk", 300_000), ("humanoid-run", 1_000_000)])
@pytest.mark.parametrize("seed", [55, 56, 57])
def test_q10_tau_changes_only_target_rate_and_critic_count(checkpoint, capsys, task, step, seed):
    from tests.test_ambi_root_local_sac import _build_cfg

    # The matrix must remove the historical alias before setting the canonical tau.
    weights, weight_hash, metadata_hash = q10_checkpoint(
        checkpoint, task, seed, step=step, inner_tau=0.01, inner_critic_target_update_interval=1,
        inner_actor_lr=0.0003, inner_critic_lr=0.0003, wandb=True, wandb_mode="online",
    )
    args = ["--dmc-q10-tau", "--task", task, "--checkpoint-step", str(step)]
    main([*args, "--list-settings"])
    assert capsys.readouterr().out.splitlines() == list(TAU_SETTINGS)
    source = f"entity/ambi/{task}-{seed}"
    main([
        *args, "--preflight", "--training-seed", str(seed), "--source-run", source,
        "--checkpoint", str(weights), "--checkpoint-sha256", weight_hash, "--metadata-sha256", metadata_hash,
    ])
    assert json.loads(capsys.readouterr().out) == {
        "checkpoint_step": step, "source_run": source, "training_seed": seed, "task": task,
        "settings": list(TAU_SETTINGS),
    }
    context = validate_dmc_posttanh_checkpoint(
        weights, weight_hash, metadata_hash, task=task, training_seed=seed, q10=True, step=step,
    )
    baseline = resolve_preset(Q10_REPLAY_MATRIX, "ablation/c8", checkpoint_context=context)
    controls = {"c8-t001": (8, 0.01), "c8-t00199": (8, 0.0199), "c16-t001": (16, 0.01)}
    matrix = load_preset_matrix(Q10_TAU_MATRIX)
    assert matrix["comparisons"]["ablation"]["reference"] == "c8-t001"
    assert set(matrix["comparisons"]["ablation"]["variants"]) == set(TAU_SETTINGS) | set(controls)
    for setting, (critic, tau) in {**TAU_SETTINGS, **controls}.items():
        resolved = resolve_preset(Q10_TAU_MATRIX, f"ablation/{setting}", matrix=matrix, checkpoint_context=context)
        assert resolved["evaluation"] == {
            **baseline["evaluation"], "default_presets": [f"ablation/{name}" for name in TAU_SETTINGS],
        }
        params = resolved["algorithm_config"]["alg_params"]
        assert params == {
            **baseline["algorithm_config"]["alg_params"],
            "inner_critic_updates_per_round": critic, "inner_critic_target_tau": tau,
        }
        assert "inner_tau" not in params
        cfg = _build_cfg(**params)
        assert cfg.inner_tau == cfg.inner_critic_target_tau == tau
        assert cfg.inner_actor_target_tau == 0.01
        assert cfg.inner_critic_target_update_interval == 1
        assert cfg.inner_critic_updates_per_action == 8 * critic
        assert cfg.inner_actor_updates_per_action == 32
        assert cfg.inner_critic_batch_size == cfg.inner_batch_size == 256
        assert not cfg.inner_critic_shuffled_passes
        assert not cfg.wandb and cfg.wandb_mode == "disabled"
        assert expected_workload(params) == {
            "inner_rounds": 8, "inner_model_steps": 3072,
            "inner_critic_optimizer_steps": 8 * critic, "inner_actor_optimizer_steps": 32,
            "inner_cuda_graph_used": 1, "inner_compile_fallback": 0,
        }


@pytest.mark.parametrize("flag", ["--dmc-q10-replay", "--dmc-q10-tau"])
@pytest.mark.parametrize("task,step", [
    ("humanoid-walk", 1_000_000), ("humanoid-run", 300_000), ("humanoid-stand", 1_000_000),
])
def test_q10_critic_sweeps_reject_other_checkpoints(task, step, flag):
    with pytest.raises(SystemExit, match="2"):
        main([flag, "--task", task, "--checkpoint-step", str(step), "--list-settings"])


@pytest.mark.parametrize("setting", ["c8-t001", "c8-t00199", "c16-t001"])
def test_q10_tau_worker_cannot_rerun_controls(checkpoint, capsys, setting, tmp_path):
    weights, weight_hash, metadata_hash = q10_checkpoint(checkpoint, "humanoid-run", 55)
    with pytest.raises(SystemExit, match="2"):
        main([
            "--dmc-q10-tau", "--task", "humanoid-run", "--training-seed", "55",
            "--source-run", "entity/ambi/run", "--checkpoint", str(weights),
            "--checkpoint-sha256", weight_hash, "--metadata-sha256", metadata_hash,
            "--gpu-type", "test", "--output", str(tmp_path / "out"), "--setting", setting,
        ])
    assert "--setting must be one of" in capsys.readouterr().err


def test_walk_q10_grid_rejects_other_tasks_steps_and_sweeps():
    for extra in (["--task", "humanoid-run"], ["--task", "dog-trot"], ["--checkpoint-step", "500000"],
                  ["--dmc-q10-sweep"], ["--walk-factorial-grid"]):
        with pytest.raises(SystemExit, match="2"):
            main(["--walk-q10-grid", "--list-settings", *extra])


@pytest.mark.parametrize("flag", [
    "--dmc-q10-sweep", "--dmc-q10-horizon", "--dmc-posttanh-sweep", "--dmc-posttanh-horizon",
    "--walk-factorial-grid", "--walk-rollout-sweep",
])
def test_intermediate_checkpoint_is_exclusive_to_walk_q10_grid(flag):
    with pytest.raises(SystemExit, match="2"):
        main([flag, "--training-seed", "55", "--checkpoint-step", "300000", "--list-settings"])


@pytest.mark.parametrize("actual,requested", [(300_000, 1_000_000), (1_000_000, 300_000)])
def test_walk_q10_grid_requires_the_requested_checkpoint_step(checkpoint, actual, requested):
    weight, weight_hash, metadata_hash = q10_checkpoint(checkpoint, "humanoid-walk", 55, step=actual)
    with pytest.raises(ValueError, match=f"checkpoint at {requested:,}"):
        main([
            "--walk-q10-grid", "--preflight", "--training-seed", "55", "--source-run", "entity/ambi/walk",
            "--checkpoint", str(weight), "--checkpoint-sha256", weight_hash, "--metadata-sha256", metadata_hash,
            "--checkpoint-step", str(requested),
        ])


@pytest.mark.parametrize("overrides", [None, {"obs": "rgb"}, {"inner_batch_size": 128}, {"num_q": 5}])
def test_walk_q10_grid_rejects_incompatible_checkpoints(checkpoint, overrides):
    if overrides is not None:
        checkpoint = q10_checkpoint(checkpoint, "humanoid-walk", 55, **overrides)
    weight, weight_hash, metadata_hash = checkpoint
    with pytest.raises(ValueError, match="Q10"):
        main([
            "--walk-q10-grid", "--preflight", "--training-seed", "55", "--source-run", "entity/ambi/walk",
            "--checkpoint", str(weight), "--checkpoint-sha256", weight_hash, "--metadata-sha256", metadata_hash,
        ])


@pytest.mark.parametrize("task,seed", zip(DMC_POSTTANH_TASKS, (55, 56, 57, 55, 56, 57, 55)))
def test_dmc_posttanh_sweep_preflight_uses_saved_task_seed_and_source(checkpoint, capsys, task, seed):
    weight, weight_hash, _ = checkpoint
    sidecar = weight.with_suffix(weight.suffix + ".metadata.json")
    metadata = json.loads(sidecar.read_text())
    run = metadata["trial_run_params"]
    run["name"] = f"ambi_posttanh_outer_adapt_{task.replace('-', '_')}_seed{seed}_resume"
    run["seed"] = seed
    run["alg_params"].update({
        "num_q": 5, "inner_execution_action": "policy_sample",
        "inner_rounds": 8, "inner_rollout_horizon": 3, "inner_rollouts_per_round": 128,
    })
    metadata["experiment_params"]["env_params"]["task"] = task
    sidecar.write_text(json.dumps(metadata))
    sidecar_hash = _file_digest(sidecar)
    source = f"entity/ambi/{task}-{seed}"
    settings = ["j0", "j1", "j2", "j4", "j6", "j8", "j10", "j12",
                "c0", "c4", "c8", "c12", "a1", "a2", "a6", "a8"]
    args = ["--dmc-posttanh-sweep", "--task", task]
    main([*args, "--list-settings"])
    assert capsys.readouterr().out.splitlines() == settings
    main([
        *args, "--preflight", "--training-seed", str(seed), "--source-run", source,
        "--checkpoint", str(weight), "--checkpoint-sha256", weight_hash, "--metadata-sha256", sidecar_hash,
    ])
    assert json.loads(capsys.readouterr().out) == {
        "checkpoint_step": 1_000_000, "settings": settings, "source_run": source,
        "task": task, "training_seed": seed,
    }
    if task.startswith("humanoid-"):
        horizon_args = ["--dmc-posttanh-horizon", "--task", task]
        main([*horizon_args, "--list-settings"])
        assert capsys.readouterr().out.splitlines() == ["h1", "j8", "h5"]
        main([
            *horizon_args, "--preflight", "--training-seed", str(seed), "--source-run", source,
            "--checkpoint", str(weight), "--checkpoint-sha256", weight_hash, "--metadata-sha256", sidecar_hash,
        ])
        assert json.loads(capsys.readouterr().out)["settings"] == ["h1", "j8", "h5"]
    else:
        with pytest.raises(SystemExit, match="2"):
            main(["--dmc-posttanh-horizon", "--task", task, "--list-settings"])
    with pytest.raises(ValueError, match="SHA-256"):
        validate_dmc_posttanh_checkpoint(weight, weight_hash, "0" * 64, task=task, training_seed=seed)
    with pytest.raises(ValueError, match="post-tanh sampled"):
        validate_dmc_posttanh_checkpoint(weight, weight_hash, sidecar_hash, task=task, training_seed=seed + 1)
    run["alg_params"]["inner_execution_action"] = "mean"
    sidecar.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="post-tanh sampled"):
        validate_dmc_posttanh_checkpoint(weight, weight_hash, _file_digest(sidecar), task=task, training_seed=seed)


@pytest.mark.parametrize("step", [500_000, 1_000_000])
def test_dog_trot_preflight_matches_the_three_walk_sweeps(checkpoint, step, capsys):
    weight, weight_hash, _ = checkpoint
    metadata_path = weight.with_suffix(weight.suffix + ".metadata.json")
    metadata = json.loads(metadata_path.read_text())
    metadata["checkpoint"]["step"] = step
    metadata["trial_run_params"]["name"] = "ambi_posttanh_outer_adapt_dog_trot"
    metadata["experiment_params"]["env_params"]["task"] = "dog-trot"
    metadata_path.write_text(json.dumps(metadata))
    metadata_hash = _file_digest(metadata_path)
    dog_matrix = load_preset_matrix(DOG_TROT_MATRIX)
    walk_matrix = load_preset_matrix(MATRIX)
    walk_sweeps = walk_matrix["comparisons"]["ablation"]["variants"]
    expected = {key: value for key, value in walk_sweeps.items() if key not in {"h1", "h5"}}
    assert dog_matrix["comparisons"]["ablation"]["variants"] == expected
    assert dog_matrix["evaluation"] == walk_matrix["evaluation"]
    assert dog_matrix["shared_alg_params"] == walk_matrix["shared_alg_params"]

    main([
        "--task", "dog-trot", "--checkpoint-step", str(step), "--preflight",
        "--checkpoint", str(weight), "--checkpoint-sha256", weight_hash,
        "--metadata-sha256", metadata_hash,
    ])
    verified = json.loads(capsys.readouterr().out)
    assert verified == {
        "checkpoint_step": step,
        "settings": list(expected),
        "source_run": dog_matrix["source_run"],
    }
    wrong_step = 500_000 if step == 1_000_000 else 1_000_000
    with pytest.raises(ValueError, match="Expected the seed-55"):
        validate_checkpoint(weight, weight_hash, metadata_hash, task="dog-trot", step=wrong_step)


def test_dog_trot_factorial_selects_only_the_four_new_corners(checkpoint, capsys):
    expected = {
        "j2-c4-a4": (2, 4, 4),
        "j2-c16-a1": (2, 16, 1),
        "j8-c4-a1": (8, 4, 1),
        "j2-c4-a1": (2, 4, 1),
    }
    matrix = load_preset_matrix(DOG_TROT_FACTORIAL_MATRIX)
    axis_matrix = load_preset_matrix(DOG_TROT_MATRIX)
    assert matrix["source_run"] == axis_matrix["source_run"]
    assert matrix["shared_alg_params"] == axis_matrix["shared_alg_params"]
    assert {key: val for key, val in matrix["evaluation"].items() if key != "default_presets"} == axis_matrix["evaluation"]
    main(["--task", "dog-trot", "--factorial", "--list-settings"])
    assert capsys.readouterr().out.splitlines() == list(expected)

    weight, weight_hash, _ = checkpoint
    metadata_path = weight.with_suffix(weight.suffix + ".metadata.json")
    metadata = json.loads(metadata_path.read_text())
    metadata["trial_run_params"]["name"] = "ambi_posttanh_outer_adapt_dog_trot"
    metadata["experiment_params"]["env_params"]["task"] = "dog-trot"
    metadata_path.write_text(json.dumps(metadata))
    context = validate_checkpoint(weight, weight_hash, _file_digest(metadata_path), task="dog-trot")
    for setting, (rounds, critic, actor) in expected.items():
        resolved = resolve_preset(DOG_TROT_FACTORIAL_MATRIX, f"ablation/{setting}", checkpoint_context=context)
        params = resolved["algorithm_config"]["alg_params"]
        assert expected_workload(params) == {
            "inner_rounds": rounds,
            "inner_model_steps": rounds * 128 * 3,
            "inner_critic_optimizer_steps": rounds * critic,
            "inner_actor_optimizer_steps": rounds * actor,
            "inner_cuda_graph_used": 1,
            "inner_compile_fallback": 0,
        }

    with pytest.raises(SystemExit, match="2"):
        main(["--task", "dog-trot", "--factorial", "--checkpoint-step", "500000", "--list-settings"])


def test_dog_trot_factorial_grid_selects_only_missing_settings(checkpoint, capsys):
    saved = set(product((2, 8), (4, 16), (1, 4))) | {(4, 16, 4), (8, 8, 4), (8, 16, 2)}
    missing = sorted(set(product((2, 4, 8), (4, 8, 16), (1, 2, 4))) - saved)
    expected = {f"j{j}-c{c}-a{a}": (j, c, a) for j, c, a in missing}
    assert len(expected) == 16
    matrix = load_preset_matrix(DOG_TROT_FACTORIAL_GRID_MATRIX)
    corners = load_preset_matrix(DOG_TROT_FACTORIAL_MATRIX)
    assert matrix["source_run"] == corners["source_run"]
    assert matrix["checkpoint_contract"] == corners["checkpoint_contract"]
    assert matrix["shared_alg_params"] == corners["shared_alg_params"]
    launch_key = "default_presets"
    assert {k: v for k, v in matrix["evaluation"].items() if k != launch_key} == {
        k: v for k, v in corners["evaluation"].items() if k != launch_key
    }
    main(["--task", "dog-trot", "--factorial-grid", "--list-settings"])
    assert capsys.readouterr().out.splitlines() == list(expected)

    weight, weight_hash, _ = checkpoint
    metadata_path = weight.with_suffix(weight.suffix + ".metadata.json")
    metadata = json.loads(metadata_path.read_text())
    metadata["trial_run_params"]["name"] = "ambi_posttanh_outer_adapt_dog_trot"
    metadata["experiment_params"]["env_params"]["task"] = "dog-trot"
    metadata_path.write_text(json.dumps(metadata))
    context = validate_checkpoint(weight, weight_hash, _file_digest(metadata_path), task="dog-trot")
    for setting, (rounds, critic, actor) in expected.items():
        resolved = resolve_preset(
            DOG_TROT_FACTORIAL_GRID_MATRIX, f"ablation/{setting}", matrix=matrix, checkpoint_context=context,
        )
        params = resolved["algorithm_config"]["alg_params"]
        assert expected_workload(params) == {
            "inner_rounds": rounds,
            "inner_model_steps": rounds * 128 * 3,
            "inner_critic_optimizer_steps": rounds * critic,
            "inner_actor_optimizer_steps": rounds * actor,
            "inner_cuda_graph_used": 1,
            "inner_compile_fallback": 0,
        }
    with pytest.raises(SystemExit, match="2"):
        main(["--task", "dog-trot", "--factorial-grid", "--checkpoint-step", "500000", "--list-settings"])


@pytest.mark.parametrize("seed", [55, 56, 57])
def test_humanoid_walk_factorial_grid_pins_seed_and_preserves_protocol(checkpoint, capsys, monkeypatch, seed):
    weight, weight_hash, _ = checkpoint
    metadata_path = weight.with_suffix(weight.suffix + ".metadata.json")
    metadata = json.loads(metadata_path.read_text())
    metadata["trial_run_params"]["seed"] = seed
    if seed != 55:
        metadata["trial_run_params"]["name"] += f"_seed{seed}"
    metadata_path.write_text(json.dumps(metadata))
    sidecar_hash = _file_digest(metadata_path)
    source, _, _ = WALK_GRID_CHECKPOINTS[seed]
    matrix = load_preset_matrix(WALK_FACTORIAL_GRID_MATRIX)
    dog = load_preset_matrix(DOG_TROT_FACTORIAL_GRID_MATRIX)
    assert matrix["shared_alg_params"] == dog["shared_alg_params"]
    assert {k: v for k, v in matrix["evaluation"].items() if k != "default_presets"} == {
        k: v for k, v in dog["evaluation"].items() if k != "default_presets"
    }
    expected = {f"j{j}-c{c}-a{a}": (j, c, a) for j, c, a in product((2, 4, 8), (4, 8, 16), (1, 2, 4))}
    args = ["--task", "humanoid-walk", "--walk-factorial-grid", "--training-seed", str(seed)]
    main([*args, "--list-settings"])
    assert capsys.readouterr().out.splitlines() == list(expected)
    preflight = [
        *args, "--preflight", "--checkpoint", str(weight), "--checkpoint-sha256", weight_hash,
        "--metadata-sha256", sidecar_hash,
    ]
    with pytest.raises(SystemExit, match="2"):
        main(preflight)
    assert "must match the selected Humanoid Walk grid seed" in capsys.readouterr().err
    monkeypatch.setitem(WALK_GRID_CHECKPOINTS, seed, (source, weight_hash, sidecar_hash))
    main(preflight)
    assert json.loads(capsys.readouterr().out) == {
        "checkpoint_step": 1_000_000, "settings": list(expected), "source_run": source, "training_seed": seed,
    }
    context = validate_checkpoint(weight, weight_hash, sidecar_hash, training_seed=seed)
    for setting, (j, c, a) in expected.items():
        params = resolve_preset(
            WALK_FACTORIAL_GRID_MATRIX, f"ablation/{setting}", matrix=matrix, checkpoint_context=context,
        )["algorithm_config"]["alg_params"]
        assert expected_workload(params) == {
            "inner_rounds": j,
            "inner_model_steps": j * 128 * 3,
            "inner_critic_optimizer_steps": j * c,
            "inner_actor_optimizer_steps": j * a,
            "inner_cuda_graph_used": 1,
            "inner_compile_fallback": 0,
        }


def test_humanoid_walk_rollout_sweep_preserves_reference_and_retains_all_rollouts(checkpoint, capsys):
    context = validate_checkpoint(*checkpoint)
    rollout = load_preset_matrix(WALK_ROLLOUT_SWEEP_MATRIX)
    grid = load_preset_matrix(WALK_FACTORIAL_GRID_MATRIX)
    assert rollout["shared_alg_params"] == grid["shared_alg_params"]
    assert {k: v for k, v in rollout["evaluation"].items() if k != "default_presets"} == {
        k: v for k, v in grid["evaluation"].items() if k != "default_presets"
    }
    main(["--task", "humanoid-walk", "--walk-rollout-sweep", "--training-seed", "55", "--list-settings"])
    assert capsys.readouterr().out.splitlines() == ["n32", "n64", "n192", "n256", "n384", "n512"]
    baseline = resolve_preset(
        WALK_FACTORIAL_GRID_MATRIX, "ablation/j8-c16-a4", matrix=grid, checkpoint_context=context,
    )["algorithm_config"]["alg_params"]
    for n, capacity in ((32, 5120), (64, 5120), (128, 5120), (192, 5120),
                        (256, 12288), (384, 12288), (512, 12288)):
        params = resolve_preset(
            WALK_ROLLOUT_SWEEP_MATRIX, f"ablation/n{n}", matrix=rollout, checkpoint_context=context,
        )["algorithm_config"]["alg_params"]
        assert params == {**baseline, "inner_rollouts_per_round": n, "inner_replay_capacity": capacity}
        assert params["inner_replay_sampling"] == "with_replacement"
        assert params["inner_batch_size"] == 256
        assert expected_workload(params) == {
            "inner_rounds": 8,
            "inner_model_steps": 8 * n * 3,
            "inner_critic_optimizer_steps": 128,
            "inner_actor_optimizer_steps": 32,
            "inner_cuda_graph_used": 1,
            "inner_compile_fallback": 0,
        }
        assert 8 * n * 3 <= capacity


@pytest.mark.parametrize("matrix_path,setting,q10", [
    *product([MATRIX], ["j0", "j12", "c0", "h1", "h5"], [False, True]),
    (WALK_Q10_GRID_MATRIX, "j4-c12-a2", True),
    (Q10_REPLAY_MATRIX, "b512", True),
    (Q10_REPLAY_MATRIX, "tau199", True),
    (Q10_REPLAY_MATRIX, "shuffle", True),
    *product([Q10_TAU_MATRIX], TAU_SETTINGS, [True]),
])
def test_validation_requires_requested_workload_and_complete_stream(matrix_path, setting, checkpoint, q10):
    if q10:
        task = "humanoid-run" if matrix_path in (Q10_REPLAY_MATRIX, Q10_TAU_MATRIX) else "humanoid-walk"
        seed = 55
        checkpoint = q10_checkpoint(checkpoint, task, seed)
        context = validate_dmc_posttanh_checkpoint(*checkpoint, task=task, training_seed=seed, q10=True)
    else:
        context = validate_checkpoint(*checkpoint)
    resolved = resolve_preset(matrix_path, f"ablation/{setting}", checkpoint_context=context)
    parameters = resolved["algorithm_config"]["alg_params"]
    sampling = consecutive_protocol(resolved["evaluation"])
    episodes = [{
        "episode_index": ep, "length": 500, "return": 123.0, "environment_seed": 55,
        "controller_stream_seed": 55, "initial_observation_sha256": "1" * 64,
        "model_metrics": expected_workload(parameters),
    } for ep in range(10)]
    payload = {
        "checkpoint_sha256": checkpoint[1], "matrix_sha256": _file_digest(matrix_path),
        "deterministic_execution": True,
        "results": [{
            "selector": f"ablation/{setting}", "execution_action": "mean", "outer_state_unchanged": True,
            "outer_updates_before": 100, "outer_updates_after": 100, "controller_seed": 55,
            "episode_sampling": sampling, "episodes": episodes,
            "resolved_config": parameters.copy(), "critic_spec": {"num_q": 10 if q10 else 5}, **(
                {"execution_backend": GRAPH, "graph_replays": 5000} if setting != "j0" else {}
            ),
        }],
    }
    def validate():
        validate_result(payload, resolved, checkpoint[1], sampling, 500, matrix_path=matrix_path)

    if matrix_path in (Q10_REPLAY_MATRIX, Q10_TAU_MATRIX):
        config = payload["results"][0]["resolved_config"]
        config.update(inner_tau=parameters["inner_critic_target_tau"], inner_critic_target_update_interval=1,
                      inner_actor_lr=0.0003, inner_replay_scope="action")
        critic_steps = 8 * TAU_SETTINGS[setting][0] if matrix_path == Q10_TAU_MATRIX else 64
        critic_batch = 512 if setting == "b512" else 256
        for episode in episodes:
            episode["model_metrics"].update(
                inner_critic_target_updates=critic_steps, inner_replay_draws=critic_steps * critic_batch + 32 * 256,
            )
        for key in ("inner_replay_draws", "inner_critic_target_updates", "inner_critic_optimizer_steps"):
            episodes[-1]["model_metrics"][key] -= 1
            with pytest.raises(ValueError, match=key):
                validate()
            episodes[-1]["model_metrics"][key] += 1
        for key, wrong in (("inner_tau", 0.5), ("inner_critic_target_update_interval", 2)):
            original = config[key]
            config[key] = wrong
            with pytest.raises(ValueError, match="target schedule"):
                validate()
            config[key] = original
        for key, wrong in (("inner_critic_batch_size", 128), ("inner_critic_lr", 0.1),
                           ("inner_actor_target_tau", 0.5), ("inner_critic_updates_per_round", 1),
                           ("inner_critic_target_tau", 1.0), ("inner_critic_shuffled_passes", None)):
            config[key] = wrong
            with pytest.raises(ValueError, match=key):
                validate()
            config[key] = parameters[key]
    validate()
    if matrix_path in (WALK_Q10_GRID_MATRIX, Q10_REPLAY_MATRIX, Q10_TAU_MATRIX):
        config = payload["results"][0]["resolved_config"]
        config["inner_batch_size"] = 128
        with pytest.raises(ValueError, match="inner_batch_size"):
            validate()
        config["inner_batch_size"] = 256
    if q10:
        result = payload["results"][0]
        result["resolved_config"]["inner_q_actor_reduction"] = "mean_pair"
        with pytest.raises(ValueError, match="preserve all ten trained critic heads and Q10 reductions"):
            validate()
        result["resolved_config"]["inner_q_actor_reduction"] = "mean_all"
        result["critic_spec"]["num_q"] = 5
        with pytest.raises(ValueError, match="preserve all ten trained critic heads and Q10 reductions"):
            validate()
        result["critic_spec"]["num_q"] = 10
    episodes[-1]["model_metrics"]["inner_compile_fallback"] = 1
    with pytest.raises(ValueError, match="inner_compile_fallback"):
        validate()
