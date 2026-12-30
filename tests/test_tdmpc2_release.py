"""Conversion tests without network access or bundled model files."""

from types import SimpleNamespace

import pytest
import torch

from RL.TDMPC2 import _DEFAULTS
from RL.tdmpc2_core.agent import TDMPC2
from slurm.tdmpc2_release import load_release


def _agent():
    cfg = dict(_DEFAULTS)
    cfg.update(device="cpu", obs_shape={"state": (7,)}, action_dim=3,
               multitask=False, episode_length=500, num_q=2, latent_dim=16,
               enc_dim=8, mlp_dim=16, num_bins=11, bin_size=2.0)
    return TDMPC2(SimpleNamespace(**cfg))


def _release(agent, sequential):
    # Produce distinctive tensors for every layer, including the target critics.
    with torch.no_grad():
        for i, p in enumerate(agent.model.parameters()):
            p.fill_(i + 0.25)
    model = agent.model
    raw = {}
    for prefix, module, children in (
        ("_encoder.state", model._encoder["state"], ["1", "2", "4", "5"]),
        ("_dynamics", model._dynamics, ["0.0", "0.1", "0.3", "0.4", "0.6", "1"]),
        ("_reward", model._reward, ["0", "1", "3", "4", "6"]),
        ("_pi", model._pi, ["0", "1", "3", "4", "6"]),
    ):
        if sequential:
            names = [f"{i}.{s}" for i in children for s in ("weight", "bias")]
        else:
            names = list(module.state_dict())
        for name, param in zip(names, module.parameters(), strict=True):
            raw[f"{prefix}.{name}"] = param.detach()
    for name, ensemble in (("_Qs", model._Qs), ("_target_Qs", model._target_Qs)):
        for i, params in enumerate(zip(*(head.parameters() for head in ensemble))):
            raw[f"{name}.params.{i}"] = torch.stack(params).detach()
    meta = {"task": "humanoid-run", "seed": 3, "algorithm": "tdmpc2"}
    for k in ("num_enc_layers", "enc_dim", "mlp_dim", "latent_dim", "num_q",
              "dropout", "simnorm_dim", "num_bins", "vmin", "vmax"):
        meta[k] = getattr(agent.cfg, k)
    return {"metadata": meta, "model": raw}


@pytest.mark.parametrize("sequential", [False, True])
def test_both_release_formats_restore_every_head_and_layer(tmp_path, sequential):
    source, dest = _agent(), _agent()
    payload = _release(source, sequential)
    path = tmp_path / "release.pt"
    torch.save(payload, path)
    assert load_release(dest, path, "humanoid-run", 3) == payload["metadata"]
    for name, param in source.model.state_dict().items():
        assert torch.equal(param, dest.model.state_dict()[name]), name


@pytest.mark.parametrize("bad", ["task", "seed", "num_q", "missing", "extra", "shape", "nan"])
def test_preflight_rejects_invalid_weight_before_mutation(tmp_path, bad):
    payload = _release(_agent(), True)
    raw = payload["model"]
    if bad == "missing":
        raw.pop("_target_Qs.params.0")
    elif bad == "extra":
        raw["other"] = torch.ones(1)
    elif bad == "shape":
        raw["_Qs.params.2"] = raw["_Qs.params.2"][:, :1]
    elif bad == "nan":
        raw["_pi.6.bias"][0] = float("nan")
    else:
        payload["metadata"][bad] = "wrong"
    path = tmp_path / "invalid.pt"
    torch.save(payload, path)
    dest = _agent()
    before = {k: v.clone() for k, v in dest.model.state_dict().items()}
    with pytest.raises(ValueError):
        load_release(dest, path, "humanoid-run", 3)
    for k, v in dest.model.state_dict().items():
        assert torch.equal(v, before[k]), k
