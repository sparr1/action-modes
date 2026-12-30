"""Adapt the two single-task state-dict layouts of the pinned TD-MPC2 release."""

import torch


# The Humanoid seed-3 files store Linear and LayerNorm as separate Sequential
# children. Their last dynamics normalization is outside the nested MLP.
_SEQUENTIAL = {
    "_encoder.state": ("1", "2", "4", "5"),
    "_dynamics": ("0.0", "0.1", "0.3", "0.4", "0.6", "1"),
    "_reward": ("0", "1", "3", "4", "6"),
    "_pi": ("0", "1", "3", "4", "6"),
}
_NAMED = ("0", "0.ln", "1", "1.ln", "2", "2.ln")
_ARCHITECTURE = (
    "num_enc_layers", "enc_dim", "mlp_dim", "latent_dim", "num_q",
    "dropout", "simnorm_dim", "num_bins", "vmin", "vmax",
)


def _release_keys(sequential):
    """Map raw keys to the named, stacked-ensemble format expected by agent.load."""
    keys = {}
    for module, children in _SEQUENTIAL.items():
        for legacy, named in zip(children, _NAMED):
            source = legacy if sequential else named
            for field in ("weight", "bias"):
                keys[f"{module}.{source}.{field}"] = f"{module}.{named}.{field}"
    # Both layouts store stacked online and target critics as ParameterLists.
    # Each head contains two Linear/LayerNorm pairs and a final Linear.
    for source, dest in (("_Qs.params", "_Qs.params"), ("_target_Qs.params", "_target_Qs_params")):
        for index in range(10):
            field = ("weight", "bias", "ln.weight", "ln.bias")[index % 4]
            keys[f"{source}.{index}"] = f"{dest}.{index // 4}.{field}"
    return keys


def load_release(agent, path, task, replica):
    """Load a SHA-verified release file into a fresh single-task TD-MPC2 agent."""
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or set(payload) != {"metadata", "model"}:
        raise ValueError("Expected a TD-MPC2 single-task release file")
    metadata = payload["metadata"]
    expected = {"algorithm": "tdmpc2", "task": task, "seed": replica}
    expected.update({field: getattr(agent.cfg, field) for field in _ARCHITECTURE})
    if not isinstance(metadata, dict) or any(metadata.get(k) != v for k, v in expected.items()):
        raise ValueError(f"TD-MPC2 metadata mismatch for {task}, replica {replica}")
    raw = payload["model"]
    if not isinstance(raw, dict):
        raise ValueError("Expected a TD-MPC2 model dictionary")
    keys = _release_keys(sequential="_encoder.state.0.weight" not in raw)
    if set(raw) != set(keys):
        raise ValueError(f"Unexpected TD-MPC2 release keys: {sorted(set(raw) ^ set(keys))}")
    state = {}
    for key, name in keys.items():
        value = raw[key]
        if not isinstance(value, torch.Tensor) or value.dtype != torch.float32 or not torch.isfinite(value).all():
            raise ValueError(f"Invalid TD-MPC2 tensor {key}")
        state[name] = value
    # These nonlearned constants were absent from the legacy state dictionaries.
    # agent.load performs the port's shape and complete-key preflight and splits
    # the two critic stacks into individual heads.
    for key in ("log_std_min", "log_std_dif"):
        state[key] = getattr(agent.model, key)
    agent.load({"model": state})
    return metadata
