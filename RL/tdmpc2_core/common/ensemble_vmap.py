"""Vectorized critic heads with ordinary ModuleList parameter ownership.

Parameters are stacked differentiably on each call. They remain owned by the
original modules, so optimizers, Polyak updates and state-dict keys are unchanged.
Custom layers, buffers, hooks, overridden instance forwards and heterogeneous
dropout modes are unsupported. Homogeneous LoRA-RL heads require explicit opt-in.
"""

import torch
import torch._dynamo
from torch import nn
from torch.nn import functional as F
from torch.nn.modules import module as module_hooks


def _layer_spec(layer, normed_linear_type, adapter=None):
    if type(layer) not in (nn.Linear, normed_linear_type):
        return None
    base = (layer.in_features, layer.out_features, layer.bias is not None)
    if type(layer) is nn.Linear:
        return (*base, None, adapter)
    if type(layer.act) not in (nn.Mish, nn.Identity) or type(layer.ln) is not nn.LayerNorm:
        return None
    if layer.dropout is not None and type(layer.dropout) is not nn.Dropout:
        return None
    dropout = layer.dropout
    norm = (tuple(layer.ln.normalized_shape), layer.ln.eps,
            layer.ln.weight is not None, layer.ln.bias is not None,
            type(layer.act) is nn.Mish,
            0.0 if dropout is None else dropout.p,
            False if dropout is None else dropout.training)
    return (*base, norm, adapter)


def _lora_layer_spec(layer, normed_linear_type):
    # LoRA depends on layers.Ensemble, so import only for the opt-in path.
    from .lora import LoRARLLinear, LoRARLNormedLinear

    if type(layer) not in (LoRARLLinear, LoRARLNormedLinear):
        return _layer_spec(layer, normed_linear_type)
    expected = nn.Linear if type(layer) is LoRARLLinear else normed_linear_type
    if type(layer.base) is not expected or layer.base.weight.requires_grad:
        return None
    return _layer_spec(layer.base, normed_linear_type, adapter=(layer.rank, layer.scaling))


def ensemble_vmap_spec(modules, normed_linear_type, *, preflight=None):
    """Return functional specifications, or None for the explicit loop path.

    This check runs before any tensor work or random draws. Exceptions from a
    supported vectorized forward propagate normally; there is no runtime retry
    that could consume extra randomness or hide numerical/backend failures.
    """
    if (len(modules) == 0 or module_hooks._global_forward_hooks
            or module_hooks._global_forward_pre_hooks or module_hooks._global_backward_hooks
            or module_hooks._global_backward_pre_hooks):
        return None
    layer_spec = _lora_layer_spec if preflight == "lora" else _layer_spec
    # Dynamo 2.3 does not retain bound-method identity while tracing. Only
    # opt-in ensembles that checked these methods eagerly may skip that check.
    check_forward = preflight is None or not torch.compiler.is_compiling()
    specifications = None
    for head in modules:
        if type(head) is not nn.Sequential or len(head) == 0:
            return None
        if tuple(head._modules) != tuple(str(index) for index in range(len(head))):
            return None
        specs = tuple(layer_spec(layer, normed_linear_type) for layer in head)
        if any(spec is None for spec in specs):
            return None
        if preflight == "lora" and not any(spec[-1] is not None for spec in specs):
            return None
        if specifications is not None and specifications != specs:
            return None
        specifications = specs
        if any(True for _ in head.buffers()):
            return None
        for module in head.modules():
            if (module._forward_hooks or module._forward_pre_hooks or module._backward_hooks
                    or module._backward_pre_hooks
                    or (check_forward and getattr(module.forward, "__func__", None) is not type(module).forward)):
                return None
    return specifications


def grouped_vmap_spec(ensembles, normed_linear_type):
    """Check whether independent ensembles can share one dense-head vmap.

    The grouping bypasses the individual ensemble wrappers, so their hooks and
    overridden forwards must be checked as well as the constituent heads.
    Selection is entirely structural and consumes no tensor RNG. Run this
    preflight eagerly and pass its result into compiled tensor regions: Dynamo
    does not preserve wrapper bound-method identity during inspection.
    """
    # Imported lazily because layers imports the ordinary vmap helpers above.
    from .layers import Ensemble

    if not ensembles:
        return None
    for ensemble in ensembles:
        if (type(ensemble) is not Ensemble or ensemble.backend != "vmap"
                or len(ensemble) == 0 or ensemble._forward_hooks
                or ensemble._forward_pre_hooks or ensemble._backward_hooks
                or ensemble._backward_pre_hooks
                or getattr(ensemble.forward, "__func__", None) is not Ensemble.forward
                or getattr(ensemble._forward_eager, "__func__", None) is not Ensemble._forward_eager
                or any(True for _ in ensemble.buffers())):
            return None
    modules = tuple(head for ensemble in ensembles for head in ensemble.modules_list)
    return ensemble_vmap_spec(modules, normed_linear_type)


def stack_parameters(modules, *, detached=False, frozen=None, out=None):
    """Stack original parameters for one forward/loss graph, never across steps.

    The optional frozen mapping contains only immutable LoRA base kernels.
    Eager geometry may reuse these tensors across several independent forwards
    in the same loss. All gradients still reach the optimizer-owned leaves.
    """
    parameter_maps = tuple(dict(head.named_parameters(remove_duplicate=False)) for head in modules)
    if out is not None:
        if not detached:
            raise ValueError("Reusable stacks must have detached parameters.")
        # These tensors can be captured as module attributes by Dynamo 2.3.
        # Refresh their contents without changing the traced storage.
        return {
            name: frozen[name] if frozen is not None and name in frozen else torch.stack(
                [mapping[name].detach() for mapping in parameter_maps], out=out.get(name),
            )
            for name in parameter_maps[0]
        }
    # stack_module_state would create unrelated leaf Parameters. Stack these
    # existing tensors instead so gradients reach every original optimizer slot.
    return {
        name: frozen[name] if frozen is not None and name in frozen else torch.stack([
            mapping[name].detach() if detached else mapping[name]
            for mapping in parameter_maps
        ], dim=0)
        for name in parameter_maps[0]
    }


def pack_frozen_ensemble(ensemble, *, out=None):
    """Snapshot the outer Q for a single solve. Never cache mutable inner Qs."""
    from .layers import NormedLinear

    spec = grouped_vmap_spec((ensemble,), NormedLinear)
    if (spec is None or ensemble._vmap_preflight != "dense"
            or any(m.training for m in ensemble.modules())):
        raise ValueError("Packed prior requires a checked dense ensemble in evaluation mode.")
    return stack_parameters(ensemble.modules_list, detached=True, out=out), spec


def packed_forward(packed, inputs):
    parameters, spec = packed
    return _tensor_mlp_vmap(parameters, inputs, spec, False)


def vectorized_forward(modules, inputs, specifications, *, head_inputs=False, detached=False, frozen=None):
    """Execute supported heads with shared inputs or independent leading heads.

    Dropout uses independent masks across heads. It has the same distribution
    as the module loop, but a different RNG order and floating-point reductions.
    """
    parameters = stack_parameters(modules, detached=detached, frozen=frozen)
    return _tensor_mlp_vmap(parameters, inputs, specifications, head_inputs)


@torch._dynamo.allow_in_graph
def _tensor_mlp_vmap(parameters, inputs, specifications, head_inputs):
    # TensorDict 0.3 monkeypatches vmap input processing with a Python context
    # manager Dynamo 2.3 cannot inline. AOTAutograd traces the tensor operations
    # behind this boundary. All tensor dependencies are explicit arguments;
    # there are no hidden module parameters, buffers, or tensor closures.
    def head_forward(params, x):
        for index, (_, _, bias, norm, adapter) in enumerate(specifications):
            prefix = str(index) + "."
            # Keep both projections low rank. Vmap batches the head GEMMs
            # without materializing B @ A or differentiating frozen kernels.
            if adapter is not None:
                _, scale = adapter
                delta = F.linear(F.linear(x, params[prefix + "lora_A"]), params[prefix + "lora_B"])
                prefix += "base."
            x = F.linear(x, params[prefix + "weight"],
                         params[prefix + "bias"] if bias else None)
            if adapter is not None:
                x = x + scale * delta
            if norm is not None:
                shape, eps, ln_weight, ln_bias, mish, dropout, training = norm
                if dropout:
                    x = F.dropout(x, p=dropout, training=training, inplace=False)
                x = F.layer_norm(
                    x, shape, params[prefix + "ln.weight"] if ln_weight else None,
                    params[prefix + "ln.bias"] if ln_bias else None, eps,
                )
                if mish:
                    x = F.mish(x, inplace=False)
        return x

    return torch.vmap(
        head_forward, in_dims=(0, 0 if head_inputs else None), randomness="different",
    )(parameters, inputs)
