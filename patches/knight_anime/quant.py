"""NF4 quantization wiring for See-through checkpoints.

Adapted from jtydhr88/ComfyUI-See-through ``nodes.py`` (model list, NF4 repo map
and bitsandbytes-aware dtype casting):
https://github.com/jtydhr88/ComfyUI-See-through

The NF4 checkpoints are pre-quantized on the Hub - there is no on-the-fly
quantization here. ``cast_non_quantized_params`` only fixes the dtype of the
non-quantized parameters of a mixed model (bnb 4-bit linears plus bf16/fp16
rest), which is what breaks when a quantized checkpoint is loaded through a
pipeline that casts the whole module tree.
"""
import torch

NF4_REPO_MAP = {
    'layerdifforg/seethroughv0.0.2_layerdiff3d': '24yearsold/seethroughv0.0.2_layerdiff3d_nf4',
    'layerdifforg/seethroughv0.0.1_marigold': '24yearsold/seethroughv0.0.1_marigold_nf4',
    '24yearsold/seethroughv0.0.1_marigold': '24yearsold/seethroughv0.0.1_marigold_nf4',
}


def resolve_quant_repo(model, quant_mode):
    """Return the NF4 variant of ``model`` when ``quant_mode == 'nf4'``."""
    if quant_mode == 'nf4':
        return NF4_REPO_MAP.get(model, model)
    return model


def _bnb_quantized_types():
    try:
        import bitsandbytes as bnb
    except ImportError:
        return ()
    return (bnb.nn.Linear4bit, bnb.nn.Linear8bitLt)


def cast_non_quantized_params(module, dtype):
    """Cast float params/buffers to ``dtype``, leaving bitsandbytes 4/8-bit modules alone."""
    quantized = _bnb_quantized_types()
    for sub in module.modules():
        if quantized and isinstance(sub, quantized):
            continue
        for param in sub.parameters(recurse=False):
            if param.data.is_floating_point():
                param.data = param.data.to(dtype=dtype)
        for buf in sub.buffers(recurse=False):
            if buf.data.is_floating_point():
                buf.data = buf.data.to(dtype=dtype)
