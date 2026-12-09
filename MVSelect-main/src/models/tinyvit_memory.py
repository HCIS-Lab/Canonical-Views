"""Full-precision activation checkpointing for the pinned timm TinyViT.

Parameter names, input batches and all trainable layers remain unchanged.
Recomputation uses temporary BatchNorm buffers so running statistics update
once per batch, rather than again during backward.
"""
from contextlib import contextmanager, nullcontext

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint


@contextmanager
def _temporary_batchnorm_buffers(module):
    saved = []
    try:
        for child in module.modules():
            if isinstance(child, nn.modules.batchnorm._BatchNorm):
                for name in ('running_mean', 'running_var', 'num_batches_tracked'):
                    value = child._buffers.get(name)
                    if value is not None:
                        saved.append((child, name, value))
                        # Swap objects; do not mutate buffers saved by autograd.
                        child._buffers[name] = value.clone()
        yield
    finally:
        for child, name, value in saved:
            child._buffers[name] = value


def _checkpoint(module, x):
    return checkpoint(
        module, x, use_reentrant=False, preserve_rng_state=True,
        context_fn=lambda: (nullcontext(), _temporary_batchnorm_buffers(module)),
    )


def checkpointed_forward(model, x):
    import timm
    from timm.models.tiny_vit import ConvLayer, TinyVitStage

    if timm.__version__ != '0.9.16':
        raise RuntimeError('TinyViT checkpointing is validated with timm==0.9.16.')
    if not model.training or not torch.is_grad_enabled():
        return model(x)
    if model.grad_checkpointing:
        raise RuntimeError('Do not combine native timm and paper checkpointing.')
    x = _checkpoint(model.patch_embed, x)
    # Identical operations/layouts to the pinned TinyViT forward, checkpointed
    # per block to avoid retaining all intermediate attention/MLP tensors.
    for stage in model.stages:
        if isinstance(stage, TinyVitStage):
            x = _checkpoint(stage.downsample, x)
            x = x.permute(0, 2, 3, 1)
        elif not isinstance(stage, ConvLayer):
            raise TypeError('Unsupported TinyViT stage: ' + type(stage).__name__)
        for block in stage.blocks:
            x = _checkpoint(block, x)
        if isinstance(stage, TinyVitStage):
            x = x.permute(0, 3, 1, 2)
    return model.forward_head(x)
