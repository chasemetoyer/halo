"""Experimental replay of a two-output attention call inside one reentrant checkpoint frame."""

import functools
from contextvars import ContextVar

import torch
from torch.autograd.graph import get_gradient_edge, saved_tensors_hooks
from torch.nn.attention.flex_attention import AuxOutput
from transformers.integrations import flex_attention as hf_flex

from halo.models.gradient_checkpointing import active_recompute_scope


class _InputEdge(torch.autograd.Function):
    @staticmethod
    def forward(ctx, tensor, anchor):
        return tensor.detach()

    @staticmethod
    def backward(ctx, gradient):
        raise RuntimeError("Replay VJP traversed past the captured attention input")


class _Replay(torch.autograd.Function):
    @staticmethod
    def forward(ctx, frame, *inputs):
        ctx.frame = frame
        ctx.save_for_backward(*inputs)
        return tuple(tensor.detach() for tensor in frame.outputs)

    @staticmethod
    def backward(ctx, *gradients):
        frame = ctx.frame
        ctx.frame = None
        frame.inputs.extend(ctx.saved_tensors)
        try:
            result = torch.autograd.grad(frame.outputs, frame.edges, gradients)
        finally:
            frame.inputs.clear()
        return None, *result


class AttentionFrame:
    """One attention invocation. The caller supplies identical inputs during recompute."""

    def __init__(self):
        self.inputs = []
        self.outputs = ()
        self.edges = ()
        self.retained_storages = {}

    def capture(self, attention, *inputs):
        pointers = {tensor.untyped_storage().data_ptr(): i for i, tensor in enumerate(inputs)}
        if len(pointers) != len(inputs):
            raise ValueError(
                "Attention replay requires distinct Q/K/V storage; disable replay for aliased projections"
            )

        retained = self.retained_storages
        replay_inputs = self.inputs

        def pack(tensor):
            storage = tensor.untyped_storage()
            index = pointers.get(storage.data_ptr())
            if index is None:
                retained[storage.data_ptr()] = storage.nbytes()
                return tensor.detach()
            return index, tensor.shape, tensor.stride(), tensor.storage_offset()

        def unpack(saved):
            if isinstance(saved, torch.Tensor):
                return saved
            index, shape, stride, offset = saved
            return replay_inputs[index].as_strided(shape, stride, offset)

        with torch.enable_grad():
            anchor = inputs[0].new_empty((), requires_grad=True)
            proxies = [_InputEdge.apply(tensor.detach(), anchor) for tensor in inputs]
            self.edges = tuple(get_gradient_edge(tensor) for tensor in proxies)
            with saved_tensors_hooks(pack, unpack):
                self.outputs = tuple(attention(*proxies))
        for output in self.outputs:
            storage = output.untyped_storage()
            self.retained_storages[storage.data_ptr()] = storage.nbytes()
        return tuple(tensor.detach() for tensor in self.outputs)

    def replay(self, *inputs):
        return _Replay.apply(self, *inputs)


# Active only in the selected model instance's full-attention module on this thread.
_active_frame = ContextVar("gpt_oss_attention_frame", default=None)


def patch_flex_dispatch():
    original = hf_flex.compile_friendly_flex_attention
    if getattr(original, "_halo_attention_replay", False):
        return

    @functools.wraps(original)
    def dispatch(q, k, v, **kwargs):
        state = _active_frame.get()
        if state is None:
            return original(q, k, v, **kwargs)
        frame, recompute, owner = state

        def attention(*inputs):
            out, aux = original(*inputs, **kwargs)
            return out, aux.lse

        if recompute:
            out, lse = frame.replay(q, k, v)
            owner._halo_attention_replay_count += 1
        else:
            out, lse = frame.capture(attention, q, k, v)
            owner._halo_attention_capture_count += 1
            owner._halo_attention_replay_bytes = sum(frame.retained_storages.values())
        return out, AuxOutput(lse=lse)

    dispatch._halo_attention_replay = True
    hf_flex.compile_friendly_flex_attention = dispatch


def install_full_attention_replay(module):
    """Install on one live-sink full-attention module at model setup."""
    original = module.forward
    if getattr(original, "_halo_attention_replay", False):
        return
    module._halo_attention_capture_count = 0
    module._halo_attention_replay_enabled = True
    module._halo_attention_replay_count = 0
    module._halo_attention_replay_bytes = 0
    patch_flex_dispatch()

    @functools.wraps(original)
    def forward(hidden_states, *args, **kwargs):
        if not module._halo_attention_replay_enabled:
            return original(hidden_states, *args, **kwargs)
        scope = active_recompute_scope()
        if (
            scope is None
            or not scope.grad_enabled
            or not module.training
            or module.sinks.requires_grad
            or hidden_states.dtype != torch.bfloat16
            or not hidden_states.is_cuda
            or kwargs.get("cache") is not None
            or kwargs.get("past_key_values") is not None
            or len(args) > 2
            or module.attention_dropout != 0.0
            or (not scope.is_recompute and torch.is_grad_enabled())
        ):
            return original(hidden_states, *args, **kwargs)
        if scope.is_recompute:
            slot = scope.find_slot(module, "full_attention")
            if slot is None:
                return original(hidden_states, *args, **kwargs)
        else:
            slot = scope.slot(module, "full_attention")
            slot["frame"] = AttentionFrame()
        token = _active_frame.set((slot["frame"], scope.is_recompute, module))
        try:
            return original(hidden_states, *args, **kwargs)
        finally:
            _active_frame.reset(token)

    forward._halo_attention_replay = True
    module.forward = forward


def attention_replay_stats(model):
    """Read cumulative frame counts and last-capture payload per installed layer."""
    return {
        name: {
            "captured": module._halo_attention_capture_count,
            "replayed": module._halo_attention_replay_count,
            "bytes": module._halo_attention_replay_bytes,
        }
        for name, module in model.named_modules()
        if hasattr(module, "_halo_attention_capture_count")
    }
