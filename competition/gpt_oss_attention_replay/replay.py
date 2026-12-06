"""Experimental replay of a two-output attention call inside one reentrant checkpoint frame."""

import torch
from torch.autograd.graph import get_gradient_edge, saved_tensors_hooks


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
            raise ValueError("Replay prototype requires distinct Q/K/V storage")

        def pack(tensor):
            storage = tensor.untyped_storage()
            index = pointers.get(storage.data_ptr())
            if index is None:
                self.retained_storages[storage.data_ptr()] = storage.nbytes()
                return tensor.detach()
            return index, tensor.shape, tensor.stride(), tensor.storage_offset()

        def unpack(saved):
            if isinstance(saved, torch.Tensor):
                return saved
            index, shape, stride, offset = saved
            return self.inputs[index].as_strided(shape, stride, offset)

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
