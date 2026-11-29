# SPDX-License-Identifier: Apache-2.0
"""MOSS joint image/text sequence capture and native modulated output head."""

import copy
from contextlib import ExitStack, contextmanager
from types import SimpleNamespace

import torch
from torch.distributed.fsdp import fully_shard

from smd.networks.MOSSImage.network import native_fsdp_options
from smd.networks.MOSSImage.pipeline_moss_image import _Block
from smd.utils.distributed.fsdp import apply_fsdp_checkpointing

from ..common import Pivot, PivotBackend, PivotCapture


class MOSSImagePivot(Pivot):
    _smd_custom_fully_shard = True
    @staticmethod
    def _collect_all_blocks(transformer):
        return list(transformer.layers)

    def __init__(self, transformer, split_k, n_grid, **kwargs):
        source = SimpleNamespace(
            layers=transformer.layers,
            norm_out=transformer.final_norm_video,
            proj_out=transformer.final_linear_video,
        )
        super().__init__(source, split_k, n_grid, **kwargs)
        self.video_head_modulation = copy.deepcopy(transformer.video_head_modulation)

    def forward(self, samples):
        outputs = []
        for sample in samples:
            hidden_states = sample["hidden_states"]
            for block in self.blocks:
                hidden_states = block(hidden_states, sample["rope"], sample["modulation"])
            time = sample["time"]
            head = self.video_head_modulation(time).reshape(time.shape[0], 2, -1)
            image_tokens = sample["height"] * sample["width"]
            video = self.norm_out(hidden_states[:, :image_tokens].to(self.norm_out.weight.dtype))
            video = video * (1 + head[:, 1, None]) + head[:, 0, None]
            outputs.append(self.proj_out(video.to(self.proj_out.weight.dtype)))
        return torch.cat(outputs, dim=0)

    def fully_shard(self, **kwargs):
        kwargs = native_fsdp_options(kwargs)
        apply_fsdp_checkpointing(self, check_fn=lambda block: isinstance(block, _Block))
        for block in self.blocks:
            fully_shard(block, **kwargs)
        fully_shard(self, **kwargs)


class _Handles:
    def __init__(self, handles):
        self.handles = handles

    def remove(self):
        for handle in reversed(self.handles):
            handle.remove()


class _MOSSBatchCapture(PivotCapture):
    @property
    def result(self):
        if self.fired == 0:
            return super().result
        expected = self.store.get("batch_size")
        samples = self.store.get("samples", ())
        calls = self.store.get("expected_capture_calls")
        if type(expected) is not int or expected < 1 or self.fired != calls or len(samples) != expected:
            raise RuntimeError("MOSS Pivot capture must cover exactly one batched or serial-reference transformer forward.")
        return {"samples": tuple(samples)}


class MOSSImagePivotBackend(PivotBackend):
    def get_transformer(self, net):
        return net.transformer

    def enumerate_blocks(self, net):
        return list(net.transformer.layers)

    def build_pivot(self, net, split_k, n_grid, proj_out_init_mode="copy", proj_out_init_plan=None):
        return MOSSImagePivot(
            net.transformer, split_k, n_grid, proj_out_init_mode=proj_out_init_mode,
            proj_out_init_plan=proj_out_init_plan,
        )

    def register_hook(self, net, block, capture_store):
        transformer = net.transformer

        def geometry(_module, args, kwargs):
            latent = args[0] if args else kwargs["hidden_states"]
            if "batch_size" in capture_store:
                raise RuntimeError("MOSS Pivot capture requires exactly one student transformer forward.")
            capture_store["batch_size"] = latent.shape[0]
            capture_store["samples"] = []
            capture_store["height"], capture_store["width"] = latent.shape[-2:]
            embeds = args[2] if len(args) > 2 else kwargs["encoder_hidden_states"]
            mask = args[3] if len(args) > 3 else kwargs.get("encoder_attention_mask")
            lengths = [embeds.shape[1]] * latent.shape[0] if mask is None else mask.bool().sum(-1).tolist()
            capture_store["text_lengths"] = lengths
            serial = kwargs.get("serial_reference")
            serial = transformer.use_serial_reference if serial is None else bool(serial)
            capture_store["expected_capture_calls"] = latent.shape[0] if serial else 1

        def time_input(_module, args):
            if "time" in capture_store:
                raise RuntimeError("MOSS Pivot capture received duplicate time inputs.")
            if args[0].shape[0] != capture_store["batch_size"]:
                raise RuntimeError("MOSS Pivot time batch differs from the latent batch.")
            capture_store["time"] = args[0]

        def capture(_module, args, kwargs, output):
            index = len(capture_store["samples"])
            if index >= capture_store["batch_size"] or "time" not in capture_store:
                raise RuntimeError("MOSS Pivot split-block capture count/order is invalid.")
            rope = args[1] if len(args) > 1 else kwargs["rope"]
            modulation = args[2] if len(args) > 2 else kwargs["modulation"]
            image_tokens = capture_store["height"] * capture_store["width"]
            if output.shape[0] not in (1, capture_store["batch_size"]) or index + output.shape[0] > capture_store["batch_size"]:
                raise RuntimeError("MOSS Pivot split-block batch size is invalid.")
            for local in range(output.shape[0]):
                member = index + local
                length = image_tokens + capture_store["text_lengths"][member]
                capture_store["samples"].append({
                    "hidden_states": output[local:local + 1, :length],
                    "rope": rope[local:local + 1, :length],
                    "modulation": modulation[local:local + 1],
                    "time": capture_store["time"][member:member + 1],
                    "height": capture_store["height"],
                    "width": capture_store["width"],
                })

        return _Handles([
            transformer.register_forward_pre_hook(geometry, with_kwargs=True),
            transformer.video_head_modulation.register_forward_pre_hook(time_input),
            block.register_forward_hook(capture, with_kwargs=True),
        ])

    @contextmanager
    def capture_pivot_features(self, net, split_k):
        block, _ = self._resolve_split_block(net, split_k)
        capture = _MOSSBatchCapture()
        with ExitStack() as stack:
            stack.callback(capture.store.clear)
            payload_handle = self.register_hook(net, block, capture.store)
            stack.callback(payload_handle.remove)
            count_handle = block.register_forward_hook(lambda _module, *_args: capture._mark_fired())
            stack.callback(count_handle.remove)
            yield capture

    def decode(self, pivot, hook_data):
        return pivot(**hook_data)

    def unpack_to_spatial(self, net, tokens, input_shape):
        height, width = input_shape[-2:]
        if tokens.shape[1] != height * width:
            raise ValueError("MOSS Pivot token count does not match its latent geometry.")
        return tokens.transpose(1, 2).reshape(tokens.shape[0], tokens.shape[2], height, width)
