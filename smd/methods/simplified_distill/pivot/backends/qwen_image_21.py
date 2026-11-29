# SPDX-License-Identifier: Apache-2.0
"""Qwen21 single-stream Pivot using the existing scoped backend lifecycle."""

from __future__ import annotations

import inspect

import torch

from ..common import Pivot, PivotBackend


class QwenImage21Pivot(Pivot):
    @staticmethod
    def _collect_all_blocks(transformer):
        return list(transformer.transformer_blocks)

    def forward(self, hidden_states, block_kwargs, temb, target_tokens):
        for block in self.blocks:
            hidden_states = block(hidden_states=hidden_states, **block_kwargs)
        hidden_states = self.norm_out(hidden_states, temb, block_kwargs.get("target_token_mask"))
        return self.proj_out(hidden_states)[:, -target_tokens:]


class _Handles:
    def __init__(self, *handles):
        self.handles = handles

    def remove(self):
        for handle in self.handles:
            handle.remove()


class QwenImage21PivotBackend(PivotBackend):
    def get_transformer(self, net):
        return net.transformer

    def enumerate_blocks(self, net):
        return list(net.transformer.transformer_blocks)

    def build_pivot(self, net, split_k, n_grid, proj_out_init_mode="copy", proj_out_init_plan=None):
        return QwenImage21Pivot(
            net.transformer, split_k, n_grid,
            proj_out_init_mode=proj_out_init_mode, proj_out_init_plan=proj_out_init_plan,
        )

    def register_hook(self, net, block, capture_store):
        local = {}

        def capture_time(module, args, output):
            local["temb"] = output

        def capture_block(module, args, kwargs, output):
            signature_module = module
            while hasattr(signature_module, "_checkpoint_wrapped_module"):
                signature_module = signature_module._checkpoint_wrapped_module
            bound = inspect.signature(signature_module.forward).bind(*args, **kwargs)
            inputs = dict(bound.arguments)
            inputs.pop("hidden_states")
            if inputs.get("kv_cache_mode") or inputs.get("layer_cache") is not None:
                raise ValueError("Pivot capture cannot consume a native inference KV cache.")
            mask = inputs.get("target_token_mask")
            # Native causal mode marks only target-image positions. Noncausal
            # mode has no such mask and is intentionally not guessed.
            if mask is None:
                raise NotImplementedError("Qwen21 Pivot requires native causal_condition=True.")
            capture_store.clear()
            capture_store.update(
                hidden_states=output, block_kwargs=inputs, temb=local["temb"],
                target_tokens=int(mask.sum().item()),
            )

        time_handle = net.transformer.time_text_embed.register_forward_hook(capture_time)
        try:
            block_handle = block.register_forward_hook(capture_block, with_kwargs=True)
        except Exception:
            time_handle.remove()
            raise
        return _Handles(block_handle, time_handle)

    def decode(self, pivot, hook_data):
        return pivot(**hook_data)

    def unpack_to_spatial(self, net, tokens, input_shape):
        return net._unpack_latents(tokens, *input_shape[-2:])

    def rerun_output_layer(self, net, hook_data, split_k):
        blocks = self.enumerate_blocks(net)
        pos = split_k if split_k >= 0 else len(blocks) + split_k
        hidden = hook_data["hidden_states"]
        kwargs = hook_data["block_kwargs"]
        for block in blocks[pos + 1:]:
            hidden = block(hidden_states=hidden, **kwargs)
        hidden = net.transformer.norm_out(hidden, hook_data["temb"], kwargs.get("target_token_mask"))
        return net.transformer.proj_out(hidden)[:, -hook_data["target_tokens"]:]
