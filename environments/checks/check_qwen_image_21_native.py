# SPDX-License-Identifier: Apache-2.0
"""Actual pinned native CPU modules with tiny random weights, NOT pretrained parity."""

from __future__ import annotations

import copy
import inspect
from pathlib import Path
import sys
import types
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch
from diffusers import (
    AutoencoderKLQwenImage21, FlowMatchEulerDiscreteScheduler, QwenImage21Transformer2DModel,
)
from diffusers.pipelines.qwenimage21.pipeline_qwenimage21 import QwenImage21Pipeline
from diffusers.models.transformers.transformer_qwenimage21 import QwenImage21KVCache

from smd.methods.simplified_distill.pivot.backends.qwen_image_21 import QwenImage21PivotBackend
from smd.networks.QwenImage21.conditioning import QwenImage21Conditioning, QwenImage21VAE, merge_conditions
from smd.networks.QwenImage21.network import QwenImage21


def model(causal_condition=True, num_layers=3):
    return QwenImage21Transformer2DModel(
        num_layers=num_layers, num_attention_heads=2, attention_head_dim=8,
        context_in_dim=8, axes_dims_rope=(2, 2, 4), mlp_ratio=2,
        causal_condition=causal_condition,
    )


def condition(sources=()):
    slots = sum(source.shape[-2] * source.shape[-1] for source in sources) // 4
    mask = torch.zeros(1, 3 + slots, dtype=torch.bool)
    mask[:, 3:] = True
    return dict(
        cond=(torch.randn(1, 3 + slots, 8), None),
        image_pad_mask=mask, source_latents=sources,
    )


def scheduler():
    return FlowMatchEulerDiscreteScheduler(
        base_image_seq_len=256, base_shift=0.5,
        max_image_seq_len=8192, max_shift=0.9,
        use_dynamic_shifting=True, time_shift_type="exponential", shift_terminal=0.02,
    )


class ActualNativeCPU(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        torch.set_num_threads(2)
        self.native = model()
        self.net = QwenImage21(transformer=self.native, disable_grad_ckpt=True)

    def test_native_default_causal_condition_is_true(self):
        parameter = inspect.signature(QwenImage21Transformer2DModel.__init__).parameters["causal_condition"]
        self.assertIs(parameter.default, True)
        self.assertTrue(self.native.config.causal_condition)
        self.assertEqual(type(self.native.transformer_blocks[0].attn.processor).__name__, "QwenImage21AttnProcessor")
        self.assertEqual(inspect.signature(QwenImage21.sample).parameters["num_steps"].default, 40)
        self.assertEqual(inspect.signature(QwenImage21Pipeline.__call__).parameters["num_inference_steps"].default, 40)

    def test_actual_t2i_forward_and_native_flatten(self):
        x = torch.randn(1, 64, 4, 4)
        packed = QwenImage21Pipeline._pack_latents(x, 1, 64, 4, 4)
        torch.testing.assert_close(self.net._pack_latents(x), packed, rtol=0, atol=0)
        c, t = condition(), torch.tensor([0.5])
        reference = self.native(**self.net.native_inputs(x, t, c))[0][:, -16:]
        actual = self.net(x, t, c)
        torch.testing.assert_close(actual, self.net._unpack_latents(reference, 4, 4), rtol=0, atol=0)

    def test_actual_two_source_editing_forward(self):
        c = condition((torch.randn(1, 64, 2, 4), torch.randn(1, 64, 4, 2)))
        x = torch.randn(1, 64, 4, 4)
        result = self.net(x, torch.tensor([0.4]), c)
        self.assertEqual(result.shape, x.shape)
        self.assertTrue(torch.isfinite(result).all())

    def test_native_microfour_forward_and_full_32_layer_pivot_match_individuals(self):
        net = QwenImage21(transformer=model(num_layers=32), disable_grad_ckpt=True)
        conditions = [
            condition((torch.randn(1, 64, 2, 4, requires_grad=True),
                       torch.randn(1, 64, 4, 2, requires_grad=True)))
            for _ in range(4)
        ]
        merged = merge_conditions(conditions)
        x = torch.randn(4, 64, 4, 4, requires_grad=True)
        t = torch.tensor([0.2, 0.4, 0.6, 0.8])
        backend = QwenImage21PivotBackend()
        pivot = backend.build_pivot(net, -4, 2)
        self.assertEqual(len(pivot.blocks), 3)
        batches = []
        handle = net.transformer.register_forward_pre_hook(
            lambda module, args, kwargs: batches.append(kwargs["hidden_states"].shape[0]), with_kwargs=True
        )
        try:
            with backend.capture_pivot_features(net, -4) as capture:
                actual = net(x, t, merged)
                actual_pivot = backend.decode(pivot, capture.result)
                rerun = backend.rerun_output_layer(net, capture.result, -4)
            self.assertEqual(batches, [4])
        finally:
            handle.remove()
        torch.testing.assert_close(rerun, net._pack_latents(actual), rtol=2e-5, atol=2e-6)
        expected, expected_pivot = [], []
        with torch.no_grad():
            for index, item in enumerate(conditions):
                with backend.capture_pivot_features(net, -4) as single:
                    expected.append(net(x[index:index + 1], t[index:index + 1], item))
                    expected_pivot.append(backend.decode(pivot, single.result))
        torch.testing.assert_close(actual, torch.cat(expected), rtol=2e-5, atol=2e-6)
        torch.testing.assert_close(actual_pivot, torch.cat(expected_pivot), rtol=2e-5, atol=2e-6)
        (actual.square().mean() + actual_pivot.square().mean()).backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertTrue((x.grad.flatten(1).abs().sum(1) > 0).all())
        for item in conditions:
            for source in item["source_latents"]:
                self.assertGreater(float(source.grad.abs().sum()), 0)
        self.assertGreater(float(pivot.proj_out.weight.grad.abs().sum()), 0)

    def test_native_variable_text_batch_padding_masks_and_sample_isolation(self):
        conditions = []
        for length in (3, 5, 6, 8):
            item = condition((torch.randn(1, 64, 2, 2), torch.randn(1, 64, 2, 4)))
            embed, _ = item["cond"]
            item["cond"] = (torch.cat([embed, torch.randn(1, length - 3, 8)], dim=1), None)
            item["image_pad_mask"] = torch.nn.functional.pad(item["image_pad_mask"], (0, length - 3))
            conditions.append(item)
        merged = merge_conditions(conditions)
        x, t = torch.randn(4, 64, 4, 4), torch.tensor([0.1, 0.3, 0.5, 0.7])
        self.assertEqual(merged["cond"][1].sum(1).tolist(), [6, 8, 9, 11])
        with torch.no_grad():
            actual = self.net(x, t, merged)
            individual = []
            # Native shared RoPE places the target after padded text. Compare
            # identical padded layouts, not an unpadded real-weight parity claim.
            for index in range(4):
                sample = dict(
                    cond=tuple(value[index:index + 1] for value in merged["cond"]),
                    image_pad_mask=merged["image_pad_mask"][index:index + 1],
                    source_latents=tuple(source[index:index + 1] for source in merged["source_latents"]),
                )
                individual.append(self.net(x[index:index + 1], t[index:index + 1], sample))
            torch.testing.assert_close(actual, torch.cat(individual), rtol=2e-5, atol=2e-6)
            poisoned = copy.deepcopy(merged)
            poisoned["cond"][0][~poisoned["cond"][1]] = 10000
            torch.testing.assert_close(actual, self.net(x, t, poisoned), rtol=0, atol=0)
            poisoned["source_latents"][0][1].add_(100)
            changed = self.net(x, t, poisoned)
            torch.testing.assert_close(actual[[0, 2, 3]], changed[[0, 2, 3]], rtol=0, atol=0)
            self.assertGreater(float((actual[1] - changed[1]).abs().max()), 0)

    def test_native_t2i_micro_six_has_no_fixed_four_sample_limit(self):
        conditions = [condition() for _ in range(6)]
        merged = merge_conditions(conditions, require_equal_sequence_length=True)
        self.assertIsNone(merged["cond"][1])
        x = torch.randn(6, 64, 4, 4, requires_grad=True)
        t = torch.linspace(0.1, 0.9, 6)
        result = self.net(x, t, merged)
        with torch.no_grad():
            expected = torch.cat([
                self.net(x[index:index + 1], t[index:index + 1], item)
                for index, item in enumerate(conditions)
            ])
        torch.testing.assert_close(result, expected, rtol=2e-5, atol=2e-6)
        result.square().mean().backward()
        self.assertTrue((x.grad.flatten(1).abs().sum(1) > 0).all())

    def test_existing_lora_injection_matches_native_ffn_modules(self):
        self.net.use_lora = True
        self.net.lora_rank = self.net.lora_alpha = 2
        self.net.attach_lora()
        self.net(torch.randn(1, 64, 4, 4), torch.tensor([0.4]), condition()).square().mean().backward()
        gradients = [
            parameter.grad for name, parameter in self.native.named_parameters()
            if "lora_B" in name and parameter.grad is not None
        ]
        self.assertTrue(gradients)
        self.assertGreater(sum(float(value.abs().sum()) for value in gradients), 0)

    def test_actual_reverse_tied_teacher_excludes_live_student_adapters(self):
        from smd.utils.distributed.tie_weights import reverse_tie_frozen_base

        teacher = copy.deepcopy(self.native)
        self.net.use_lora = True
        self.net.lora_rank = self.net.lora_alpha = 2
        self.net.attach_lora()
        for name, value in self.native.named_parameters():
            value.requires_grad_("lora_" in name)
        result = reverse_tie_frozen_base(teacher, self.native)
        teacher.eval().requires_grad_(False)
        student_ids = {id(value) for value in self.native.parameters() if not value.requires_grad}
        self.assertTrue(all(id(value) in student_ids for value in teacher.parameters()))
        self.assertFalse(result.independent_params)
        self.assertFalse(any("lora_" in name for name, _ in teacher.named_parameters()))
        x, t, c = torch.randn(1, 64, 4, 4), torch.tensor([0.5]), condition()
        inputs = self.net.native_inputs(x, t, c)
        buffers = {name: value.clone() for name, value in teacher.named_buffers()}
        rotary = [value.clone() for value in teacher.pos_embed.freqs]
        with torch.no_grad():
            before = teacher(**inputs)[0].clone()
            for name, value in self.native.named_parameters():
                if "lora_B" in name:
                    value.add_(0.01)
            after = teacher(**inputs)[0]
        torch.testing.assert_close(before, after, rtol=0, atol=0)
        prediction = self.net(x, t, c)
        self.assertGreater(float((prediction - self.net._unpack_latents(before[:, -16:], 4, 4)).abs().max()), 0)
        prediction.square().mean().backward()
        self.assertTrue(all(value.grad is None for value in teacher.parameters()))
        self.assertTrue(any(value.grad is not None for value in self.native.parameters() if value.requires_grad))
        for name, value in teacher.named_buffers():
            torch.testing.assert_close(value, buffers[name], rtol=0, atol=0)
        for value, original in zip(teacher.pos_embed.freqs, rotary):
            torch.testing.assert_close(value, original, rtol=0, atol=0)

    def test_reverse_tie_checkpoint_recompute_preserves_student_and_pivot_gradients(self):
        from smd.utils.distributed.tie_weights import reverse_tie_frozen_base
        from smd.utils.distributed.fsdp import apply_fsdp_checkpointing

        teacher = copy.deepcopy(self.native).eval().requires_grad_(False)
        self.net.use_lora = True
        self.net.lora_rank = self.net.lora_alpha = 2
        self.net.attach_lora()
        for name, value in self.native.named_parameters():
            value.requires_grad_("lora_" in name)
            if "lora_B" in name:
                with torch.no_grad():
                    value.add_(0.01)
        reverse_tie_frozen_base(teacher, self.native)
        reference = copy.deepcopy(self.net)
        backend = QwenImage21PivotBackend()
        pivot = backend.build_pivot(self.net, 0, 2).requires_grad_(True)
        reference_pivot = copy.deepcopy(pivot)
        block_type = type(self.native.transformer_blocks[0])
        apply_fsdp_checkpointing(self.native, check_fn=lambda block: isinstance(block, block_type))
        x, t, c = torch.randn(1, 64, 4, 4), torch.tensor([0.4]), condition()
        with torch.no_grad():
            teacher_before = teacher(**self.net.native_inputs(x, t, c))[0].clone()
        losses = []
        for net, head in ((self.net, pivot), (reference, reference_pivot)):
            with backend.capture_pivot_features(net, 0) as capture:
                prediction = net(x, t, c)
                loss = prediction.square().mean() + backend.decode(head, capture.result).square().mean()
            loss.backward()
            losses.append(loss.detach())
        torch.testing.assert_close(*losses, rtol=0, atol=0)
        expected = dict(reference.named_parameters())
        for name, value in self.net.named_parameters():
            if value.requires_grad:
                torch.testing.assert_close(value.grad, expected[name.replace("._checkpoint_wrapped_module.", ".")].grad, rtol=0, atol=0)
        for value, expected_value in zip(pivot.parameters(), reference_pivot.parameters()):
            torch.testing.assert_close(value.grad, expected_value.grad, rtol=0, atol=0)
        self.assertTrue(all(value.grad is None for value in teacher.parameters()))
        with torch.no_grad():
            torch.testing.assert_close(teacher_before, teacher(**self.net.native_inputs(x, t, c))[0], rtol=0, atol=0)

    def test_actual_meta_materialization_rebuilds_plain_rope_tables(self):
        with torch.device("meta"):
            net = QwenImage21(transformer=model(), disable_grad_ckpt=True)
        net.to_empty(device="cpu")
        with torch.no_grad():
            for parameter in net.parameters():
                parameter.fill_(float("nan"))
        net.reset_parameters()
        self.assertTrue(all(torch.isfinite(parameter).all() for parameter in net.parameters()))
        self.assertTrue(all(value.device.type == "cpu" for value in net.transformer.pos_embed.freqs))
        torch.testing.assert_close(
            net.transformer.time_text_embed.time_proj.freqs,
            model().time_text_embed.time_proj.freqs, rtol=0, atol=0,
        )
        output = net(torch.randn(1, 64, 4, 4), torch.tensor([0.4]), condition())
        self.assertTrue(torch.isfinite(output).all())

    def test_native_time_frequencies_survive_parameter_dtype_movement(self):
        frequencies = self.native.time_text_embed.time_proj.freqs.clone()
        self.net.to(dtype=torch.bfloat16)
        self.assertEqual(self.native.time_text_embed.time_proj.freqs.dtype, torch.float32)
        torch.testing.assert_close(self.native.time_text_embed.time_proj.freqs, frequencies, rtol=0, atol=0)

    def test_native_low_resolution_source_slot_mismatch_is_reported_before_encoding(self):
        from PIL import Image

        pipeline = types.SimpleNamespace(
            processor=types.SimpleNamespace(image_processor=types.SimpleNamespace(size={"shortest_edge": 65536}))
        )
        with self.assertRaisesRegex(ValueError, "VLM minimum pixel area"):
            QwenImage21Conditioning(pipeline).prepare(
                "preserve transparency", [Image.new("RGBA", (967, 3529))], output_resolution=256
            )

    def test_already_rounded_native_time_buffer_is_not_falsely_repaired(self):
        self.native.to(dtype=torch.bfloat16)
        with self.assertRaisesRegex(ValueError, "already rounded"):
            self.net.to(device="cpu")

    def test_actual_pivot_prefix_and_pivot_head_receive_gradients(self):
        backend = QwenImage21PivotBackend()
        pivot = backend.build_pivot(self.net, 0, 2)
        x = torch.randn(1, 64, 4, 4)
        with backend.capture_pivot_features(self.net, 0) as capture:
            self.net(x, torch.tensor([0.4]), condition((torch.randn(1, 64, 2, 2),)))
            output = backend.decode(pivot, capture.result)
            self.assertEqual(output.shape, (1, 16, 128))
            output.square().mean().backward()
        student = self.native.transformer_blocks[0].attn.to_q.weight
        self.assertGreater(float(student.grad.abs().sum()), 0)
        self.assertGreater(float(pivot.proj_out.weight.grad.abs().sum()), 0)
        self.assertFalse(self.native.time_text_embed._forward_hooks)

    def test_actual_checkpoint_wrapped_prefix_capture_keeps_gradients(self):
        from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
            CheckpointImpl, checkpoint_wrapper,
        )

        backend = QwenImage21PivotBackend()
        pivot = backend.build_pivot(self.net, 0, 2)
        self.native.transformer_blocks[0] = checkpoint_wrapper(
            self.native.transformer_blocks[0], checkpoint_impl=CheckpointImpl.NO_REENTRANT
        )
        with backend.capture_pivot_features(self.net, 0) as capture:
            self.net(torch.randn(1, 64, 4, 4), torch.tensor([0.4]), condition())
            loss = backend.decode(pivot, capture.result).square().mean()
        loss.backward()
        original = self.native.transformer_blocks[0]._checkpoint_wrapped_module
        self.assertGreater(float(original.attn.to_q.weight.grad.abs().sum()), 0)
        self.assertFalse(self.native.time_text_embed._forward_hooks)

    def test_actual_prefix_is_independent_of_target_and_time(self):
        c = condition((torch.randn(1, 64, 2, 2),))
        outputs = []
        for t in (0.2, 0.8):
            x = torch.randn(1, 64, 4, 4)
            outputs.append(self.native(**self.net.native_inputs(x, torch.tensor([t]), c))[0][:, :-16])
        torch.testing.assert_close(outputs[0], outputs[1], rtol=0, atol=0)

    def test_noncausal_native_forward_works_but_pivot_explicitly_rejects(self):
        net = QwenImage21(transformer=model(False), disable_grad_ckpt=True)
        x = torch.randn(1, 64, 4, 4)
        self.assertTrue(torch.isfinite(net(x, torch.tensor([0.5]), condition())).all())
        with self.assertRaisesRegex(NotImplementedError, "causal_condition=True"):
            with QwenImage21PivotBackend().capture_pivot_features(net, 0):
                net(x, torch.tensor([0.5]), condition())

    def test_actual_frozen_teacher_does_not_accumulate_gradients(self):
        teacher = copy.deepcopy(self.net).eval().requires_grad_(False)
        x, c, t = torch.randn(1, 64, 4, 4), condition(), torch.tensor([0.3])
        with torch.no_grad():
            target = teacher(x, t, c)
        (self.net(x, t, c) - target + 0.1).square().mean().backward()
        self.assertTrue(all(parameter.grad is None for parameter in teacher.parameters()))

    def test_actual_native_cached_prefix_matches_uncached_target(self):
        c = condition((torch.randn(1, 64, 2, 2),))
        cache = QwenImage21KVCache(3)
        with torch.no_grad():
            inputs = self.net.native_inputs(torch.randn(1, 64, 4, 4), torch.tensor([0.8]), c)
            self.native(**inputs, kv_cache=cache, kv_cache_mode="extract")
            next_inputs = self.net.native_inputs(torch.randn(1, 64, 4, 4), torch.tensor([0.4]), c)
            cached = self.native(**next_inputs, kv_cache=cache, kv_cache_mode="cached")[0][:, -16:]
            uncached = self.native(**next_inputs)[0][:, -16:]
        torch.testing.assert_close(cached, uncached, rtol=1e-5, atol=1e-6)

    def test_actual_rgba_vae_encodes_64_and_decodes_four_channels(self):
        vae = AutoencoderKLQwenImage21(
            base_dim=8, decoder_base_dim=8, dim_mult=[1, 2, 2, 2, 2],
            num_res_blocks=1, z_dim=64,
        ).eval()
        rgba = torch.randn(1, 4, 1, 32, 32)
        with torch.no_grad():
            latent = vae.encode(rgba).latent_dist.mode()
            decoded = vae.decode(latent).sample
        self.assertEqual(latent.shape, (1, 64, 1, 2, 2))
        self.assertEqual(decoded.shape, (1, 4, 1, 32, 32))
        self.assertTrue(torch.isfinite(decoded).all())
        adapter = QwenImage21VAE(types.SimpleNamespace(vae=vae))
        normalized = (latent.squeeze(2) - latent.new_tensor(vae.config.latents_mean).view(1, 64, 1, 1))
        normalized /= latent.new_tensor(vae.config.latents_std).view(1, 64, 1, 1)
        with torch.no_grad():
            actual = adapter.decode(normalized)
        torch.testing.assert_close(actual, decoded.squeeze(2), rtol=1e-4, atol=1e-5)

    def test_native_scheduler_terminal_and_smd_training_grid_are_distinct(self):
        native = scheduler()
        native.set_timesteps(sigmas=np.linspace(1.0, 0.25, 4), mu=0.5)
        self.assertAlmostEqual(float(native.sigmas[-2]), 0.02, places=6)
        self.assertEqual(float(native.sigmas[-1]), 0.0)
        training = self.net.noise_scheduler
        training.configure_time_shift(
            dynamic=True, base_shift=0.5, max_shift=0.9,
            base_seq_len=256, max_seq_len=8192, time_shift_type="exponential",
        )
        training.compute_shift((4, 4))
        training_grid = training.warp_t(torch.linspace(1, 0, 5))
        self.assertFalse(torch.allclose(training_grid, native.sigmas))
        self.assertNotIn("shift_terminal", self.net.get_noise_scheduler_snapshot())
        self.assertEqual(self.net.get_native_reference_scheduler_snapshot()["shift_terminal"], 0.02)

    def test_actual_native_and_adapter_euler_trajectory(self):
        c, noise = condition(), torch.randn(1, 64, 4, 4)
        self.net.conditioning = types.SimpleNamespace(pipeline=types.SimpleNamespace(scheduler=scheduler()))
        reference_scheduler = scheduler()
        mu = 0.5 + (0.9 - 0.5) * (16 - 256) / (8192 - 256)
        reference_scheduler.set_timesteps(sigmas=np.linspace(1.0, 0.25, 4), mu=mu)
        packed = self.net._pack_latents(noise.clone())
        with torch.no_grad():
            for timestep in reference_scheduler.timesteps:
                spatial = self.net._unpack_latents(packed, 4, 4)
                t = timestep.expand(1).to(spatial.dtype) / 1000
                prediction = self.native(**self.net.native_inputs(spatial, t, c))[0][:, -16:]
                packed = reference_scheduler.step(prediction, timestep, packed, return_dict=False)[0]
            actual = self.net.sample(noise, c, num_steps=4)
        torch.testing.assert_close(self.net._pack_latents(actual), packed, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
