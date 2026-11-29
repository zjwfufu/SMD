# SPDX-License-Identifier: Apache-2.0
"""Small, offline MOSS integration checks: python -m environments.checks.check_moss_image."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq
import torch

from smd.configs.callbacks import fixed_preview_source
from smd.configs.distillation import ModelConfig
from smd.inference.metadata import sampling_metadata
from smd.methods.simplified_distill.basis import create_basis
from smd.methods.simplified_distill.distillation import SimplifiedDistillation
from smd.methods.simplified_distill.pivot.factory import create_pivot_backend
from smd.methods.simplified_distill.policy import SegmentPolicy
from smd.methods.simplified_distill.sampling import sample_query_alphas
from smd.methods.simplified_distill.teacher import TeacherQuery
from smd.networks.io_contract import NetworkIOAdapter
from smd.networks.MOSSImage.network import MOSSImage
from smd.networks.MOSSImage.pipeline_moss_image import MOSSImagePipeline, MOSSImageScheduler, MOSSImageTransformer
from smd.networks.MOSSImage.turbo import MOSSImageTurboPipeline, decode_latents, validate_metadata
from smd.networks.network import SMDNetwork
from smd.utils.distributed.fsdp import apply_fsdp_checkpointing
from tools.build_moss_prompt_samples import ASSETS, build
from tools.compile_moss_prompt import compile_prompt, unique_object
from tools.package_moss_image import package
from tools.prepare_moss_prompts import adapt_caption, prepare


def tiny_network():
    net = MOSSImage.__new__(MOSSImage)
    SMDNetwork.__init__(net, net_pred_type="flow", schedule_type="rf")
    net.transformer = MOSSImageTransformer(
        dim=32, ffn_dim=48, num_heads=2, num_layers=4,
        text_dim=16, freq_dim=8, latent_channels=8,
    )
    return net


class MOSSChecks(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.net = tiny_network()
        self.noise = torch.randn(1, 8, 2, 3)
        self.positive = (torch.randn(1, 5, 16), torch.tensor([[1, 1, 1, 0, 0]], dtype=torch.bool))
        self.negative = (torch.randn(1, 2, 16), torch.ones(1, 2, dtype=torch.bool))

    def test_eight_step_native_parity(self):
        pipe = MOSSImagePipeline(self.net.transformer, MOSSImageScheduler())
        expected = pipe(
            prompt_embeds=self.positive[0], prompt_attention_mask=self.positive[1],
            negative_prompt_embeds=self.negative[0], negative_prompt_attention_mask=self.negative[1],
            latents=self.noise, height=32, width=48, num_inference_steps=8,
            uncond_skip_layers=[1], output_type="latent",
        ).images
        actual = self.net.sample(self.noise, self.positive, self.negative, num_steps=8, uncond_skip_layers=[1])
        self.assertTrue(torch.equal(expected, actual))

    def test_additional_slg_and_skip_alias_match_native(self):
        pipe = MOSSImagePipeline(self.net.transformer, MOSSImageScheduler())
        options = {"slg_layers": [2], "slg_scale": 3.0, "slg_start": 0.01, "slg_stop": 1.0}
        expected = pipe(
            prompt_embeds=self.positive[0], prompt_attention_mask=self.positive[1],
            negative_prompt_embeds=self.negative[0], negative_prompt_attention_mask=self.negative[1],
            latents=self.noise, height=32, width=48, num_inference_steps=8,
            uncond_skip_layers=[1], output_type="latent", **options,
        ).images
        calls = []
        handle = self.net.transformer.register_forward_hook(lambda *_: calls.append(1))
        actual = self.net.sample(
            self.noise, self.positive, self.negative, num_steps=8, skip_layers=[1], **options,
        )
        handle.remove()
        self.assertEqual(len(calls), 23)
        self.assertTrue(torch.equal(actual, expected))

    def test_embedded_guidance_is_explicitly_rejected(self):
        with self.assertRaisesRegex(ValueError, "no embedded guidance"):
            self.net(self.noise, torch.tensor([0.5]), self.positive, guidance=torch.tensor([3.0]))

    def test_nonfinite_vae_output_is_not_hidden_by_clamping(self):
        vae = SimpleNamespace(
            device=torch.device("cpu"),
            bn=SimpleNamespace(running_mean=torch.zeros(8), running_var=torch.ones(8)),
            config=SimpleNamespace(batch_norm_eps=1e-5),
            decode=lambda *args, **kwargs: (torch.full((1, 3, 32, 48), float("inf")),),
        )
        with self.assertRaisesRegex(RuntimeError, "before clamping"):
            decode_latents(vae, self.noise)

    def test_pivot_tail_live_gradients_and_cleanup(self):
        backend = create_pivot_backend(self.net)
        pivot = backend.build_pivot(self.net, -2, 2)
        sigma = torch.tensor([0.5])
        with backend.capture_pivot_features(self.net, -2) as capture:
            output = self.net(self.noise, sigma, self.positive)
            tokens = backend.decode(pivot, capture.result)
            spatial = backend.unpack_to_spatial(self.net, tokens, (8, 2, 3))
        # The expanded output GEMM can choose a different FP32 accumulation tile.
        torch.testing.assert_close(spatial, output.repeat(1, 2, 1, 1), rtol=1e-5, atol=5e-7)
        spatial.square().mean().backward()
        self.assertGreater(self.net.transformer.video_embedder.weight.grad.abs().sum().item(), 0)
        self.assertGreater(pivot.proj_out.weight.grad.abs().sum().item(), 0)
        for module in self.net.modules():
            self.assertFalse(module._forward_hooks)
            self.assertFalse(module._forward_pre_hooks)
        with self.assertRaisesRegex(RuntimeError, "intentional"), backend.capture_pivot_features(self.net, -2):
            raise RuntimeError("intentional")
        for module in self.net.modules():
            self.assertFalse(module._forward_hooks)
            self.assertFalse(module._forward_pre_hooks)

    def test_checkpointed_capture_backward(self):
        apply_fsdp_checkpointing(self.net.transformer)
        backend = create_pivot_backend(self.net)
        pivot = backend.build_pivot(self.net, -2, 1)
        with backend.capture_pivot_features(self.net, -2) as capture:
            self.net(self.noise, torch.tensor([0.5]), self.positive)
            decoded = backend.decode(pivot, capture.result)
        decoded.square().mean().backward()
        self.assertIsNotNone(self.net.transformer.video_embedder.weight.grad)

    def test_batch_four_pivot_preserves_each_ragged_sample_and_gradient(self):
        self.net.transformer.use_serial_reference = False
        backend = create_pivot_backend(self.net)
        pivot = backend.build_pivot(self.net, -2, 2)
        noise = torch.randn(4, 8, 2, 3, requires_grad=True)
        embeds = torch.randn(4, 5, 16, requires_grad=True)
        lengths = [3, 5, 2, 4]
        mask = torch.arange(5)[None] < torch.tensor(lengths)[:, None]
        with backend.capture_pivot_features(self.net, -2) as capture:
            output = self.net(noise, torch.tensor([0.2, 0.4, 0.7, 0.9]), (embeds, mask))
            payload = capture.result
            self.assertEqual(capture.fired, 1)
            self.assertEqual([x["hidden_states"].shape[1] for x in payload["samples"]], [6 + n for n in lengths])
            tokens = backend.decode(pivot, payload)
            spatial = backend.unpack_to_spatial(self.net, tokens, (8, 2, 3))
        torch.testing.assert_close(spatial, output.repeat(1, 2, 1, 1), rtol=1e-5, atol=5e-7)
        spatial.square().mean().backward()
        for index in range(4):
            self.assertGreater(noise.grad[index].abs().sum().item(), 0)
            self.assertGreater(embeds.grad[index, :lengths[index]].abs().sum().item(), 0)
            self.assertEqual(embeds.grad[index, lengths[index]:].count_nonzero().item(), 0)
        self.assertGreater(pivot.proj_out.weight.grad.abs().sum().item(), 0)
        for module in self.net.modules():
            self.assertFalse(module._forward_hooks)
            self.assertFalse(module._forward_pre_hooks)

    def test_batch_four_checkpointed_capture_backward_and_duplicate_forward_rejected(self):
        self.net.transformer.use_serial_reference = False
        apply_fsdp_checkpointing(self.net.transformer)
        backend = create_pivot_backend(self.net)
        pivot = backend.build_pivot(self.net, -2, 1)
        noise = torch.randn(4, 8, 2, 3)
        condition = (torch.randn(4, 5, 16), torch.ones(4, 5, dtype=torch.bool))
        with backend.capture_pivot_features(self.net, -2) as capture:
            self.net(noise, torch.full((4,), 0.5), condition)
            decoded = backend.decode(pivot, capture.result)
        decoded.square().mean().backward()
        self.assertGreater(self.net.transformer.video_embedder.weight.grad.abs().sum().item(), 0)
        with self.assertRaisesRegex(RuntimeError, "exactly one"), backend.capture_pivot_features(self.net, -2):
            self.net(noise, torch.full((4,), 0.5), condition)
            self.net(noise, torch.full((4,), 0.5), condition)
        for module in self.net.modules():
            self.assertFalse(module._forward_hooks)
            self.assertFalse(module._forward_pre_hooks)

    def test_mask_ignores_padding_and_io_alignment(self):
        sigma = torch.tensor([0.5])
        expected = self.net(self.noise, sigma, self.positive)
        changed = self.positive[0].clone()
        changed[:, 3:] = 1e8
        actual = self.net(self.noise, sigma, (changed, self.positive[1]))
        self.assertTrue(torch.equal(expected, actual))
        adapter = NetworkIOAdapter.from_model(self.net)
        trimmed = adapter.trim_padding(self.positive)
        self.assertEqual(trimmed[0].shape, (1, 3, 16))
        repeated = adapter.repeat(trimmed, 2)
        self.assertEqual(adapter.batch_size(repeated), 2)
        self.assertTrue(torch.equal(adapter.slice(repeated, 1)[0], trimmed[0]))

    def test_teacher_negative_only_skipping_and_freezing(self):
        self.net.requires_grad_(False).eval()
        config = ModelConfig(teacher_cfg_scale=3, skip_layers=[1])
        query = TeacherQuery(self.net, config, torch.device("cpu"), torch.float32)
        sigma = torch.tensor([0.5])
        value = query(self.noise, sigma, self.positive, self.negative)[0]
        conditional = self.net(self.noise, sigma, self.positive)
        negative = self.net(self.noise, sigma, self.negative, skip_layers=[1])
        self.assertTrue(torch.equal(value, negative + 3 * (conditional - negative)))
        self.assertFalse(value.requires_grad)
        self.assertTrue(all(p.grad is None for p in self.net.parameters()))

    def test_repulsion_reuses_positive_and_has_negative_sign(self):
        from smd.methods.simplified_distill.objectives import LossWeights

        self.net.requires_grad_(False).eval()
        config = ModelConfig(
            teacher_cfg_scale=3, teacher_repulsion_cfg_scale=1,
            teacher_repulsion_weight=0.2, skip_layers=[1],
        )
        calls = []
        handle = self.net.transformer.register_forward_hook(lambda *_: calls.append(1))
        query = TeacherQuery(self.net, config, torch.device("cpu"), torch.float32)
        target, reference, positive, negative = query(
            self.noise, torch.tensor([0.5]), self.positive, self.negative,
        )
        handle.remove()
        self.assertEqual(len(calls), 2)
        self.assertTrue(torch.equal(reference, positive))
        self.assertTrue(torch.equal(target, negative + 3 * (positive - negative)))
        value = torch.tensor(2.0, requires_grad=True)
        loss = LossWeights(1, 0.2, 1.875)(value, 3 * value)
        loss.backward()
        torch.testing.assert_close(value.grad, torch.tensor(0.75))

    def test_query_rng_isolation_and_legacy_sequence(self):
        arguments = {
            "iteration": 769, "segment_index": 0, "batch_size": 1,
            "device": torch.device("cpu"), "dtype": torch.float32,
        }
        torch.manual_seed(9)
        expected = torch.rand(1, 2)
        expected_next = torch.rand(3)
        torch.manual_seed(9)
        actual = sample_query_alphas("random", num_query_points=2, **arguments)
        self.assertTrue(torch.equal(actual, expected))
        self.assertTrue(torch.equal(torch.rand(3), expected_next))
        before = torch.random.get_rng_state()
        two = sample_query_alphas("random", num_query_points=2, seed=0, stream_index=1, **arguments)
        four = sample_query_alphas("random", num_query_points=4, seed=0, stream_index=1, **arguments)
        other = sample_query_alphas("random", num_query_points=4, seed=0, stream_index=2, **arguments)
        self.assertTrue(torch.equal(torch.random.get_rng_state(), before))
        self.assertTrue(torch.equal(two, four[:, :2]))
        self.assertFalse(torch.equal(four, other))

    def test_caption_preserves_visible_text(self):
        source = 'Certainly! Here is a detailed description:\n\n---\n### **Header**\n- **Title:** "Hello **World**"\n“你好”'
        result = adapt_caption(source)
        self.assertEqual(result, 'Header:\nTitle: "Hello **World**"\n“你好”')
        self.assertEqual(adapt_caption("A minimalist red circle."), "A minimalist red circle.")
        single = "A chef's apron beside a sign reading 'Hello **World**'."
        self.assertEqual(adapt_caption(single), single)
        curly = "A label reads ‘chef’s __knife__’."
        self.assertEqual(adapt_caption(curly), curly)
        possessive = "**Bay Area**'s chart has **bars**. The hubs' performance."
        self.assertEqual(adapt_caption(possessive), "Bay Area's chart has bars. The hubs' performance.")
        self.assertEqual(adapt_caption("'Hello\n**World**'"), "'Hello\n**World**'")
        with self.assertRaises(ValueError):
            adapt_caption("")

    def test_standalone_student_grid_and_eight_evaluations(self):
        config = ModelConfig(student_sample_steps=8, input_shape=[8, 2, 3], final_step_size_scale=1.0)
        policy = SegmentPolicy(self.net, None, None, create_basis(config), config, torch.device("cpu"), torch.float32)
        segments = policy._segment_schedule([8, 2, 3])
        metadata = {
            "network_family": "moss_image", "model_id": "OpenMOSS-Team/MOSS-Image-SFT",
            "model_revision": "fixed", "noise_scheduler": {
                "state_precision": "float32", "denoiser_precision": "bfloat16",
                "vae_precision": "float32", "timestep_scale": 1000,
            },
            "sampler": {
                "type": "flow_match_euler_student",
                "student_sample_steps": 8, "input_shape": [8, 2, 3],
                "embedded_guidance_scale": None,
                "sigma_grid": [*(float(s.sigma_start) for s in segments), float(segments[-1].sigma_end)],
            },
        }
        metadata = sampling_metadata(metadata)
        self.assertEqual(metadata["model_revision"], "fixed")
        pipe = MOSSImageTurboPipeline(self.net.transformer, MOSSImageScheduler())
        pipe.sampling_metadata = metadata
        calls = []
        handle = self.net.transformer.register_forward_hook(lambda *_: calls.append(1))
        with torch.no_grad():
            expected = policy.sample_student(self.noise, self.positive, self.net)
            self.assertEqual(len(calls), 8)
            calls.clear()
            actual = pipe(
                prompt_embeds=self.positive[0], prompt_attention_mask=self.positive[1],
                latents=self.noise, output_type="latent",
            ).images
            self.assertEqual(len(calls), 8)
        handle.remove()
        self.assertTrue(torch.equal(expected, actual))
        metadata["noise_scheduler"]["timestep_scale"] = 999
        with self.assertRaisesRegex(ValueError, "Unsupported MOSS precision"):
            validate_metadata(metadata)

    def test_explicit_grid_export_is_opt_in(self):
        config = ModelConfig(student_sample_steps=8, input_shape=[8, 2, 3], final_step_size_scale=1.0)
        policy = SegmentPolicy(self.net, None, None, create_basis(config), config, torch.device("cpu"), torch.float32)
        model = SimpleNamespace(config=config, input_shape=config.input_shape, policy=policy, net=self.net)
        snapshot = SimplifiedDistillation.get_sampler_snapshot(model)
        self.assertEqual(len(snapshot["sigma_grid"]), 9)
        model.net = SimpleNamespace()
        self.assertNotIn("sigma_grid", SimplifiedDistillation.get_sampler_snapshot(model))

    def test_package_checksums_include_shard_index_and_runtime(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            shard = root / "weights.safetensors"
            shard.write_bytes(b"offline checksum fixture")
            index_name = "diffusion_pytorch_model.safetensors.index.json"
            (root / index_name).write_text(json.dumps({"weight_map": {"weight": shard.name}}))
            (root / "config.json").write_text("{}")
            (root / "sampling.json").write_text(json.dumps({
                "network_family": "moss_image", "model_id": "OpenMOSS-Team/MOSS-Image-SFT",
                "model_revision": "fixed",
                "noise_scheduler": {
                    "state_precision": "float32", "denoiser_precision": "bfloat16",
                    "vae_precision": "float32", "timestep_scale": 1000,
                },
                "sampler": {
                    "type": "flow_match_euler_student", "student_sample_steps": 8,
                    "sigma_grid": [1 - index / 8 for index in range(9)],
                },
            }))
            (root / "sha256.json").write_text(json.dumps({
                shard.name: hashlib.sha256(shard.read_bytes()).hexdigest(),
            }))
            package(root)
            checksums = json.loads((root / "sha256.json").read_text())
            for relative in (
                index_name, "config.json", "sampling.json", "moss_image/turbo.py",
                "moss_image/pipeline_moss_image.py", "LICENSE", "NOTICE", "requirements.txt",
            ):
                self.assertEqual(checksums[relative], hashlib.sha256((root / relative).read_bytes()).hexdigest())


class MOSSPromptChecks(unittest.TestCase):
    def test_compiled_previews_match_drafts_and_keep_literal_text(self):
        source = ASSETS / "moss_image.drafts.json"
        compiled = json.loads((ASSETS / "moss_image.json").read_text())
        self.assertEqual(compiled, build(source))
        cases = json.loads(source.read_text())["cases"]
        self.assertEqual(len(cases), 12)
        self.assertEqual(sum("caption" in c["draft"] for c in cases), 6)
        for case, prompt in zip(cases, compiled["prompts"]):
            draft = case["draft"]
            if "caption" in draft:
                self.assertEqual(prompt, draft["caption"])
            else:
                self.assertNotIn("\n", prompt)
                result = json.loads(prompt)
                self.assertNotIn("width", result)
                self.assertNotIn("height", result)
                self.assertEqual(result["bbox_coord_space"], "abs_centralized")
                self.assertEqual(result["bbox_format"], "yxyx")
                for before, after in zip(draft["items"], result["items"]):
                    if "text" in before:
                        self.assertEqual(before["text"], after["text"])
                    x1, y1, x2, y2 = before["bbox"]
                    self.assertEqual(after["bbox"], [y1 - 512, x1 - 512, y2 - 512, x2 - 512])

    def test_moss_preview_dispatch_and_other_image_families(self):
        model = SimpleNamespace(
            net={"_target_": "smd.networks.MOSSImage.network.MOSSImage"}, input_shape=[128, 64, 64],
        )
        expected = json.loads((ASSETS / "moss_image.json").read_text())["prompts"]
        self.assertEqual(fixed_preview_source(SimpleNamespace(model=model)), {"prompts": expected})
        model.input_shape = [128, 64, 96]
        with self.assertRaisesRegex(ValueError, "model canvas"):
            fixed_preview_source(SimpleNamespace(model=model))
        model.net = {"_target_": "smd.networks.FLUX.network.FLUX"}
        generic = json.loads((ASSETS / "text_to_image.json").read_text())["prompts"]
        self.assertEqual(fixed_preview_source(SimpleNamespace(model=model)), {"prompts": generic})

    def test_layout_rejects_invalid_boxes_and_uses_enclosing_pixel_edges(self):
        draft = {
            "width": 1024, "height": 1024, "bbox_coord_space": "abs", "bbox_format": "xyxy",
            "summary": {"caption": "One red rectangle."},
            "items": [{"label": "object", "caption": "A red rectangle.", "bbox": [0.2, 1.8, 20.1, 30.2]}],
        }
        self.assertEqual(json.loads(compile_prompt(draft))["items"][0]["bbox"], [-511, -512, -481, -491])
        draft["items"][0]["bbox"] = [-1, 0, 20, 30]
        with self.assertRaisesRegex(ValueError, "exceeds"):
            compile_prompt(draft)
        draft["items"][0]["bbox"] = [0, 0, float("nan"), 30]
        with self.assertRaisesRegex(ValueError, "finite"):
            compile_prompt(draft)
        with self.assertRaisesRegex(ValueError, "unknown fields"):
            compile_prompt({"caption": "One shape.", "width": 1024})
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            json.loads('{"caption":"a","caption":"b"}', object_pairs_hook=unique_object)

    def test_source_staging_does_not_masquerade_as_semantic_enhancement(self):
        class Tokenizer:
            name_or_path = "offline-test"

            def apply_chat_template(self, messages, **options):
                self_test.assertTrue(options["enable_thinking"])
                return messages[0]["content"]

            def __call__(self, texts, **options):
                self_test.assertFalse(options["truncation"])
                return {"input_ids": [[1, 2] for _ in texts]}

        self_test = self
        row = {
            "prompt": "A red circle.", "mid_prompt": "One red circle on white.",
            "dense_prompt": "A minimalist red circle.", "category": "nature", "subcategory": "test",
        }
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "nature.parquet").write_bytes(b"offline source fixture")
            with patch("tools.prepare_moss_prompts.CATEGORIES", ("nature",)), patch(
                "tools.prepare_moss_prompts.pq.read_table", return_value=pa.Table.from_pylist([row] * 30_000),
            ):
                manifest = prepare(root, root / "output", Tokenizer())
            self.assertFalse(manifest["semantic_enhancement"])
            self.assertFalse(manifest["training_ready"])
            self.assertNotIn("prompt_key", manifest)
            self.assertEqual(manifest["source_column"], "source_caption")
            rows = [
                record
                for path in (root / "output").glob("*/*.parquet")
                for record in pq.read_table(path).to_pylist()
            ]
            self.assertEqual(len(rows), 30_000)
            self.assertEqual(rows[0]["source_caption"], row["dense_prompt"])
            self.assertNotIn("moss_prompt", rows[0])


if __name__ == "__main__":
    unittest.main()
