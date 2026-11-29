# SPDX-License-Identifier: Apache-2.0
"""Exercise public CLI input plumbing while stopping before any model allocation."""
import hashlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image
import torch

import infer
from smd.datasets.qwen_image_21 import make_inference_batch


class InputsPrepared(Exception):
    pass


class PublicInferenceInputChecks(unittest.TestCase):
    def test_qwen_png_preserves_native_bf16_rgba_normalization_and_rounding(self):
        from diffusers.image_processor import VaeImageProcessor

        decoded = torch.linspace(-1, 1, 4 * 3 * 7).reshape(1, 4, 3, 7).bfloat16()
        original = decoded.clone()
        processor = VaeImageProcessor(vae_scale_factor=16, do_resize=False)
        net = SimpleNamespace(
            network_family="qwen_image_21",
            conditioning=SimpleNamespace(pipeline=SimpleNamespace(image_processor=processor)),
        )
        expected = processor.postprocess(decoded, output_type="pil")[0]
        with tempfile.TemporaryDirectory() as temporary, patch("infer.save_media") as generic:
            output = Path(temporary)
            infer.save_decoded_media(net, decoded, output)
            generic.assert_not_called()
            with Image.open(output / "sample.png") as actual:
                self.assertEqual(actual.mode, "RGBA")
                self.assertEqual(actual.size, (7, 3))
                self.assertEqual(actual.tobytes(), expected.tobytes())
        self.assertTrue(torch.equal(decoded, original))

    def test_other_families_keep_existing_media_writer(self):
        decoded = torch.zeros(1, 3, 2, 2)
        output = Path("unused")
        for family in ("moss_image", "qwen_image", "trellis2"):
            with self.subTest(family=family), patch("infer.save_media") as generic:
                infer.save_decoded_media(SimpleNamespace(network_family=family), decoded, output)
                generic.assert_called_once_with(decoded, output)

    def test_qwen_empty_decoded_output_keeps_existing_media_handling(self):
        with patch("infer.save_media") as generic:
            infer.save_decoded_media(SimpleNamespace(network_family="qwen_image_21"), None, Path("unused"))
            generic.assert_called_once_with(None, Path("unused"))

    def test_ordered_real_files_native_framing_and_alpha_reach_public_input_manifest(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            sources = [root / "wide.png", root / "alpha.png"]
            Image.new("RGB", (64, 48), (10, 20, 30)).save(sources[0])
            Image.new("RGBA", (32, 64), (40, 50, 60, 90)).save(sources[1])
            output = root / "output"
            prepared = {}

            def prepare(prompt, images, **kwargs):
                prepared["batch"] = make_inference_batch(prompt, images, **kwargs)
                self.assertEqual(kwargs["ratio_follow"], "<image2>")
                self.assertEqual(kwargs["output_resolution"], 256)
                return prepared["batch"]

            arguments = [
                "infer.py", "qwen_image_21", "--weights", str(root / "unused"),
                "--output", str(output), "--prompt", "Use the second image's framing.",
                "--source-image", str(sources[0]), "--source-image", str(sources[1]),
                "--ratio-follow", "<image2>", "--output-resolution", "256",
            ]
            with (
                patch.object(sys, "argv", arguments),
                patch("infer.load_experiment", return_value=SimpleNamespace(model=SimpleNamespace())),
                patch("smd.datasets.qwen_image_21.make_inference_batch", side_effect=prepare),
                patch("infer.apply_sampling_metadata", side_effect=InputsPrepared),
                self.assertRaises(InputsPrepared),
            ):
                infer.main()
            manifest = json.loads((output / "input_case.json").read_text())
            self.assertEqual(manifest["prompt_origin"], "user_supplied")
            self.assertEqual(manifest["native_framing"], prepared["batch"]["native_framing"])
            self.assertEqual([row["sha256"] for row in manifest["source_images"]], [
                hashlib.sha256(path.read_bytes()).hexdigest() for path in sources
            ])
            for index, path in enumerate(sources):
                with Image.open(path) as original, Image.open(output / f"input-{index:02d}.png") as saved:
                    self.assertEqual(saved.mode, original.mode)
                    self.assertEqual(saved.tobytes(), original.tobytes())

    def test_new_source_flags_do_not_change_existing_model_cli(self):
        arguments = [
            "infer.py", "moss_image", "--weights", "unused", "--output", "unused",
            "--source-image", "unused.png",
        ]
        errors = io.StringIO()
        with patch.object(sys, "argv", arguments), patch("sys.stderr", errors), self.assertRaises(SystemExit) as raised:
            infer.main()
        self.assertEqual(raised.exception.code, 2)
        self.assertIn("require qwen_image_21", errors.getvalue())



    def test_condition_cache_does_not_change_existing_image_model_cli(self):
        arguments = [
            "infer.py", "moss_image", "--weights", "unused", "--output", "unused",
            "--condition-cache", "unused",
        ]
        errors = io.StringIO()
        with (
            patch.object(sys, "argv", arguments),
            patch("sys.stderr", errors),
            patch("infer.load_experiment") as load,
            self.assertRaises(SystemExit) as raised,
        ):
            infer.main()
        self.assertEqual(raised.exception.code, 2)
        self.assertIn("H3 only", errors.getvalue())
        load.assert_not_called()


if __name__ == "__main__":
    unittest.main()
